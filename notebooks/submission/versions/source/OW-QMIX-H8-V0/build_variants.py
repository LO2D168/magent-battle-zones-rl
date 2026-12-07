import argparse
import json
from pathlib import Path

import build as base


CONTROL = "OW-QMIX-H8-V0"
PROTOCOLS = ("HT50Self", "H50Self50", "H100")
OUTPUT = base.ROOT / "local/versions/OW-QMIX-variants/kaggle"
CELL_FILES = {9: "cell_09_config.py", 11: "cell_11_network.py", 13: "cell_13_learning.py"}


def config_cell(source, protocol, *, algorithm=CONTROL, hard_minutes=35):
    if protocol == "H100":
        source = base.BASE["h8_only_config"](source)
        source = base.replace_once(
            source,
            "HEURISTIC_RATIO = 1.0\n",
            "HEURISTIC_RATIO = 1.0\nSELF_PLAY_RATIO = 0.0\nRANDOM_RATIO = 0.0\n",
        )
    else:
        source = base.BASE["ht50self_config"](source, include_random=protocol == "HT50Self")
    source = base.replace_once(source, "HARD_MINUTES = 30.0\n", f"HARD_MINUTES = {hard_minutes:.1f}\n")
    source = base.replace_once(
        source,
        "assert EASY_MINUTES + HARD_MINUTES <= 55.0, 'Leave a buffer under the 60-minute training limit'\n"
        "TRAINING_LIMIT_SECONDS = 60 * 60",
        "TRAINING_LIMIT_SECONDS = 60 * 60\n"
        "assert 60 * (EASY_MINUTES + HARD_MINUTES) <= TRAINING_LIMIT_SECONDS",
    )
    return base.replace_once(
        source,
        "\n# Staff Base policy:",
        f"\nTRAINING_VERSION = {algorithm + '-' + protocol!r}\n\n# Staff Base policy:",
    )


def base_network_cell(source):
    return base.network_cell(source)


def base_learning_cell(source):
    source = base.learning_cell(source)
    source = base.replace_once(
        source,
        f"control_script_version_id={base.CONTROL_ID}, weighting='optimistic',",
        "weighting='optimistic',",
    )
    return base.BASE["ht50self_learning"](source)


def ema_learning(source):
    update = """@torch.no_grad()
def update_ema_target(online, target, tau):
    torch._foreach_lerp_(tuple(target.parameters()), tuple(online.parameters()), tau)


"""
    source = base.replace_once(source, "def train_one_setting(", update + "def train_one_setting(")
    source = base.replace_once(
        source,
        "    start = time.monotonic()",
        "    # Match the mean target age of the base hard-copy schedule.\n"
        '    target_tau = 2.0 / (cfg["target_every"] + 1)\n\n'
        "    start = time.monotonic()",
    )
    source = base.replace_once(
        source,
        '                    if updates % cfg["target_every"] == 0:\n'
        "                        target.load_state_dict(online.state_dict())",
        "                    update_ema_target(online, target, target_tau)",
    )
    return base.replace_once(
        source,
        "                    config=cfg, gpu=torch.cuda.get_device_name(DEVICE),",
        "                    target_update='ema', target_tau=target_tau,\n"
        "                    config=cfg, gpu=torch.cuda.get_device_name(DEVICE),",
    )


def dueling_network(source):
    source = base.replace_once(
        source,
        'Q_ARCHITECTURE = "local_risk_q_v2"',
        'Q_ARCHITECTURE = "local_dueling_risk_q"',
    )
    dueling_class = """class DuelingAgentQ(AgentQ):
    def __init__(self):
        super().__init__()
        # The other action residuals already start at zero.
        self.value_weight = nn.Parameter(self.head.weight.detach().mean(dim=0, keepdim=True))
        self.value_bias = nn.Parameter(self.head.bias.detach().mean().reshape(1))

    def _encode(self, obs):
        image = obs.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        spatial = self.encoder(image)
        q = self.head(spatial) + self.feature_head(obs)
        action = self.action_features(obs)
        context = self.action_context(spatial).unsqueeze(1).expand(-1, bz.N_ACTIONS, -1)
        hidden = self.action_encoder(torch.cat((context, action), dim=2))
        scores = (q + self.action_head(hidden).squeeze(-1)).float()
        value = F.linear(spatial, self.value_weight, self.value_bias).float()
        centered = scores - scores.mean(dim=-1, keepdim=True)
        return value + centered, hidden, action


"""
    source = base.replace_once(source, "class StateEncoder(nn.Module):", dueling_class + "class StateEncoder(nn.Module):")
    return base.replace_once(
        source,
        "    def __init__(self, n_agents=TEAM_SLOTS):\n"
        "        super().__init__()\n"
        "        self.agent = AgentQ()\n"
        "        self.mixer = QMixMixer(n_agents=n_agents)",
        "    def __init__(self, n_agents=TEAM_SLOTS):\n"
        "        super().__init__()\n"
        "        self.agent = DuelingAgentQ()\n"
        "        self.mixer = QMixMixer(n_agents=n_agents)",
    )


def context_mixer_network(source):
    source = base.replace_once(
        source,
        'MIXER_ARCHITECTURE = "ow_qmix_independent_central_v0"',
        'MIXER_ARCHITECTURE = "ow_qmix_context_mixer_v0"',
    )
    mixer_class = """class ContextQMixMixer(QMixMixer):
    \"\"\"Training-only monotone QMIX mixer with live-mean-normalized pre-action context gates.\"\"\"

    def __init__(self, n_agents=TEAM_SLOTS, state_dim=64, mix_dim=32, hyper_hidden=64, gate_hidden=32):
        super().__init__(n_agents=n_agents, state_dim=state_dim, mix_dim=mix_dim, hyper_hidden=hyper_hidden)
        self.credit_features = LocalFeatures()
        self.context_gate = nn.Sequential(
            nn.Linear(state_dim + 10, gate_hidden), nn.ReLU(), nn.Linear(gate_hidden, 1),
        )
        nn.init.zeros_(self.context_gate[-1].weight)
        nn.init.zeros_(self.context_gate[-1].bias)

    def credit_gates(self, enc, alive, observations):
        bsz, slots = alive.shape
        crops = observations.reshape(bsz, slots, 13, 13, 7).float()
        crops = torch.where(alive[:, :, None, None, None], crops, 0.0)
        local = self.credit_features(crops.reshape(bsz * slots, 13, 13, 7)).reshape(bsz, slots, 10)
        local = local.masked_fill(~alive.unsqueeze(-1), 0.0)
        state_expand = enc.unsqueeze(1).expand(-1, slots, -1)
        logits = self.context_gate(torch.cat((local, state_expand), dim=-1)).squeeze(-1)
        raw = 0.5 + torch.sigmoid(logits)
        count = alive.to(raw.dtype).sum(dim=1, keepdim=True)
        live_sum = torch.where(alive, raw, torch.zeros_like(raw)).sum(dim=1, keepdim=True)
        mean_live = torch.where(count > 0, live_sum / count.clamp_min(1.0), torch.ones_like(count))
        return torch.where(alive, raw / mean_live, torch.ones_like(raw))

    def forward(self, chosen_q, alive, state, context, observations):
        bsz, slots = chosen_q.shape
        if slots != self.n_agents:
            raise ValueError(f"Expected {self.n_agents} agent slots, got {slots}.")
        scaled_q = torch.where(alive, chosen_q.float(), 0.0) / self.n_agents
        enc = self.state_encoder(state, context)
        gates = self.credit_gates(enc, alive, observations)
        w1 = F.softplus(self.hyper_w1(enc)).reshape(bsz, self.n_agents, self.mix_dim) * gates.unsqueeze(-1)
        b1 = self.hyper_b1(enc).reshape(bsz, 1, self.mix_dim)
        hidden = F.elu(torch.bmm(scaled_q.unsqueeze(1), w1) + b1)
        w2 = F.softplus(self.hyper_w2(enc)).reshape(bsz, self.mix_dim, 1) / self.mix_dim
        v = self.hyper_v(enc).reshape(bsz, 1, 1)
        return (torch.bmm(hidden, w2) + v).squeeze(-1).squeeze(-1)


"""
    source = base.replace_once(source, "class QMixNet(nn.Module):", mixer_class + "class QMixNet(nn.Module):")
    source = base.replace_once(
        source,
        "self.mixer = QMixMixer(n_agents=n_agents)",
        "self.mixer = ContextQMixMixer(n_agents=n_agents)",
    )
    return base.replace_once(
        source,
        "    def mix(self, chosen_q, alive, state, context):\n"
        "        return self.mixer(chosen_q, alive, state, context)",
        "    def mix(self, chosen_q, alive, state, context, observations):\n"
        "        return self.mixer(chosen_q, alive, state, context, observations)",
    )


def context_mixer_learning(source):
    return base.replace_once(
        source,
        "value = online.mix(chosen_q, alive, state_now, ctx_now)",
        "value = online.mix(chosen_q, alive, state_now, ctx_now, obs)",
    )


VARIANTS = {
    "OW-QMIX-H8-EMA": {13: ema_learning},
    "OW-QMIX-H8-DuelingQ": {11: dueling_network},
    "OW-QMIX-H8-ContextMixer": {11: context_mixer_network, 13: context_mixer_learning},
}
ALGORITHMS = (CONTROL, *VARIANTS)


def build(out, algorithm, protocol, *, hard_minutes=35):
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown OW-QMIX algorithm: {algorithm}")
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown training protocol: {protocol}")
    if not 1 <= hard_minutes <= 35:
        raise ValueError("Hard minutes must be between 1 and 35.")
    version = f"{algorithm}-{protocol}"
    destination = out / version
    notebook = json.loads(base.read_base(f"{base.SUBMISSION}/A_value_based.ipynb"))
    parent = f"{base.SOURCE}/QMIX-H8"
    cells = {
        9: config_cell(
            base.read_base(f"{base.SOURCE}/{CELL_FILES[9]}"),
            protocol,
            algorithm=algorithm,
            hard_minutes=hard_minutes,
        ),
        11: base_network_cell(base.read_base(f"{parent}/{CELL_FILES[11]}")),
        13: base_learning_cell(base.read_base(f"{parent}/{CELL_FILES[13]}")),
    }
    for index, edit in VARIANTS.get(algorithm, {}).items():
        cells[index] = edit(cells[index])
    for index, code in cells.items():
        compile(code, CELL_FILES[index], "exec")
        notebook["cells"][index]["source"] = code.splitlines(keepends=True)
    destination.mkdir(parents=True, exist_ok=True)
    for index, code in cells.items():
        (destination / CELL_FILES[index]).write_text(code, encoding="utf-8", newline="\n")
    path = destination / f"A_value_based_{version}.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build OW-QMIX-H8-V0 fresh controls and EMA/DuelingQ/ContextMixer variants."
    )
    parser.add_argument("--algorithm", choices=ALGORITHMS, action="append")
    parser.add_argument("--protocol", choices=PROTOCOLS, action="append")
    parser.add_argument(
        "--hard-minutes",
        type=int,
        default=35,
        help="Hard training budget in minutes (default: 35; Easy: 25).",
    )
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    for algorithm in args.algorithm or ALGORITHMS:
        for protocol in args.protocol or PROTOCOLS:
            print(build(args.out, algorithm, protocol, hard_minutes=args.hard_minutes))
