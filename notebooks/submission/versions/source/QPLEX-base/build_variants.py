import argparse
from pathlib import Path

import build as base


OUTPUT = base.ROOT / "local/versions/QPLEX-variants/kaggle"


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
        "    target_tau = 2.0 / (cfg[\"target_every\"] + 1)\n\n"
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
    source = base.replace_once(source, 'Q_ARCHITECTURE = "local_risk_q_v2"',
                               'Q_ARCHITECTURE = "local_dueling_risk_q"')
    source = base.replace_once(
        source,
        "        self.head = nn.Linear(128, bz.N_ACTIONS)",
        "        self.head = nn.Linear(128, bz.N_ACTIONS)\n"
        "        # The other action residuals already start at zero.\n"
        "        self.value_weight = nn.Parameter(self.head.weight.detach().mean(dim=0, keepdim=True))\n"
        "        self.value_bias = nn.Parameter(self.head.bias.detach().mean().reshape(1))",
    )
    return base.replace_once(
        source,
        "        return q + self.action_head(hidden).squeeze(-1), hidden, action",
        "        scores = (q + self.action_head(hidden).squeeze(-1)).float()\n"
        "        value = F.linear(spatial, self.value_weight, self.value_bias).float()\n"
        "        centered = scores - scores.mean(dim=-1, keepdim=True)\n"
        "        return value + centered, hidden, action",
    )


def action_heads_network(source):
    source = base.replace_once(source, 'MIXER_ARCHITECTURE = "qplex_pooled_dueling_v0"',
                               'MIXER_ARCHITECTURE = "qplex_pooled_action_heads"')
    source = base.replace_once(
        source,
        "            nn.Linear(state_dim + 2 * action_dim, action_dim), nn.ReLU(), nn.Linear(action_dim, 1),\n"
        "        )",
        "            nn.Linear(state_dim + 2 * action_dim, action_dim), nn.ReLU(), nn.Linear(action_dim, 4),\n"
        "        )\n"
        "        self.state_gate = nn.Linear(state_dim, 4)",
    )
    source = base.replace_once(
        source,
        "        nn.init.constant_(self.weight_head[-1].bias, math.log(math.expm1(1.0 - 1e-4)))",
        "        nn.init.zeros_(self.state_gate.weight)\n"
        "        nn.init.zeros_(self.state_gate.bias)\n"
        "        # Distinct initial head values let the gate learn while their average stays at one.\n"
        "        with torch.no_grad():\n"
        "            initial_weights = self.weight_head[-1].bias.new_tensor([0.97, 0.99, 1.01, 1.03])\n"
        "            self.weight_head[-1].bias.copy_(torch.expm1(initial_weights - 1e-4).log())",
    )
    return base.replace_once(
        source,
        "        return F.softplus(self.weight_head(combined).squeeze(-1)) + 1e-4",
        "        positive_heads = F.softplus(self.weight_head(combined)) + 1e-4\n"
        "        gates = self.state_gate(state_features).softmax(dim=-1)\n"
        "        return (positive_heads * gates.unsqueeze(1)).sum(dim=-1)",
    )


VARIANTS = {
    "QPLEX-EMA": (13, ema_learning),
    "QPLEX-DuelingQ": (11, dueling_network),
    "QPLEX-ActionHeads": (11, action_heads_network),
}


def build(out, algorithm, protocol, *, hard_minutes=35):
    section, edit = VARIANTS[algorithm]
    return base.build(out, protocol, algorithm=algorithm, source_edits={section: edit},
                      hard_minutes=hard_minutes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build QPLEX variants and their Value notebook paste cells.")
    parser.add_argument("--algorithm", choices=tuple(VARIANTS), action="append")
    parser.add_argument("--protocol", choices=base.PROTOCOLS, action="append")
    parser.add_argument("--hard-minutes", type=int, default=35,
                        help="Hard training budget in minutes (default: 35; Easy: 25).")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    for algorithm in args.algorithm or VARIANTS:
        for protocol in args.protocol or base.PROTOCOLS:
            print(build(args.out, algorithm, protocol, hard_minutes=args.hard_minutes))
