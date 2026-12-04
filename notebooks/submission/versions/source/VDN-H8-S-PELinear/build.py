import argparse
from copy import deepcopy
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / "build_h8_only.py"))
ROOT = BASE["ROOT"]
SOURCE = BASE["SOURCE"]
ALGORITHM = "VDN-H8-S-PELinear"
OUTPUT = ROOT / "local/versions" / ALGORITHM / "kaggle"
PROTOCOLS = {
    "H2R1": ("heuristic_random_2_1", "2.0 / 3.0", 0.0, "1.0 / 3.0"),
    "H50": ("heuristic_random_1_1", "0.5", 0.0, "0.5"),
    "H100": ("heuristic_only", "1.0", 0.0, "0.0"),
    "HT50Self": ("ht50self", "0.5", 0.30, "0.20"),
    "H50Self50": ("h50self50", "0.5", 0.50, "0.0"),
    "Random": ("random", "0.0", 0.0, "1.0"),
}
read_base = BASE["read_base"]
replace_once = BASE["replace_once"]


def configuration_cell(source, protocol, smoke):
    mode, heuristic, self_play, random = PROTOCOLS[protocol]
    source = replace_once(source, "SMOKE_TEST = False", f"SMOKE_TEST = {smoke}")
    setup_start = source.index("HEURISTIC_RATIO =")
    setup_end = source.index("\n\n", setup_start)
    setup = (
        f"TRAINING_VERSION = {f'{ALGORITHM}-{protocol}'!r}\n"
        f"HEURISTIC_RATIO = {heuristic}\nSELF_PLAY_RATIO = {self_play}\nRANDOM_RATIO = {random}\n"
        f"TRAIN_OPPONENT_MODE = {mode!r}\n"
        "print('Training version:', TRAINING_VERSION)"
    )
    source = source[:setup_start] + setup + source[setup_end:]
    sampler_start = source.index("def make_opponent_sampler(")
    sampler_end = source.index("# WALL-CLOCK BUDGET:", sampler_start)
    sampler = '''def make_opponent_sampler(seed):
    if TRAIN_OPPONENT_MODE == 'mixed':
        raise ValueError('Staff Base is for evaluation only. Do not use mixed mode.')
    random_policy = RandomPolicy(seed=seed + 901)
    if TRAIN_OPPONENT_MODE == 'random':
        return lambda: ('random', random_policy)
    if heuristic_policy is None:
        raise RuntimeError('Attach Kaggle model lo2dcoder/heuristic/PyTorch/default/1.')
    if HEURISTIC_RATIO == 1.0:
        return lambda: ('heuristic', heuristic_policy)
    rng = np.random.default_rng(seed + 900)

    def sample():
        draw = rng.random()
        if draw < HEURISTIC_RATIO:
            return 'heuristic', heuristic_policy
        if draw < HEURISTIC_RATIO + SELF_PLAY_RATIO:
            return 'self_play', None
        return 'random', random_policy

    return sample


'''
    return source[:sampler_start] + sampler + source[sampler_end:]


def algorithm_cells():
    parent = f"{SOURCE}/VDN-H8-S"
    network = read_base(f"{parent}/cell_11_network.py")
    network = replace_once(network, 'ALG_NAME = "vdn_h8_s"', 'ALG_NAME = TRAINING_VERSION.lower().replace("-", "_")')
    network = replace_once(network, 'MIXER_ARCHITECTURE = "vdn_state_baseline_v1s"',
                           'MIXER_ARCHITECTURE = "vdn_positive_context_linear"')
    network = replace_once(network, "        self.state_baseline = StateBaseline()\n",
                           "        self.state_baseline = StateBaseline()\n"
                           "        self.credit_features = LocalFeatures()\n"
                           "        self.credit_projection = nn.Parameter(torch.zeros(1, 12))\n")
    network = replace_once(network, "    def mix(self, chosen_q, alive, state, context):\n"
                           "        vdn = chosen_q.float().masked_fill(~alive, 0.0).sum(-1) / chosen_q.shape[-1]\n",
                           "    def credit_weights(self, observations, context):\n"
                           "        batch_size = context.shape[0]\n"
                           "        local = self.credit_features(observations.float()).reshape(batch_size, -1, 10)\n"
                           "        shared = context.float().unsqueeze(1).expand(-1, local.shape[1], -1)\n"
                           "        inputs = torch.cat((local, shared), dim=-1)\n"
                           "        return 1.0 + 0.5 * torch.tanh(F.linear(inputs, self.credit_projection).squeeze(-1))\n"
                           "\n"
                           "    def mix(self, chosen_q, alive, state, context, observations):\n"
                           "        weights = self.credit_weights(observations, context)\n"
                           "        live_q = chosen_q.float().masked_fill(~alive, 0.0)\n"
                           "        vdn = (weights.masked_fill(~alive, 0.0) * live_q).sum(-1) / chosen_q.shape[-1]\n")
    learning = BASE["ht50self_learning"](read_base(f"{parent}/cell_13_learning.py"))
    learning = replace_once(learning, "online.mix(chosen_q, alive, state_now, ctx_now)",
                            "online.mix(chosen_q, alive, state_now, ctx_now, obs)")
    learning = replace_once(learning, "target.mix(next_chosen, bootstrap, state_next, ctx_next)",
                            "target.mix(next_chosen, bootstrap, state_next, ctx_next, following)")
    return network, learning


def build(output, protocols, smoke=False):
    template = json.loads(read_base(f'{BASE["SUBMISSION"]}/A_value_based.ipynb'))
    config = read_base(f"{SOURCE}/cell_09_config.py")
    network, learning = algorithm_cells()
    for protocol in protocols:
        version = f"{ALGORITHM}-{protocol}"
        notebook = deepcopy(template)
        directory = output / version
        directory.mkdir(parents=True, exist_ok=True)
        for index, label, code in ((9, "config", configuration_cell(config, protocol, smoke)),
                                   (11, "network", network), (13, "learning", learning)):
            filename = f"cell_{index:02d}_{label}.py"
            compile(code, filename, "exec")
            (directory / filename).write_text(code, encoding="utf-8", newline="\n")
            notebook["cells"][index]["source"] = code.splitlines(keepends=True)
        path = directory / f"A_value_based_{version}.ipynb"
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build PE-linear Kaggle notebooks and paste-ready cells.")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--protocol", choices=PROTOCOLS, action="append")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    build(args.out, args.protocol or PROTOCOLS, args.smoke)
