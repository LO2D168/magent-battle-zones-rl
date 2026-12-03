import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[4]
BASE_REVISION = "4348320936e6de31b431ffd9c97642b6ae20fd3b"
SUBMISSION = "notebooks/submission"
SOURCE = f"{SUBMISSION}/versions/source"
ALGORITHMS = ("VDN-H8-S", "QMIX-H8")
PROTOCOLS = ("HT100", "HT50Self", "H50Self50")
OUTPUT = ROOT / "local/versions/training-protocols/kaggle"


def read_base(path):
    return subprocess.check_output(["git", "show", f"{BASE_REVISION}:{path}"], cwd=ROOT).decode("utf-8")


def h8_only_config(source):
    sampler_start = source.index("def make_opponent_sampler(")
    sampler_end = source.index("# WALL-CLOCK BUDGET:", sampler_start)
    sampler = """def make_opponent_sampler(seed):
    if TRAIN_OPPONENT_MODE != 'heuristic_only' or HEURISTIC_RATIO != 1.0:
        raise ValueError('Use heuristic_only with a 100% H8 opponent ratio.')
    if heuristic_policy is None:
        raise RuntimeError('Attach Kaggle model lo2dcoder/heuristic/PyTorch/default/1 or set HEURISTIC_POLICY_PATH.')
    return lambda: ('heuristic', heuristic_policy)


"""
    config = source[:sampler_start] + sampler + source[sampler_end:]
    config = config.replace("HEURISTIC_RATIO = 2.0 / 3.0  # 2/3 Kaggle heuristic bot, 1/3 random",
                            "HEURISTIC_RATIO = 1.0")
    return config.replace("TRAIN_OPPONENT_MODE = 'heuristic_random_2_1'",
                          "TRAIN_OPPONENT_MODE = 'heuristic_only'")


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}.")
    return source.replace(old, new, 1)


def ht50self_config(source, *, include_random=True):
    sampler_start = source.index("def make_opponent_sampler(")
    sampler_end = source.index("# WALL-CLOCK BUDGET:", sampler_start)
    mode = "ht50self" if include_random else "h50self50"
    opponents = "H8, self-play and Random" if include_random else "H8 and self-play"
    random_setup = "    random_policy = RandomPolicy(seed=seed + 901)\n" if include_random else ""
    after_heuristic = (
        "        if draw < HEURISTIC_RATIO + SELF_PLAY_RATIO:\n"
        "            return 'self_play', None\n"
        "        return 'random', random_policy\n"
        if include_random else "        return 'self_play', None\n"
    )
    sampler = f"""def make_opponent_sampler(seed):
    if TRAIN_OPPONENT_MODE != '{mode}':
        raise ValueError('Use {mode} for the {opponents} protocol.')
    if heuristic_policy is None:
        raise RuntimeError('Attach Kaggle model lo2dcoder/heuristic/PyTorch/default/1 or set HEURISTIC_POLICY_PATH.')
{random_setup}    rng = np.random.default_rng(seed + 900)

    def sample():
        draw = rng.random()
        if draw < HEURISTIC_RATIO:
            return 'heuristic', heuristic_policy
{after_heuristic}
    return sample


"""
    config = source[:sampler_start] + sampler + source[sampler_end:]
    self_play_ratio, random_ratio = (0.3, 0.2) if include_random else (0.5, 0.0)
    return replace_once(
        config,
        "HEURISTIC_RATIO = 2.0 / 3.0  # 2/3 Kaggle heuristic bot, 1/3 random\n"
        "TRAIN_OPPONENT_MODE = 'heuristic_random_2_1'",
        f"HEURISTIC_RATIO = 0.5\nSELF_PLAY_RATIO = {self_play_ratio}\nRANDOM_RATIO = {random_ratio}\n"
        f"TRAIN_OPPONENT_MODE = '{mode}'",
    )


def ht50self_learning(source):
    helper = """@torch.inference_mode()
def self_play_actions(online, observations):
    batch = torch.from_numpy(np.ascontiguousarray(observations, dtype=np.float32)).to(DEVICE)
    return online(batch).argmax(-1).cpu().numpy()


"""
    source = replace_once(source, "def train_one_setting(", helper + "def train_one_setting(")
    source = replace_once(source, "                    commands.update(zip(blue, map(int, opponent.act(blue_obs))))",
                          "                    if kind == 'self_play':\n"
                          "                        blue_actions = self_play_actions(online, blue_obs)\n"
                          "                    else:\n"
                          "                        blue_actions = opponent.act(blue_obs)\n"
                          "                    commands.update(zip(blue, map(int, blue_actions)))")
    return replace_once(
        source,
        "                    heuristic_ratio=HEURISTIC_RATIO, training_opponent_mode=TRAIN_OPPONENT_MODE,",
        "                    heuristic_ratio=HEURISTIC_RATIO, self_play_ratio=SELF_PLAY_RATIO,\n"
        "                    random_ratio=RANDOM_RATIO, training_opponent_mode=TRAIN_OPPONENT_MODE,",
    )


def build(output, protocol="HT100"):
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown training protocol: {protocol}")
    template = read_base(f"{SUBMISSION}/A_value_based.ipynb")
    base_config = read_base(f"{SOURCE}/cell_09_config.py")
    config = (
        h8_only_config(base_config) if protocol == "HT100"
        else ht50self_config(base_config, include_random=protocol == "HT50Self")
    )
    learner_protocol = "HT100" if protocol == "HT100" else "HT50Self"

    paths = []
    for algorithm in ALGORITHMS:
        version = f"{algorithm}-{protocol}"
        destination = output / protocol / version
        destination.mkdir(parents=True, exist_ok=True)
        notebook = json.loads(template)
        network = read_base(f"{SOURCE}/{algorithm}/cell_11_network.py")
        slug = algorithm.lower().replace("-", "_")
        network = replace_once(network, f'ALG_NAME = "{slug}"',
                               f'ALG_NAME = "{slug}_{learner_protocol.lower()}"')
        learning = read_base(f"{SOURCE}/{algorithm}/cell_13_learning.py")
        if learner_protocol == "HT50Self":
            learning = ht50self_learning(learning)
        for index, filename, code in (
            (9, "cell_09_config.py", config),
            (11, "cell_11_network.py", network),
            (13, "cell_13_learning.py", learning),
        ):
            compile(code, filename, "exec")
            notebook["cells"][index]["source"] = code.splitlines(keepends=True)
            (destination / filename).write_text(code, encoding="utf-8", newline="\n")
        path = destination / f"A_value_based_{version}.ipynb"
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the VDN-H8-S and QMIX-H8 opponent-protocol trials.")
    parser.add_argument("--protocol", choices=PROTOCOLS, action="append")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    for protocol in args.protocol or ("HT100",):
        for path in build(args.out, protocol):
            print(path)
