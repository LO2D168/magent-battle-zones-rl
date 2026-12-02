import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[4]
BASE_REVISION = "4348320936e6de31b431ffd9c97642b6ae20fd3b"
SUBMISSION = "notebooks/submission"
SOURCE = f"{SUBMISSION}/versions/source"
ALGORITHMS = ("VDN-H8-S", "QMIX-H8")
OUTPUT = ROOT / "local/versions/h8-only/kaggle"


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


def build(output):
    template = read_base(f"{SUBMISSION}/A_value_based.ipynb")
    config = h8_only_config(read_base(f"{SOURCE}/cell_09_config.py"))
    compile(config, "cell_09_config.py", "exec")
    output.mkdir(parents=True, exist_ok=True)
    (output / "cell_09_config.py").write_text(config, encoding="utf-8", newline="\n")
    paths = []
    for version in ALGORITHMS:
        notebook = json.loads(template)
        for index, filename in ((9, "cell_09_config.py"), (11, "cell_11_network.py"), (13, "cell_13_learning.py")):
            code = config if index == 9 else read_base(f"{SOURCE}/{version}/{filename}")
            compile(code, filename, "exec")
            notebook["cells"][index]["source"] = code.splitlines(keepends=True)
        path = output / f"A_value_based_{version}_H8-only.ipynb"
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build VDN-H8-S and QMIX-H8 with H8 as the sole training opponent.")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    for path in build(parser.parse_args().out):
        print(path)
