"""Run the unchanged starter-kit evaluator with the assignment's episode matrix."""

import argparse
import json
import math
from pathlib import Path

from battle_rl.course import starter_namespace

SEED = 20261216
MATRIX_A = (
    ("easy", "easy", 20),
    ("hard", "hard", 50),
    ("easy", "hard", 50),
)
METRICS = ("win", "draw", "loss", "kill_pct", "death_pct", "kd_ratio", "mean_len")


def _metrics(result):
    return {key: float(result[key]) for key in METRICS}


def evaluate_a(kit, policies, baselines):
    if set(policies) != {"easy", "hard"} or set(baselines) != {"easy", "hard"}:
        raise ValueError("Supply both training policies and the course-specified base for each setting")
    if kit["EVAL_SEED"] != SEED:
        raise ValueError("Official seed differs from the pinned starter kit")
    actors = {setting: kit["load_policy"](path) for setting, path in policies.items()}
    bases = {setting: kit["load_policy"](path) for setting, path in baselines.items()}
    evaluate = kit["evaluate"]
    rows = []
    for training, setting, episodes in MATRIX_A:
        for opponent in ("random", "base"):
            kit["seed_everything"](SEED)
            blue = kit["RandomPolicy"](seed=7) if opponent == "random" else bases[setting]
            metrics = _metrics(evaluate(actors[training], blue, setting, n_episodes=episodes, seed=SEED))
            rows.append(dict(train=training, setting=setting, opponent=opponent, episodes=episodes, seed=SEED, **metrics))
    return rows


def evaluate_b(kit, policy, baselines):
    if kit["EVAL_SEED"] != SEED or not baselines:
        raise ValueError("Subtask B requires the pinned official seed and released baselines")
    red = kit["load_policy"](policy)
    rows = []
    for label, path in sorted(baselines.items()):
        kit["seed_everything"](SEED)
        blue = kit["load_policy"](path)
        result = _metrics(kit["evaluate"](red, blue, "hard", n_episodes=50, seed=SEED))
        rows.append(dict(baseline=label, setting="hard", episodes=50, seed=SEED, **result))
    return {"baselines": rows, "score": score_b(rows)}


def score_b(rows):
    """Assignment §5 score for the currently published formula."""
    return math.fsum(
        0.8 * (r["win"] + 0.5 * r["draw"])
        + 0.2 * (r["kill_pct"] - r["death_pct"] + 100) / 200
        for r in rows
    ) / len(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starter", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True, help="JSON mapping from labels to baseline paths")
    parser.add_argument("--output", type=Path, default=Path("results_B.json"))
    args = parser.parse_args()
    data = evaluate_b(starter_namespace(args.starter), args.policy, json.loads(args.baselines.read_text(encoding="utf-8")))
    write_json(args.output, data)


if __name__ == "__main__":
    main()
