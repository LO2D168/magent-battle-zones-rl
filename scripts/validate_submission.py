"""Check notebook outputs, results, model interfaces, hashes, and frozen revision."""

import argparse
import json
import math
from pathlib import Path
import re
import subprocess

from battle_rl.course import HASHES, sha256, verify
from battle_rl.evaluation import MATRIX_A, METRICS, SEED, score_b
from battle_rl.freeze import notebook_digest
from battle_rl.smoke import validate_policy


def require(condition, message):
    if not condition:
        raise ValueError(message)


def notebook(path, revision):
    data = json.loads(path.read_text(encoding="utf-8"))
    require(data.get("nbformat") == 4 and data["metadata"]["battle_rl"]["source_revision"] == revision,
            f"{path.name}: wrong format or packaged revision")
    code = [cell for cell in data["cells"] if cell["cell_type"] == "code"]
    require(bool(code) and all(isinstance(cell["execution_count"], int) for cell in code),
            f"{path.name}: unexecuted code cells")
    outputs = [item for cell in code for item in cell.get("outputs", [])]
    require(bool(outputs) and all(item["output_type"] != "error" for item in outputs),
            f"{path.name}: expected executed outputs and zero error outputs")


def metrics(row):
    for key in METRICS:
        value = row[key]
        require(type(value) in (int, float) and math.isfinite(value), f"Invalid {key}")
    require(all(0 <= row[k] <= 1 for k in ("win", "draw", "loss")), "Invalid outcome rate")
    require(math.isclose(sum(row[k] for k in ("win", "draw", "loss")), 1), "Outcome rates do not sum to one")
    require(all(0 <= row[k] <= 100 for k in ("kill_pct", "death_pct")), "Invalid percentages")
    require(row["kd_ratio"] >= 0 and 1 <= row["mean_len"] <= 500, "Invalid K/D or mean length")


def validate_a_rows(evidence, family, name):
    require(evidence.get("training_opponent_mode") != "mixed", "Staff Base is for evaluation only")
    expected = {(train, setting, episodes, opponent, SEED)
                for train, setting, episodes in MATRIX_A for opponent in ("random", "base")}
    rows = evidence["rows"]
    if "family" in evidence:  # Course VDN/MAPPO v2 notebooks
        require(evidence["family"] == family.replace("_", "-") and evidence["algorithm"] == name,
                "Wrong result file for the nominated family or algorithm")
        actual = set()
        for row in rows:
            require(row["status"] == "evaluated", "Missing official evaluation")
            train, setting = row["experiment"].split("_to_")
            require(row["setting"] == setting and row["metrics"]["setting"] == setting
                    and row["episodes"] == row["metrics"]["episodes"], "Inconsistent evaluation row")
            opponent = {"random": "random", "base_policy": "base"}[row["opponent"]]
            actual.add((train, setting, row["episodes"], opponent, row["eval_seed"]))
            metrics(row["metrics"])
    else:  # Earlier team notebook format
        actual = {(r["train"], r["setting"], r["episodes"], r["opponent"], r["seed"]) for r in rows}
        for row in rows:
            metrics(row)
    require(actual == expected and len(rows) == len(expected), "Invalid or duplicated protocol rows")


def a_revisions(freeze):
    families = {"value_based", "policy_based"}
    if "a_revisions" not in freeze:  # Earlier freeze records used one tagged revision.
        return dict.fromkeys(families, freeze["revision"])
    revisions = freeze["a_revisions"]
    require(isinstance(revisions, dict) and set(revisions) == families, "Expected both A source revisions")
    for revision in revisions.values():
        require(isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision),
                "Expected a full A source commit SHA")
        resolved = subprocess.check_output(["git", "rev-parse", "--verify", f"{revision}^{{commit}}"], text=True)
        require(resolved.strip() == revision, "A revision must identify a commit")
    return revisions


def validate_a(folder, freeze):
    import torch

    entries = json.loads((folder / "results_A.json").read_text(encoding="utf-8"))
    require(len(freeze["algorithms"]) == 2 and set(entries) == set(freeze["algorithms"]), "Expected two algorithms")
    require(set(freeze["algorithms"]) == {"value_based", "policy_based"}, "Expected both family keys")
    revisions = a_revisions(freeze)
    for family, name in freeze["algorithms"].items():
        require(re.fullmatch(r"[a-z][a-z0-9_-]*", name), "Invalid algorithm filename")
        notebook(folder / f"A_{family}.ipynb", revisions[family])
        evidence = entries[family]
        duration = evidence["training_seconds"]
        require(type(duration) in (int, float) and 0 < duration <= 3600, "Invalid training duration")
        validate_a_rows(evidence, family, name)
        for setting in ("easy", "hard"):
            filename = f"{name}_{setting}.pt"
            require(sha256(folder / filename) == freeze["model_sha256"][filename], f"Model hash mismatch: {filename}")
            validate_policy(folder / filename, torch)
    require(freeze["nominated_model"] in freeze["model_sha256"], "Missing nomination")
    require(notebook_digest(folder / "evaluation_B.ipynb") == freeze["b_notebook_digest"], "B freeze hash mismatch")


def validate_b(folder, freeze):
    notebook(folder / "evaluation_B.ipynb", freeze["revision"])
    require(notebook_digest(folder / "evaluation_B.ipynb") == freeze["b_notebook_digest"], "B code changed")
    model = freeze["nominated_model"]
    require(sha256(folder / model) == freeze["model_sha256"][model], "Wrong nominated policy")
    results = json.loads((folder / "results_B.json").read_text(encoding="utf-8"))
    rows = results["baselines"]
    labels = {r["baseline"] for r in rows}
    require(bool(labels) and labels == set(freeze["released_baselines"]) and len(labels) == len(rows),
            "Results must cover each released baseline once")
    for row in rows:
        metrics(row)
        require((row["setting"], row["episodes"], row["seed"]) == ("hard", 50, SEED), "Invalid B protocol")
    require(math.isclose(results["score"], score_b(rows)), "B score mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("A", "B"))
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--course", type=Path, required=True)
    args = parser.parse_args()
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{freeze['tag']}^{{commit}}"], text=True
    ).strip()
    require(revision == freeze["revision"], "Freeze tag and revision differ")
    for name in HASHES:
        verify(args.course / name)
    (validate_a if args.stage == "A" else validate_b)(args.folder, freeze)
    print(f"Submission {args.stage} validation passed at {revision}")


if __name__ == "__main__":
    main()
