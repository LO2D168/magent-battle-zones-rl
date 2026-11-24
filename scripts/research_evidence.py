"""Render comparable manifest rows and optional local research briefs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from battle_rl.evaluation import METRICS


def table(manifests):
    groups = defaultdict(list)
    for item in manifests:
        if item["status"] != "completed":
            continue
        for row in item["evaluation"]:
            if any(key not in row for key in METRICS):
                raise ValueError(f"Incomplete evaluation row for {item['run_id']}")
            key = (row["train"], row["setting"], row["opponent"], row["protocol"],
                   tuple(row["seeds"]), row["episodes"], item["training"]["budget_seconds"],
                   item["hardware"]["comparison_group"])
            groups[key].append((item, row))
    text = ["# Measured comparisons", ""]
    if not groups:
        text.append("No completed comparable runs have been registered.")
    for key, rows in sorted(groups.items()):
        train, setting, opponent, protocol, seeds, episodes, budget, hardware = key
        text.extend([
            f"## {train} to {setting} against {opponent}",
            "",
            f"Protocol `{protocol}`, seeds {list(seeds)}, episodes {episodes}, budget {budget}s, hardware `{hardware}`.",
            "",
            "| Family | Version | Win | Draw | Loss | Kill % | Death % | K/D | Training s | Run |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for item, row in sorted(rows, key=lambda pair: pair[0]["run_id"]):
            values = [f"{row[name]:.3f}" for name in METRICS[:-1]]
            fields = [item["family"], item["algorithm_version"], *values,
                      f"{item['training']['actual_seconds']:.2f}", item["run_id"]]
            text.append("| " + " | ".join(fields) + " |")
        text.append("")
    return "\n".join(text).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--report", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    records = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted(args.runs.glob("*/manifest.json"))]
    if args.run:
        known = {item["run_id"] for item in records}
        if set(args.run) - known:
            parser.error("Some selected run IDs were not found")
        records = [item for item in records if item["run_id"] in args.run]
    result = table(records)
    if args.report:
        result += "\n# Selected version reports\n"
        for report in args.report:
            result += "\n" + report.read_text(encoding="utf-8").strip() + "\n"
    if args.out:
        args.out.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
