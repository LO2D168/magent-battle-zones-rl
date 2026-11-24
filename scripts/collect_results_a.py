"""Combine the two executed A notebook result files without recomputing metrics."""

import argparse
import json
from pathlib import Path

from battle_rl.evaluation import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    families = ("value_based", "policy_based")
    combined = {
        family: json.loads((args.folder / f"results_A_{family}.json").read_text(encoding="utf-8"))
        for family in families
    }
    write_json(args.folder / "results_A.json", combined)


if __name__ == "__main__":
    main()
