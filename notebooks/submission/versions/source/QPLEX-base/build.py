import argparse
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / "build_h8_only.py"))
ROOT, SOURCE, SUBMISSION = (BASE[name] for name in ("ROOT", "SOURCE", "SUBMISSION"))
read_base = BASE["read_base"]
replace_once = BASE["replace_once"]

ALGORITHM = "QPLEX-base"
PROTOCOLS = ("H50Self", "H50Self50", "H100")
OUTPUT = ROOT / "local/versions/QPLEX-base/kaggle"
CELL_FILES = {9: "cell_09_config.py", 11: "cell_11_network.py", 13: "cell_13_learning.py"}


def config_cell(source, protocol, *, algorithm=ALGORITHM, hard_minutes=35):
    if protocol == "H100":
        source = BASE["h8_only_config"](source)
        source = replace_once(source, "HEURISTIC_RATIO = 1.0\n",
                              "HEURISTIC_RATIO = 1.0\nSELF_PLAY_RATIO = 0.0\nRANDOM_RATIO = 0.0\n")
    else:
        source = BASE["ht50self_config"](source, include_random=protocol == "H50Self")
    source = replace_once(source, "HARD_MINUTES = 30.0\n", f"HARD_MINUTES = {hard_minutes:.1f}\n")
    source = replace_once(
        source,
        "assert EASY_MINUTES + HARD_MINUTES <= 55.0, 'Leave a buffer under the 60-minute training limit'\n"
        "TRAINING_LIMIT_SECONDS = 60 * 60",
        "TRAINING_LIMIT_SECONDS = 60 * 60\n"
        "assert 60 * (EASY_MINUTES + HARD_MINUTES) <= TRAINING_LIMIT_SECONDS",
    )
    return replace_once(source, "\n# Staff Base policy:", f"\nTRAINING_VERSION = {algorithm + '-' + protocol!r}\n\n# Staff Base policy:")


def network_cell(source):
    source = replace_once(
        source, source.splitlines()[0], "# Section 5: local Q23 and training-only QPLEX advantage mixer",
    )
    source = replace_once(source, 'ALG_NAME = "qmix_h8"', 'ALG_NAME = TRAINING_VERSION.lower().replace("-", "_")')
    source = replace_once(source, 'MIXER_ARCHITECTURE = "qmix_hypernet_v2"',
                          'MIXER_ARCHITECTURE = "qplex_pooled_dueling_v0"')
    source = replace_once(
        source,
        "    def training_values(self, obs):\n        q, hidden, features = self._encode(obs)",
        "    def training_values(self, obs):\n"
        "        return self.training_values_with_embeddings(obs)[:4]\n\n"
        "    def training_values_with_embeddings(self, obs):\n"
        "        q, hidden, features = self._encode(obs)",
    )
    source = replace_once(source, "return q, self.risk_head(hidden).squeeze(-1), weakness, relief",
                          "return q, self.risk_head(hidden).squeeze(-1), weakness, relief, hidden")
    start, end = source.index("class QMixMixer("), source.index("class PolicyLogits(")
    mixer = (HERE / "mixer.py").read_text(encoding="utf-8").rstrip()
    source = source[:start] + mixer + "\n\n\n" + source[end:]
    return replace_once(source, "isinstance(model, QMixNet)", "isinstance(model, QPLEXNet)")


def learning_cell(source):
    source = BASE["ht50self_learning"](source)
    for old, new in (
        ("now, risk_pred, risk_now, _ = online.training_values(obs)",
         "now, risk_pred, risk_now, _, embeddings = online.training_values_with_embeddings(obs)"),
        ("next_target = target(following)", "next_target, next_embeddings = target.target_values(following)"),
        ("    qt = now.float().reshape(bsz, slot_count, -1)\n"
         "    chosen_q = qt.gather(-1, actions.unsqueeze(-1)).squeeze(-1)\n"
         "    value = online.mix(chosen_q, alive, state_now, ctx_now)",
         "    value = online.mix(now, embeddings, actions, alive, state_now, ctx_now)"),
        ("        next_actions = next_online.float().reshape_as(qt).argmax(-1)\n"
         "        next_chosen = next_target.float().reshape_as(qt).gather(-1, next_actions.unsqueeze(-1)).squeeze(-1)\n"
         "        future = target.mix(next_chosen, bootstrap, state_next, ctx_next)",
         "        next_actions = next_online.reshape(bsz, slot_count, -1).argmax(-1)\n"
         "        future = target.mix(next_target, next_embeddings, next_actions, bootstrap, state_next, ctx_next)"),
    ):
        source = replace_once(source, old, new)
    return source


def build(out, protocol, *, algorithm=ALGORITHM, source_edits=None, hard_minutes=35):
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown training protocol: {protocol}")
    if not 1 <= hard_minutes <= 35:
        raise ValueError("Hard minutes must be between 1 and 35.")
    version = f"{algorithm}-{protocol}"
    destination = out / version
    notebook = json.loads(read_base(f"{SUBMISSION}/A_value_based.ipynb"))
    qmix = f"{SOURCE}/QMIX-H8"
    cells = {
        9: config_cell(read_base(f"{SOURCE}/{CELL_FILES[9]}"), protocol,
                       algorithm=algorithm, hard_minutes=hard_minutes),
        11: network_cell(read_base(f"{qmix}/{CELL_FILES[11]}")),
        13: learning_cell(read_base(f"{qmix}/{CELL_FILES[13]}")),
    }
    for index, edit in (source_edits or {}).items():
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
    parser = argparse.ArgumentParser(description="Build QPLEX-base Value notebooks and paste cells.")
    parser.add_argument("--protocol", choices=PROTOCOLS, action="append")
    parser.add_argument("--hard-minutes", type=int, default=35,
                        help="Hard training budget in minutes (default: 35; Easy: 25).")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    for selected in args.protocol or PROTOCOLS:
        print(build(args.out, selected, hard_minutes=args.hard_minutes))
