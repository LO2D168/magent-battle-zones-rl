import argparse
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / "build_h8_only.py"))
ROOT, SOURCE, SUBMISSION = (BASE[name] for name in ("ROOT", "SOURCE", "SUBMISSION"))
read_base = BASE["read_base"]
replace_once = BASE["replace_once"]
VERSION = "OW-QMIX-H8-V0-H100"
CONTROL_ID = 377409055
OUTPUT = ROOT / "local/versions/OW-QMIX-H8-V0/kaggle" / VERSION


def config_cell(source):
    return replace_once(BASE["h8_only_config"](source), "\n# Staff Base policy:",
                        f"\nTRAINING_VERSION = {VERSION!r}\n\n# Staff Base policy:")


def network_cell(source):
    source = replace_once(source, "# Section 5 (V17 · QMIX-H8): Local action-aware Q23 + training-only monotone QMixMixer (V2)\n", "")
    source = replace_once(source, 'ALG_NAME = "qmix_h8"',
                          'ALG_NAME = TRAINING_VERSION.lower().replace("-", "_")')
    source = replace_once(source, 'MIXER_ARCHITECTURE = "qmix_hypernet_v2"',
                          'MIXER_ARCHITECTURE = "ow_qmix_independent_central_v0"')
    return replace_once(source, "TeamLearner = QMixNet", (HERE / "critic.py").read_text(encoding="utf-8").rstrip())


def learning_cell(source):
    source = replace_once(source, "# Section 6 (shared by V15 · VDN-H8-S and V17 · QMIX-H8):\n"
                          "# Uses uploaded Kaggle heuristic TorchScript model (2/3 heuristic, 1/3 random) + global-state joint replay.\n", "")
    start, end = source.index("def team_losses("), source.index("def train_one_setting(")
    source = source[:start] + (HERE / "objective.py").read_text(encoding="utf-8").rstrip() + "\n\n\n" + source[end:]
    for old, new in (
        ("CFG = dict(\n", "CFG = dict(\n    ow_alpha=0.1, central_td_weight=1.0,\n"),
        ("td, risk, imitation, loss, q_tot = [float(x) for x in latest] if latest else [None] * 5",
         "td, central_td, risk, imitation, loss, q_tot, ow_weight = (\n"
         "            [float(x) for x in latest] if latest else [None] * 7\n        )"),
        ("team_td_loss=td, risk_loss=risk,", "team_td_loss=td, risk_loss=risk,\n"
         "                   central_td_loss=central_td, ow_weight_mean=ow_weight,"),
        ("td, risk, imitation, q_tot = team_losses(online, target, batch, cfg, DEVICE.type)",
         "td, central_td, risk, imitation, q_tot, ow_weight = team_losses(online, target, batch, cfg, DEVICE.type)"),
        ("loss = td + cfg[\"risk_loss_weight\"] * risk + cfg[\"teacher_weight\"] * imitation",
         "loss = td + cfg[\"central_td_weight\"] * central_td\n"
         "                    loss = loss + cfg[\"risk_loss_weight\"] * risk + cfg[\"teacher_weight\"] * imitation"),
        ("tuple(x.detach() for x in (td, risk, imitation, loss, q_tot))",
         "tuple(x.detach() for x in (td, central_td, risk, imitation, loss, q_tot, ow_weight))"),
        ("                    config=cfg, gpu=torch.cuda.get_device_name(DEVICE),",
         f"                    control_script_version_id={CONTROL_ID}, weighting='optimistic',\n"
         "                    config=cfg, gpu=torch.cuda.get_device_name(DEVICE),"),
    ):
        source = replace_once(source, old, new)
    return source


def build(out):
    notebook = json.loads(read_base(f"{SUBMISSION}/A_value_based.ipynb"))
    parent = f"{SOURCE}/QMIX-H8"
    config = config_cell(read_base(f"{SOURCE}/cell_09_config.py"))
    network = network_cell(read_base(f"{parent}/cell_11_network.py"))
    learning = learning_cell(read_base(f"{parent}/cell_13_learning.py"))
    out.mkdir(parents=True, exist_ok=True)
    for index, name, code in ((9, "config", config), (11, "network", network), (13, "learning", learning)):
        filename = f"cell_{index:02d}_{name}.py"
        compile(code, filename, "exec")
        notebook["cells"][index]["source"] = code.splitlines(keepends=True)
        (out / filename).write_text(code, encoding="utf-8", newline="\n")
    path = out / f"A_value_based_{VERSION}.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build OW-QMIX-H8-V0 for the QMIX-H8 v32 H100 comparison.")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(build(args.out))
