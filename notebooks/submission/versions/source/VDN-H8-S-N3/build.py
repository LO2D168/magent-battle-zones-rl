import argparse
from copy import deepcopy
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / "build_h8_only.py"))
ROOT = BASE["ROOT"]
OUTPUT = ROOT / "local/versions"
SOURCE = BASE["SOURCE"]
H50 = "VDN-H8-S-H50"
N3 = "VDN-H8-S-N3-H50Self"
replace_once = BASE["replace_once"]


def control_notebook():
    read_base = BASE["read_base"]
    notebook = json.loads(read_base(f'{BASE["SUBMISSION"]}/A_value_based.ipynb'))
    config = BASE["ht50self_config"](read_base(f"{SOURCE}/cell_09_config.py"))
    network = replace_once(read_base(f"{SOURCE}/VDN-H8-S/cell_11_network.py"),
                           'ALG_NAME = "vdn_h8_s"', 'ALG_NAME = "vdn_h8_s_ht50self"')
    learning = BASE["ht50self_learning"](read_base(f"{SOURCE}/VDN-H8-S/cell_13_learning.py"))
    for index, code in ((9, config), (11, network), (13, learning)):
        notebook["cells"][index]["source"] = code.splitlines(keepends=True)
    return notebook


def h50_config(source):
    for old, new in (
        ("SELF_PLAY_RATIO = 0.3\nRANDOM_RATIO = 0.2\nTRAIN_OPPONENT_MODE = 'ht50self'",
         "SELF_PLAY_RATIO = 0.0\nRANDOM_RATIO = 0.5\nTRAIN_OPPONENT_MODE = 'heuristic_random_1_1'\n"
         f"TRAINING_VERSION = '{H50}'\nprint('Training version', TRAINING_VERSION)"),
        ("    if TRAIN_OPPONENT_MODE != 'ht50self':\n"
         "        raise ValueError('Use ht50self for the H8, self-play and Random protocol.')\n", ""),
        ("        if draw < HEURISTIC_RATIO + SELF_PLAY_RATIO:\n"
         "            return 'self_play', None\n", ""),
    ):
        source = replace_once(source, old, new)
    return source


def n3_learning(source):
    replay_start = source.index("class JointStateReplay:")
    replay_end = source.index("def global_context(", replay_start)
    n_step = (HERE / "n_step.py").read_text(encoding="utf-8")
    source = source[:replay_start] + n_step.rstrip() + "\n\n\n" + source[replay_end:]
    for old, new in (
        ("MAX_CYCLES = 500", 'ALG_NAME = "vdn_h8_s_n3_h50self"\nMAX_CYCLES = 500'),
        ("gamma=0.99, lr=2e-4,", "gamma=0.99, n_step=3, lr=2e-4,"),
        ("    obs, following = (img.reshape(-1, 13, 13, 7) for img in pair.unbind(dim=1))",
         "    obs, following, endpoint = (img.reshape(-1, 13, 13, 7) for img in pair.unbind(dim=1))"),
        ("    alive, bootstrap = slots[..., 1].bool(), slots[..., 2].bool()\n"
         "    trust = slots[..., 3].reshape(-1)",
         "    alive = slots[..., 1].bool()\n"
         "    immediate_bootstrap, endpoint_bootstrap = slots[..., 2].bool(), slots[..., 3].bool()\n"
         "    trust = slots[..., 4].reshape(-1)"),
        ("            next_online, _, risk_next, _ = online.training_values(following)\n"
         "            next_target = target(following)",
         "            immediate_q, _, risk_next, _ = online.training_values(following)\n"
         "            next_online = immediate_q if cfg[\"n_step\"] == 1 else online(endpoint)\n"
         "            next_target = target(endpoint)"),
        ("        future = target.mix(next_chosen, bootstrap, state_next, ctx_next)\n"
         "        expected = team[:, 0] + cfg[\"gamma\"] * future.masked_fill(team[:, 1] == 0, 0.0)",
         "        future = target.mix(next_chosen, endpoint_bootstrap, state_next, ctx_next)\n"
         "        discount = team[:, 1]\n"
         "        expected = team[:, 0] + discount * future.masked_fill(discount == 0, 0.0)"),
        ("risk_next.float(), (bootstrap & (team[:, 1:2] > 0)).reshape(-1))",
         "risk_next.float(), immediate_bootstrap.reshape(-1))"),
        ("    start = time.monotonic()", "    horizon = cfg[\"n_step\"]\n"
         "    if horizon < 1:\n"
         "        raise ValueError(\"n_step must be positive.\")\n\n"
         "    start = time.monotonic()"),
        ("            obs, _ = env.reset(seed=seed + ep)",
         "            obs, _ = env.reset(seed=seed + ep)\n            pending = deque()"),
        ("                replay.add(before, following, state, next_state, actions, alive, bootstrap,\n"
         "                           labels_by_slot, trust, reward, not finished, ctx_now, ctx_next)",
         "                transition = TeamTransition(before, following, state, next_state, actions, alive,\n"
         "                                            bootstrap, labels_by_slot, trust, reward,\n"
         "                                            not finished, ctx_now, ctx_next)\n"
         "                for record in n_step_records(pending, transition, horizon, cfg[\"gamma\"]):\n"
         "                    replay.add(*record)"),
    ):
        source = replace_once(source, old, new)
    return source


def build(output):
    control = control_notebook()
    edits = ((H50, 9, "cell_09_config.py", h50_config), (N3, 13, "cell_13_learning.py", n3_learning))
    for version, index, filename, edit in edits:
        notebook = deepcopy(control)
        code = edit("".join(notebook["cells"][index]["source"]))
        compile(code, filename, "exec")
        notebook["cells"][index]["source"] = code.splitlines(keepends=True)
        destination = output / version / "kaggle"
        destination.mkdir(parents=True, exist_ok=True)
        (destination / filename).write_text(code, encoding="utf-8", newline="\n")
        path = destination / f"A_value_based_{version}.ipynb"
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the VDN-H8-S H50 and N3 H50Self Kaggle trials.")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    build(parser.parse_args().out)
