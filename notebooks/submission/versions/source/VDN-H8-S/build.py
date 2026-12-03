import argparse
import ast
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PARENT_REVISION = "f96bab89ef3372a80424559ae05ef74628ecbb05"
NOTEBOOK_PATH = "notebooks/submission/A_value_based.ipynb"


def replace_once(source, original, replacement):
    if source.count(original) != 1:
        raise ValueError(f"Source must contain one occurrence of {original!r}.")
    return source.replace(original, replacement, 1)


def replace_between(source, first, last, replacement=""):
    start = source.index(first)
    end = source.index(last, start)
    return source[:start] + replacement + source[end:]


def network_cell(source, state_class):
    for old, new in (
        ('ALG_NAME = "vdn_h8"', 'ALG_NAME = "vdn_h8_s"'),
        ("    actor = PolicyLogits(deepcopy(model).cpu().eval()).eval()",
         "    local_model = model.local_q if isinstance(model, StateLearner) else model\n"
         "    actor = PolicyLogits(deepcopy(local_model).cpu().eval()).eval()"),
    ):
        source = replace_once(source, old, new)
    return "\n\n".join((source.rstrip(), state_class, (HERE/"state_network.py").read_text(encoding="utf-8")))


def learning_cell(source):
    source = replace_between(source, "def bank_name(", "TEAM_SLOTS = 81")
    source = replace_between(source, "def vdn_bank_file(", "def vdn_transition(")
    source = source[:source.index("\nfrom collections import Counter, defaultdict")].rstrip() + "\n"
    for old, new in (
        ("import hashlib\nimport io\nimport zipfile\n", ""),
        ('BANK_PROTOCOL = "iql0f-h8-v4-bank-4"\nSNAPSHOT_EPISODES = (1, 3, 7)\n'
         "CHECKPOINT_EVERY_UPDATES = 10000\n", ""),
        ('VDN_BANK_PROTOCOL = "vdn-h8-bank-1"\n', ""),
        ("        return self.obs[rows].float(), self.slots[rows], self.labels[rows], self.team[rows]",
         "        return self.batch_at(rows)\n\n"
         "    def batch_at(self, rows):\n"
         "        return self.obs[rows].float(), self.slots[rows], self.labels[rows], self.team[rows]"),
        ("def team_value(q, actions, live):",
         (HERE/"state_learning.py").read_text(encoding="utf-8").rstrip() + "\n\n\ndef team_value(q, actions, live):"),
        ("    pair, slots, labels, team = batch", "    pair, slots, labels, team, states, contexts = batch"),
        ("        now, risk_prediction, risk_now, _ = online.training_values(obs)",
         "        now, risk_prediction, risk_now, _ = online.training_values(obs)\n"
         "        current_bias = online.state_baseline(states[:, 0], contexts[:, 0]).squeeze(-1)"),
        ("            next_target = target(following)", "            next_target = target(following)\n"
         "            next_bias = target.state_baseline(states[:, 1], contexts[:, 1]).squeeze(-1)"),
        ("    value = team_value(qt, actions, alive)", "    value = team_value(qt, actions, alive) + current_bias.float()"),
        ("    future = team_value(next_target.reshape_as(qt), next_actions, bootstrap)",
         "    future = team_value(next_target.reshape_as(qt), next_actions, bootstrap) + next_bias.float()"),
        ('    mode = "random_h8_v4_snapshots" if os.environ.get("V4_BANK_DIR") else "random_h8_vdn_snapshots"',
         '    mode = "random_h8"'),
        ("Training opponents must be Random, H8 or the selected local snapshot bank.",
         "Training opponents must be Random or H8. Staff Base is used for evaluation."),
        ('    if setting == "easy" and mode == "random_h8_v4_snapshots":\n'
         '        vdn_bank("hard", TRAIN_SEEDS["hard"], torch.device("cpu"), cfg)\n'
         '    bank = vdn_bank(setting, seed, DEVICE, cfg)\n', ""),
        ("            kind, rival = bank.begin_episode(ep, online)",
         "            kind = choose_training_opponent(seed, ep)"),
        ('                    blue_actions = blue_h8.act(blue_obs) if kind == "h8" else greedy_actions(rival, blue_obs, DEVICE)',
         '                    blue_actions = blue_h8.act(blue_obs)'),
        ("    history, episodes, checkpoints = [], [], []", "    history, episodes = [], []"),
        ("                    if updates % CHECKPOINT_EVERY_UPDATES == 0 and time.monotonic() < deadline - 2:\n"
         "                        checkpoints.append(save_step_checkpoint(online, setting, steps, updates))\n", ""),
        ("    bank.save()\n", ""),
        ('                    snapshot_protocol=bank.meta["protocol"], snapshots=bank.hashes, history=history,\n'
         '                    checkpoints=checkpoints, episode_opponents=[e["training_opponent"] for e in episodes])',
         '                    history=history, episode_opponents=[e["training_opponent"] for e in episodes])'),
        ("    online = AgentQ().to(device=DEVICE, memory_format=torch.channels_last)",
         "    online = StateLearner().to(device=DEVICE, memory_format=torch.channels_last)"),
        ('    replay = JointReplay(cfg["capacity"], DEVICE)', '    replay = StateJointReplay(cfg["capacity"], DEVICE)'),
        ("    env = bz.parallel_env(setting, max_cycles=500, seed=seed, step_reward=0.,",
         "    env = bz.parallel_env(setting, max_cycles=MAX_CYCLES, seed=seed, step_reward=0.,"),
        ("            live = set(env.agents)\n            while time.monotonic() < deadline:",
         "            live = set(env.agents)\n            tick = 0\n"
         "            state_before = state_sample(env, live, tick, False)\n"
         "            while time.monotonic() < deadline:"),
        ("                replay.add(before, following, actions, alive, bootstrap, labels_by_slot, trust, reward, not finished)",
         "                tick += 1\n"
         "                state_after = state_sample(env, live, tick, finished)\n"
         "                replay.add(before, following, actions, alive, bootstrap, labels_by_slot, trust, reward,\n"
         "                           not finished, state_before, state_after)\n"
         "                state_before = state_after"),
        ('algorithm="double_vdn", setting=setting, seed=seed,',
         'algorithm="double_vdn_s", setting=setting, seed=seed,\n'
         '                    state_shape=STATE_SHAPE, state_context=["remaining_fraction", "survivor_difference"],\n'
         '                    parent_script_version_id=376688372,'),
    ):
        source = replace_once(source, old, new)
    return source


def source_cells():
    notebook = json.loads(subprocess.check_output(
        ["git", "show", f"{PARENT_REVISION}:{NOTEBOOK_PATH}"], cwd=ROOT,
    ))
    example = (HERE.parent/"V1-S/cell_11_network.py").read_text(encoding="utf-8")
    state_class = next(node for node in ast.parse(example).body
                       if isinstance(node, ast.ClassDef) and node.name == "StateBaseline")
    network = network_cell("".join(notebook["cells"][11]["source"]), ast.get_source_segment(example, state_class))
    learning = learning_cell("".join(notebook["cells"][13]["source"]))
    return notebook, network, learning


def write_notebook(out, version, notebook, network, learning):
    out.mkdir(parents=True, exist_ok=True)
    for index, name, content in ((11, "network", network), (13, "learning", learning)):
        code = content.rstrip() + "\n"
        compile(code, name, "exec")
        notebook["cells"][index]["source"] = code.splitlines(keepends=True)
        (out/f"cell_{index}_{name}.py").write_text(code, encoding="utf-8", newline="\n")
    path = out/f"A_value_based_{version}.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+"\n", encoding="utf-8", newline="\n")
    return path


def build(out):
    return write_notebook(out, "VDN-H8-S", *source_cells())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build VDN-H8-S with a training-only V1-S state baseline.")
    parser.add_argument("--out", type=Path, default=ROOT/"local/versions/VDN-H8-S/kaggle")
    print(build(parser.parse_args().out))
