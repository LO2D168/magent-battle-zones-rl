import argparse
import ast
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
REVISION = "4348320936e6de31b431ffd9c97642b6ae20fd3b"
SUBMISSION = "notebooks/submission"
VERSION = "VDN-H8-Survival"
OUTPUT = ROOT / "local/versions" / VERSION / "kaggle"


def from_revision(path):
    return subprocess.check_output(["git", "show", f"{REVISION}:{path}"], cwd=ROOT).decode("utf-8")


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}.")
    return source.replace(old, new, 1)


def definitions(source, names):
    matching = {
        node.name: ast.get_source_segment(source, node)
        for node in ast.parse(source).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
    }
    return "\n\n\n".join(matching[name] for name in names)


def network_cell(base, historical):
    base = replace_once(base, 'ALG_NAME = "vdn_h8"', 'ALG_NAME = "vdn_h8_survival"')
    base = replace_once(base, "        greedy = self.network(obs).argmax(-1)\n"
                        "        return F.one_hot(greedy, num_classes=bz.N_ACTIONS).float() * 25.0",
                        "        q = self.network(obs)\n"
                        "        logits = F.one_hot(q.argmax(-1), num_classes=bz.N_ACTIONS).float() * 25.0\n"
                        "        return logits.masked_fill(q == MASKED_Q, MASKED_Q)")
    base = base.rstrip() + "\n\n\nMASKED_Q = -1.e4"
    return base + "\n\n\n" + definitions(historical, ("SurvivalAgentQ",))


def learning_cell(base, historical):
    helpers = definitions(historical, ("epsilon_values", "guidance_probabilities", "behavior_actions"))
    start = base.index("def epsilon_values(")
    end = base.index("def risk_prediction_loss(", start)
    base = base[:start] + helpers + "\n\n\n" + base[end:]
    for old, new in (
        ("# Section 6 (VDN-H8): Additive Double VDN (sum / 81) + H8 guidance/margin/risk",
         "# Section 6 (VDN-H8-Survival): warm-start, restricted actions, and death shaping"),
        ("gamma=0.99, lr=2e-4", "gamma=0.99, lr=1e-4"),
        ("epsilon_end=0.08", "epsilon_start=0.35, epsilon_end=0.08"),
        ("risk_loss_weight=0.2, teacher_weight=0.5, margin=0.2,",
         "risk_loss_weight=0.2, teacher_weight=0.5, margin=0.2,\n"
         "    extra_death_penalty=0.25, margin_end=0.1, margin_decay_updates=10000,"),
        ("def train_one_setting(", (HERE / "survival_helpers.py").read_text(encoding="utf-8").rstrip()
         + "\n\n\ndef train_one_setting("),
        ("    online = AgentQ().to(device=DEVICE, memory_format=torch.channels_last)",
         "    online = load_parent_model(setting, guarded=True).to(device=DEVICE, memory_format=torch.channels_last)"),
        ("                 weak=0, escape_available=0, escape_taken=0)",
         "                 weak=0, escape_available=0, escape_taken=0,\n"
         "                 guarded_decisions=0, guarded_attacks=0)"),
        ("                   teacher_loss=imitation, q_tot_mean=q_tot,",
         "                   teacher_loss=imitation, teacher_weight=survival_margin(updates, cfg), q_tot_mean=q_tot,"),
        ("            kind, opponent = sampler()\n            live = set(env.agents)",
         "            kind, opponent = sampler()\n            live = set(env.agents)\n            earlier_deaths = 0"),
        ("                weakness = weakness[:, 0]", "                weakness = weakness[:, 0]\n"
         "                available = q != MASKED_Q\n"
         "                labels &= available\n"
         "                legal &= available"),
        ("                                                             epsilon, explore_rng, advice_rng, cfg)",
         "                                                             epsilon, explore_rng, advice_rng, cfg, available)\n"
         "                is_attack = chosen >= len(MOVE_OFFSETS)\n"
         "                guarded = ~available[:, -1]\n"
         "                stats[\"guarded_decisions\"] += int(guarded.sum())\n"
         "                stats[\"guarded_attacks\"] += int((guarded & is_attack).sum())"),
        ("                replay.add(before, following, actions, alive, bootstrap, labels_by_slot, trust, reward, not finished)",
         "                episode_stats = env.get_stats()\n"
         "                deaths = episode_stats[\"red_deaths\"]\n"
         "                reward = survival_reward(reward, deaths - earlier_deaths, cfg)\n"
         "                earlier_deaths = deaths\n"
         "                replay.add(before, following, actions, alive, bootstrap, labels_by_slot, trust, reward, not finished)"),
        ('                    loss = td + cfg["risk_loss_weight"] * risk + cfg["teacher_weight"] * imitation',
         '                    loss = td + cfg["risk_loss_weight"] * risk + survival_margin(updates, cfg) * imitation'),
        ("                    episodes.append(dict(env.get_stats(), training_opponent=kind))",
         "                    episodes.append(dict(episode_stats, training_opponent=kind))"),
        ("                    config=cfg, gpu=torch.cuda.get_device_name(DEVICE),",
         "                    parent_script_version_id=PARENT_SCRIPT_VERSION_ID,\n"
         "                    parent_state_sha256=PARENT_STATES[setting][1],\n"
         "                    config=cfg, gpu=torch.cuda.get_device_name(DEVICE),"),
    ):
        base = replace_once(base, old, new)

    diagnostics = definitions(historical, ("score_h8_pair", "run_h8_matches"))
    diagnostics = replace_once(diagnostics, "KaggleHeuristicBot(seed=seed + 2)", "heuristic_policy")
    start = diagnostics.index("    for update in (10000, 20000):")
    end = diagnostics.index("    rows = []", start)
    diagnostics = diagnostics[:start] + diagnostics[end:]
    diagnostics = replace_once(diagnostics, "teacher_sha256=TEACHER_SHA, parent_script_version_id=376688372,",
                               "teacher_sha256=HEURISTIC_SHA256, parent_script_version_id=PARENT_SCRIPT_VERSION_ID,")
    return base.rstrip() + "\n\n\n" + diagnostics


def build(out):
    notebook = json.loads(from_revision(f"{SUBMISSION}/A_value_based.ipynb"))
    source = f"{SUBMISSION}/versions/source"
    parent = f"{source}/VDN-H8"
    old = f"{source}/{VERSION}"
    config = from_revision(f"{parent}/cell_09_config.py").rstrip() + "\n\n\n"
    config += (HERE / "parent_config.py").read_text(encoding="utf-8")
    network = network_cell(from_revision(f"{parent}/cell_11_network.py"),
                           from_revision(f"{old}/cell_11_network.py"))
    learning = learning_cell(from_revision(f"{parent}/cell_13_learning.py"),
                             from_revision(f"{old}/cell_13_learning.py"))
    out.mkdir(parents=True, exist_ok=True)
    for index, name, contents in ((9, "config", config), (11, "network", network), (13, "learning", learning)):
        code = contents.rstrip() + "\n"
        compile(code, name, "exec")
        notebook["cells"][index]["source"] = code.splitlines(keepends=True)
        (out / f"cell_{index:02d}_{name}.py").write_text(code, encoding="utf-8", newline="\n")
    path = out / f"A_value_based_{VERSION}.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the current three-cell VDN-H8-Survival notebook.")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    print(build(parser.parse_args().out))
