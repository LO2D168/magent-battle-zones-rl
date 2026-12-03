import argparse
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
SURVIVAL = runpy.run_path(str(HERE.parent / "VDN-H8-Survival/build.py"))
ROOT = SURVIVAL["ROOT"]
from_revision = SURVIVAL["from_revision"]
replace_once = SURVIVAL["replace_once"]
definitions = SURVIVAL["definitions"]
SOURCE = "notebooks/submission/versions/source"
OUTPUT = ROOT / "local/versions"
PARENTS = {"VDN-H8-S1": "VDN-H8-S", "VDN-H8-S2": "VDN-H8-S-V7"}


def network_cell(base, guard, algorithm, parent):
    _, _, base = base.partition("\n")
    base = replace_once(base, f'ALG_NAME = "{parent.lower().replace("-", "_")}"',
                        f'ALG_NAME = "{algorithm.lower().replace("-", "_")}"')
    base = replace_once(base, "class StateLearner(nn.Module):",
                        "MASKED_Q = -1.e4\n\n\n" + guard + "\n\n\nclass StateLearner(nn.Module):")
    actor = "local_q" if parent.endswith("-V7") else "agent"
    base = replace_once(base, f"self.{actor} = AgentQ()", f"self.{actor} = SurvivalAgentQ()")
    base = replace_once(base, "        greedy = self.network(obs).argmax(-1)\n"
                        "        return F.one_hot(greedy, num_classes=bz.N_ACTIONS).float() * 25.0",
                        "        q = self.network(obs)\n"
                        "        logits = F.one_hot(q.argmax(-1), num_classes=bz.N_ACTIONS).float() * 25.0\n"
                        "        return logits.masked_fill(~self.network.available_actions(obs), MASKED_Q)")
    return base


def learning_cell(base, historical, individual):
    start = base.index("MAX_CYCLES =")
    base = base[start:]
    start = base.index("def behavior_actions(")
    end = base.index("def risk_prediction_loss(", start)
    behavior = definitions(historical, ("guidance_probabilities", "behavior_actions")).rstrip()
    base = base[:start] + behavior + "\n\n\n" + base[end:]
    survival_helpers = (HERE.parent / "VDN-H8-Survival/survival_helpers.py").read_text(encoding="utf-8")
    reward = definitions(survival_helpers, ("survival_reward",))
    helpers = reward + "\n\n\n" + (HERE / "learning_helpers.py").read_text(encoding="utf-8").rstrip()
    actor = "local_q" if individual else "agent"
    for old, new in (
        ("risk_loss_weight=0.2, teacher_weight=0.5,", "risk_loss_weight=0.2, extra_death_penalty=0.25, teacher_weight=0.5,"),
        ("def team_losses(", helpers + "\n\n\ndef team_losses("),
        ("    imitation = masked_margin(now.float(), valid_labels, cfg[\"margin\"], trust)",
         f"    available = online.{actor}.available_actions(obs)\n"
         "    imitation = survival_imitation(now, valid_labels, available, cfg[\"margin\"], trust)"),
        ("                 weak=0, escape_available=0, escape_taken=0)",
         "                 weak=0, escape_available=0, escape_taken=0,\n"
         "                 guarded_decisions=0, guarded_attacks=0)"),
        ("            kind, opponent = sampler()\n            live = set(env.agents)",
         "            kind, opponent = sampler()\n            live = set(env.agents)\n            earlier_deaths = 0"),
        ("                weakness = weakness[:, 0]\n",
         "                weakness = weakness[:, 0]\n"
         "                available = q != MASKED_Q\n"
         "                labels &= available\n"
         "                legal &= available\n"),
        ("                                                             epsilon, explore_rng, advice_rng, cfg)",
         "                                                             epsilon, explore_rng, advice_rng, cfg, available)\n"
         "                guarded = ~available[:, -1]\n"
         "                stats[\"guarded_decisions\"] += int(guarded.sum())\n"
         "                stats[\"guarded_attacks\"] += int((guarded & (chosen >= len(MOVE_OFFSETS))).sum())"),
        ("                    commands.update(zip(blue, map(int, opponent.act(blue_obs))))",
         "                    blue_actions = (self_play_actions(online, blue_obs) if kind == 'self_play'\n"
         "                                    else opponent.act(blue_obs))\n"
         "                    commands.update(zip(blue, map(int, blue_actions)))"),
        ("                if finished:\n                    next_state, ctx_next",
         "                episode_stats = env.get_stats()\n"
         "                deaths = episode_stats['red_deaths']\n"
         "                reward = survival_reward(reward, deaths - earlier_deaths, cfg)\n"
         "                earlier_deaths = deaths\n"
         "                if finished:\n                    next_state, ctx_next"),
        ("                    episodes.append(dict(env.get_stats(), training_opponent=kind))",
         "                    episodes.append(dict(episode_stats, training_opponent=kind))"),
        ("                    heuristic_ratio=HEURISTIC_RATIO, training_opponent_mode=TRAIN_OPPONENT_MODE,",
         "                    heuristic_ratio=HEURISTIC_RATIO, self_play_ratio=globals().get('SELF_PLAY_RATIO', 0.0),\n"
         "                    random_ratio=globals().get('RANDOM_RATIO', 1.0 - HEURISTIC_RATIO),\n"
         "                    training_opponent_mode=TRAIN_OPPONENT_MODE,"),
    ):
        base = replace_once(base, old, new)
    if individual:
        base = replace_once(base, "    # Keep team mixing and Bellman target strictly in FP32.",
                            "    next_available = online.local_q.available_actions(following)\n"
                            "    next_online = next_online.masked_fill(~next_available, MASKED_Q)\n"
                            "    personal_online = personal_online.masked_fill(~next_available, MASKED_Q)\n\n"
                            "    # Keep team mixing and Bellman target strictly in FP32.")
    return base


def algorithms():
    historical = f"{SOURCE}/VDN-H8-Survival"
    guard = definitions(from_revision(f"{historical}/cell_11_network.py"), ("SurvivalAgentQ",))
    survival_learning = from_revision(f"{historical}/cell_13_learning.py")
    for algorithm, parent in PARENTS.items():
        network = network_cell(from_revision(f"{SOURCE}/{parent}/cell_11_network.py"), guard, algorithm, parent)
        learning = learning_cell(from_revision(f"{SOURCE}/{parent}/cell_13_learning.py"),
                                 survival_learning, parent.endswith("-V7"))
        yield algorithm, network, learning


def build(output, template=None, configuration=None):
    for algorithm, network, learning in algorithms():
        destination = output / algorithm / "kaggle"
        destination.mkdir(parents=True, exist_ok=True)
        paste_cells = {11: ("cell_11_network.py", network), 13: ("cell_13_learning.py", learning)}
        for filename, code in paste_cells.values():
            compile(code, filename, "exec")
            (destination / filename).write_text(code, encoding="utf-8", newline="\n")
        if template is None:
            print(destination)
            continue
        notebook = json.loads(template.read_bytes())
        for index, (_, code) in paste_cells.items():
            notebook["cells"][index]["source"] = code.splitlines(keepends=True)
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                cell.update(outputs=[], execution_count=None)
        path = destination / f"A_value_based_{algorithm}-{configuration}.ipynb"
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the S1 and S2 algorithm cells, optionally in a selected notebook.")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--configuration")
    args = parser.parse_args()
    if bool(args.template) != bool(args.configuration):
        parser.error("Provide --template and --configuration together to package a named training version.")
    if args.configuration and not all(c.isascii() and (c.isalnum() or c in "_-") for c in args.configuration):
        parser.error("Use an ASCII configuration name with letters, digits, hyphens or underscores.")
    build(args.out, args.template, args.configuration)
