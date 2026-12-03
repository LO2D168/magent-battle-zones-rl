import argparse
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PARENT = runpy.run_path(str(HERE.parent/"VDN-H8-S/build.py"))
ROOT = PARENT["ROOT"]
VERSION = "VDN-H8-S-V7"
OUT = ROOT/f"local/versions/{VERSION}/kaggle"
replace_once = PARENT["replace_once"]


def network_cell(source):
    for old, new in (
        ('ALG_NAME = "vdn_h8_s"', 'ALG_NAME = "vdn_h8_s_v7"'),
        ("return q + self.action_head(hidden).squeeze(-1), hidden, action",
         "return q + self.action_head(hidden).squeeze(-1), hidden, action, spatial"),
        ("q, hidden, features = self._encode(obs)", "q, hidden, features, _ = self._encode(obs)"),
    ):
        source = replace_once(source, old, new)
    return source.rstrip() + "\n\n\n" + (HERE/"individual_network.py").read_text(encoding="utf-8")


def learning_cell(source):
    helper = (HERE/"individual_learning.py").read_text(encoding="utf-8").rstrip()
    for old, new in (
        ("TEACHER_WEIGHT = 0.5", "TEACHER_WEIGHT = 0.5\nINDIVIDUAL_TD_WEIGHT = 0.5"),
        ("(capacity, TEAM_SLOTS, 4)", "(capacity, TEAM_SLOTS, 5)"),
        ("labels, trust, team_reward, team_bootstrap):",
         "labels, trust, team_reward, team_bootstrap, personal_rewards):"),
        ("np.column_stack((actions, alive, bootstrap, trust))",
         "np.column_stack((actions, alive, bootstrap, trust, personal_rewards))"),
        ("state_before, state_after):", "state_before, state_after, personal_rewards):"),
        ("super().add(obs, following, actions, alive, bootstrap, labels, trust, reward, team_bootstrap)",
         "super().add(obs, following, actions, alive, bootstrap, labels, trust, reward,\n"
         "                      team_bootstrap, personal_rewards)"),
        ("def vdn_losses(", helper + "\n\n\ndef vdn_losses("),
        ("        now, risk_prediction, risk_now, _ = online.training_values(obs)",
         "        now, personal_now, hidden, features = online.both_heads(obs)\n"
         "        risk_prediction = online.local_q.risk_head(hidden).squeeze(-1)\n"
         "        risk_now, _ = local_tactics(features)"),
        ("            next_online, _, risk_next, _ = online.training_values(following)\n"
         "            next_target = target(following)",
         "            next_online, personal_online, _, next_features = online.both_heads(following)\n"
         "            risk_next, _ = local_tactics(next_features)\n"
         "            next_target, personal_target, _, _ = target.both_heads(following)"),
        ("    risk = risk_prediction_loss(risk_prediction.float(), actions.reshape(-1), risk_now.float(),\n"
         "                                risk_next.float(), (bootstrap & team[:, 1:2].bool()).reshape(-1))",
         "    next_alive = bootstrap & team[:, 1:2].bool()\n"
         "    risk = risk_prediction_loss(risk_prediction.float(), actions.reshape(-1), risk_now.float(),\n"
         "                                risk_next.float(), next_alive.reshape(-1))\n"
         "    individual = individual_td_loss(personal_now, personal_online, personal_target, actions,\n"
         "                                    slots[..., 4], alive, next_alive, cfg[\"gamma\"])"),
        ("return td, risk, imitation", "return td, risk, imitation, individual"),
        ("    team_reward = sum(rewards.get(name, 0.) for name in red_slots) / len(red_slots)\n"
         "    return next_obs, bootstrap, team_reward",
         "    personal_rewards = tuple(rewards.get(name, 0.) for name in red_slots)\n"
         "    team_reward = sum(personal_rewards) / len(red_slots)\n"
         "    return next_obs, bootstrap, team_reward, personal_rewards"),
        ("online = StateLearner()", "online = TwinHeadLearner()"),
        ("td, risk, imitation, loss = [float(x) for x in latest] if latest else [None] * 4",
         "td, risk, imitation, individual, loss = [float(x) for x in latest] if latest else [None] * 5"),
        ("                   teacher_loss=imitation, epsilon_mean=",
         "                   teacher_loss=imitation, individual_td_loss=individual, epsilon_mean="),
        ("                following, bootstrap, reward = vdn_transition(red_slots, live, obs, rewards, terms, truncs, finished)",
         "                following, bootstrap, reward, personal_rewards = vdn_transition(\n"
         "                    red_slots, live, obs, rewards, terms, truncs, finished)"),
        ("                           not finished, state_before, state_after)",
         "                           not finished, state_before, state_after, personal_rewards)"),
        ("                    td, risk, imitation = vdn_losses(online, target, batch, cfg, DEVICE.type)\n"
         "                    loss = td + cfg[\"risk_loss_weight\"] * risk + TEACHER_WEIGHT * imitation",
         "                    td, risk, imitation, individual = vdn_losses(online, target, batch, cfg, DEVICE.type)\n"
         "                    loss = (td + cfg[\"risk_loss_weight\"] * risk + TEACHER_WEIGHT * imitation\n"
         "                            + INDIVIDUAL_TD_WEIGHT * individual)"),
        ("for item in (td, risk, imitation, loss)", "for item in (td, risk, imitation, individual, loss)"),
        ('algorithm="double_vdn_s",', 'algorithm="double_vdn_s_v7",'),
        ("                    parent_script_version_id=376688372,",
         "                    parent_script_version_id=376842367, individual_td_weight=INDIVIDUAL_TD_WEIGHT,"),
    ):
        source = replace_once(source, old, new)
    return source


def build(out):
    notebook, network, learning = PARENT["source_cells"]()
    return PARENT["write_notebook"](out, VERSION, notebook, network_cell(network), learning_cell(learning))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the VDN-H8-S V7 Kaggle cells.")
    parser.add_argument("--out", type=Path, default=OUT)
    print(build(parser.parse_args().out))
