def load_parent_model(setting, guarded=False):
    model = SurvivalAgentQ() if guarded else AgentQ()
    state = torch.load(PARENT_STATE_PATHS[setting], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model


def survival_reward(reward, newly_dead, cfg):
    return reward - cfg["extra_death_penalty"] * newly_dead / TEAM_SLOTS


def survival_margin(updates, cfg):
    progress = min(1.0, updates / cfg["margin_decay_updates"])
    return cfg["teacher_weight"] + (cfg["margin_end"] - cfg["teacher_weight"]) * progress
