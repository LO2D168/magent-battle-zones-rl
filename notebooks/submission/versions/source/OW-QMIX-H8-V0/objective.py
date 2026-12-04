def ow_td_losses(value, central_value, expected, alpha):
    expected = expected.detach()
    error = value.float() - expected
    weight = torch.where(error.detach() < 0, 1.0, alpha)
    return (weight * error.square()).mean(), F.mse_loss(central_value.float(), expected), weight.mean()


def team_losses(online, target, batch, cfg, device_type):
    pair, states, slots, labels, team = batch
    bsz, _, slot_count = pair.shape[:3]
    obs, following = (img.reshape(-1, 13, 13, 7) for img in pair.unbind(dim=1))
    state_now, state_next = states.unbind(dim=1)
    actions = slots[..., 0].long()
    alive, bootstrap = slots[..., 1].bool(), slots[..., 2].bool()
    team_bootstrap = team[:, 1].bool()
    trust = slots[..., 3].reshape(-1)
    ctx_now, ctx_next = team[:, 2:4], team[:, 4:6]

    with torch.autocast(device_type, dtype=torch.float16, enabled=device_type == "cuda"):
        now, risk_pred, risk_now, _ = online.training_values(obs)
        with torch.no_grad():
            next_online, _, risk_next, _ = online.training_values(following)

    qt = now.float().reshape(bsz, slot_count, -1)
    chosen_q = qt.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    value = online.mix(chosen_q, alive, state_now, ctx_now)
    central_value = online.critic(obs, actions, alive, state_now, ctx_now)
    with torch.no_grad():
        next_actions = next_online.float().reshape_as(qt).argmax(-1)
        future = target.critic(following, next_actions, bootstrap, state_next, ctx_next)
        expected = team[:, 0] + cfg["gamma"] * future.masked_fill(~team_bootstrap, 0.0)

    td, central_td, mean_weight = ow_td_losses(value, central_value, expected, cfg["ow_alpha"])
    risk = risk_prediction_loss(risk_pred.float(), actions.reshape(-1), risk_now.float(),
                                risk_next.float(), (bootstrap & team_bootstrap[:, None]).reshape(-1))
    valid_labels = (labels & alive[..., None]).reshape(-1, bz.N_ACTIONS)
    imitation = masked_margin(now.float(), valid_labels, cfg["margin"], trust)
    return td, central_td, risk, imitation, value.detach().mean(), mean_weight
