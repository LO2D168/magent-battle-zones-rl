def individual_td_loss(current, following_online, following_target, actions, rewards,
                       alive, bootstrap, gamma):
    chosen = current.float().gather(1, actions.reshape(-1, 1)).squeeze(1)
    with torch.no_grad():
        next_action = following_online.argmax(1, keepdim=True)
        future = following_target.float().gather(1, next_action).squeeze(1)
        expected = rewards.reshape(-1) + gamma * future.masked_fill(~bootstrap.reshape(-1), 0.)
    errors = F.smooth_l1_loss(chosen, expected, reduction="none")
    return errors.masked_fill(~alive.reshape(-1), 0.).sum() / alive.sum().clamp_min(1)
