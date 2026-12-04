def survival_imitation(q, labels, available, margin, trust):
    labels = labels & available
    informative = labels.any(1) & (available & ~labels).any(1)
    q = q.float().masked_fill(~available, torch.finfo(torch.float32).min)
    return masked_margin(q, labels & informative[:, None], margin, trust)


@torch.inference_mode()
def self_play_actions(online, observations):
    batch = torch.from_numpy(np.ascontiguousarray(observations, dtype=np.float32)).to(DEVICE)
    return online(batch).argmax(-1).cpu().numpy()
