# Section 6 (V16 · VDN-H8-S-V7): Twin-Head VDN-S + auxiliary personal TD + H8 guidance/margin/risk
# Uses uploaded Kaggle heuristic TorchScript model from §4 (2/3 heuristic, 1/3 random).
MAX_CYCLES = 500
STATE_SHAPE = (45, 45, 7)
CFG = dict(
    gamma=0.99, lr=2e-4, capacity=512, batch_size=4, warmup=64,
    train_every=4, target_every=150, grad_clip=10.0, log_every=500,
    epsilon_end=0.08, epsilon_half_life=1000, epsilon_uncertainty=0.12, epsilon_weakness=0.18,
    guidance_weight=0.7, guidance_top_share=0.75, guidance_temperature=1.0,
    q_temperature=0.25, max_q_log_odds=3.0, retreat_relative_cutoff=0.5,
    risk_loss_weight=0.2, teacher_weight=0.5, margin=0.2, individual_td_weight=0.5,
)
VDN_CFG = CFG

_MOVES = np.asarray(MOVE_OFFSETS, dtype=np.int64)
_MOVE_X, _MOVE_Y = _MOVES[:, 0] + 6, _MOVES[:, 1] + 6
_MOVING = (_MOVES != 0).any(axis=1)


def score_with_kaggle_heuristic(obs):
    with torch.inference_mode():
        scores, legal = heuristic_policy.m.score_actions(torch.from_numpy(obs))
    return scores.numpy(), legal.numpy()


def teacher_set(obs, scores, legal):
    valid = legal & np.isfinite(scores)
    ranked = np.where(valid, scores.astype(np.float64), -np.inf)
    possible = valid & (ranked > ranked.max(1, keepdims=True) - 1e-5)
    counts = valid.sum(1)
    live = (obs[:, 6, 6, 1] > 0) | (obs[:, 6, 6, 2] > 0)
    informative = live & ((counts == 1) | (possible.sum(1) < counts))
    return possible & informative[:, None]


def masked_margin(q, teacher, margin, trust):
    labeled = teacher.any(1)
    floor = torch.finfo(q.dtype).min
    top = torch.where(labeled, q.masked_fill(~teacher, floor).amax(1), 0.0)
    competitor = q.masked_fill(teacher, floor).amax(1)
    hinge = (competitor - top + margin).clamp_min(0) * trust
    return hinge.masked_fill(~labeled, 0).sum() / labeled.sum().clamp_min(1)


def retreat_candidates(obs, legal, weakness, relief, cfg):
    cells = obs[:, _MOVE_Y, _MOVE_X]
    moves = legal[:, :13] & _MOVING & (cells[..., 1] == 0)
    moves &= (cells[..., 5] == 0) | (obs[:, 6, 6, 5:6] > 0)
    gains = np.where(moves & (weakness[:, None] > 0), relief[:, :13], 0.0).clip(min=0)
    best = gains.max(1, keepdims=True)
    mask = np.zeros_like(legal)
    mask[:, :13] = (gains > 0) & (gains >= cfg["retreat_relative_cutoff"] * best)
    return mask


def retreat_weight(weakness, retreat):
    return (2.0 * weakness / (1.0 + weakness)) * retreat.any(1)


def epsilon_values(q, weakness, steps, cfg):
    top = np.partition(q, -2, axis=1)[:, -2:]
    uncertainty = np.exp(-(top[:, 1] - top[:, 0]) / cfg["q_temperature"])
    decay = np.exp2(-steps / cfg["epsilon_half_life"])
    extra = cfg["epsilon_uncertainty"] * uncertainty + cfg["epsilon_weakness"] * weakness
    floor = cfg["epsilon_end"]
    return floor + (1.0 - floor) * (decay + (1.0 - decay) * extra)


def behavior_actions(q, scores, legal, labels, retreat, blend, epsilon, explore_rng, advice_rng, cfg):
    actions = q.argmax(1)
    explore = explore_rng.random(len(q)) < epsilon
    if not explore.any():
        return actions, explore, np.zeros(len(q), dtype=bool)
    qe, se, le, pe, re_, be = (x[explore] for x in (q, scores, legal, labels, retreat, blend))
    weight = cfg["guidance_weight"]
    uniform = np.full(qe.shape, 1.0 / qe.shape[1])
    active = (pe.any(1) | re_.any(1)) & (weight > 0)
    probs = uniform.copy()
    if active.any():
        top, esc = pe[active], re_[active]
        ranked = np.where(le[active] & np.isfinite(se[active]), se[active], -np.inf)
        peak = ranked.max(1, keepdims=True)
        soft = np.exp((ranked - np.where(np.isfinite(peak), peak, 0.0)) / cfg["guidance_temperature"])
        soft /= np.maximum(soft.sum(1, keepdims=True), 1e-12)
        ts = cfg["guidance_top_share"]
        h8 = ts * top / top.sum(1, keepdims=True).clip(min=1) + (1.0 - ts) * soft
        mix = np.where(top.any(1), be[active], 1.0)[:, None]
        prior = (1.0 - mix) * h8 + mix * esc / esc.sum(1, keepdims=True).clip(min=1)
        vals = qe[active].astype(np.float64)
        highest = np.where(prior > 0, vals, -np.inf).max(1, keepdims=True)
        advised_p = prior * np.exp(((vals - highest) / cfg["q_temperature"]).clip(-cfg["max_q_log_odds"], 0.0))
        probs[active] = (1.0 - weight) * uniform[active] + weight * advised_p / advised_p.sum(1, keepdims=True)
    cdf = probs.cumsum(axis=1)
    cdf[:, -1] = 1.0
    actions[explore] = (advice_rng.random((len(probs), 1)) >= cdf).sum(1)
    advised = np.zeros(len(q), dtype=bool)
    advised[explore] = active
    return actions, explore, advised


def risk_prediction_loss(predictions, actions, current_risk, next_risk, bootstrap):
    predicted = predictions.gather(1, actions[:, None]).squeeze(1)
    delta = (next_risk - current_risk).detach()
    per_row = F.smooth_l1_loss(predicted, delta, reduction="none")
    return (per_row * bootstrap).sum() / bootstrap.sum().clamp_min(1)


def individual_td_loss(current, following_online, following_target, actions, rewards, alive, bootstrap, gamma):
    chosen = current.float().gather(1, actions.reshape(-1, 1)).squeeze(1)
    with torch.no_grad():
        next_action = following_online.argmax(1, keepdim=True)
        future = following_target.float().gather(1, next_action).squeeze(1)
        expected = rewards.reshape(-1) + gamma * future.masked_fill(~bootstrap.reshape(-1), 0.0)
    errors = F.smooth_l1_loss(chosen, expected, reduction="none")
    return errors.masked_fill(~alive.reshape(-1), 0.0).sum() / alive.sum().clamp_min(1)


class JointStateReplay:
    def __init__(self, capacity, device):
        self.obs = torch.empty((capacity, 2, TEAM_SLOTS, 13, 13, 7), dtype=torch.float16, device=device)
        self.states = torch.empty((capacity, 2, *STATE_SHAPE), dtype=torch.float16, device=device)
        self.slots = torch.empty((capacity, TEAM_SLOTS, 5), dtype=torch.float32, device=device)
        self.labels = torch.empty((capacity, TEAM_SLOTS, bz.N_ACTIONS), dtype=torch.bool, device=device)
        self.team = torch.empty((capacity, 6), dtype=torch.float32, device=device)
        self.capacity, self.size, self.cursor = capacity, 0, 0

    def add(self, obs, following, state, next_state, actions, alive, bootstrap, labels, trust,
            personal_rewards, team_reward, team_bootstrap, ctx_now, ctx_next):
        slot_fields = np.column_stack((actions, alive, bootstrap, trust, personal_rewards)).astype(np.float32)
        team_fields = np.asarray((team_reward, team_bootstrap, *ctx_now, *ctx_next), dtype=np.float32)
        for dest, data in ((self.obs, np.stack((obs, following)).astype(np.float16)),
                           (self.states, np.stack((state, next_state)).astype(np.float16)),
                           (self.slots, slot_fields), (self.labels, labels), (self.team, team_fields)):
            dest[self.cursor].copy_(torch.from_numpy(data))
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, size, rng):
        rows = torch.randint(self.size, (size,), device=self.obs.device, generator=rng)
        return (self.obs[rows].float(), self.states[rows].float(),
                self.slots[rows], self.labels[rows], self.team[rows])


def global_context(tick, red_alive, blue_alive):
    return (max(0, MAX_CYCLES - tick) / float(MAX_CYCLES), (red_alive - blue_alive) / float(TEAM_SLOTS))


def team_transition(red_slots, live, following, rewards, terms, truncs, finished):
    next_obs, _ = stack_obs(following, red_slots, live.intersection(following))
    bootstrap = np.asarray(
        [not finished and n in live and n in following
         and not terms.get(n, False) and not truncs.get(n, False) for n in red_slots],
        dtype=bool,
    )
    personal_rewards = tuple(rewards.get(n, 0.0) for n in red_slots)
    team_reward = sum(personal_rewards) / len(red_slots)
    return next_obs, bootstrap, team_reward, personal_rewards


def team_losses(online, target, batch, cfg, device_type):
    pair, states, slots, labels, team = batch
    bsz, _, slot_count = pair.shape[:3]
    obs, following = (img.reshape(-1, 13, 13, 7) for img in pair.unbind(dim=1))
    state_now, state_next = states.unbind(dim=1)
    actions = slots[..., 0].long()
    alive, bootstrap = slots[..., 1].bool(), slots[..., 2].bool()
    trust = slots[..., 3].reshape(-1)
    ctx_now, ctx_next = team[:, 2:4], team[:, 4:6]

    with torch.autocast(device_type, dtype=torch.float16, enabled=device_type == "cuda"):
        now, personal_now, hidden, features = online.both_heads(obs)
        risk_pred = online.local_q.risk_head(hidden).squeeze(-1)
        risk_now, _ = local_tactics(features)
        with torch.no_grad():
            next_online, personal_online, _, next_features = online.both_heads(following)
            risk_next, _ = local_tactics(next_features)
            next_target, personal_target, _, _ = target.both_heads(following)

    # Keep team mixing and Bellman target strictly in FP32.
    qt = now.float().reshape(bsz, slot_count, -1)
    chosen_q = qt.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    value = online.mix(chosen_q, alive, state_now, ctx_now)
    with torch.no_grad():
        next_actions = next_online.float().reshape_as(qt).argmax(-1)
        next_chosen = next_target.float().reshape_as(qt).gather(-1, next_actions.unsqueeze(-1)).squeeze(-1)
        future = target.mix(next_chosen, bootstrap, state_next, ctx_next)
        expected = team[:, 0] + cfg["gamma"] * future.masked_fill(team[:, 1] == 0, 0.0)

    td = F.smooth_l1_loss(value, expected)
    next_alive = bootstrap & (team[:, 1:2] > 0)
    risk = risk_prediction_loss(risk_pred.float(), actions.reshape(-1), risk_now.float(),
                                risk_next.float(), next_alive.reshape(-1))
    individual = individual_td_loss(personal_now, personal_online, personal_target, actions,
                                    slots[..., 4], alive, next_alive, cfg["gamma"])
    valid_labels = (labels & alive[..., None]).reshape(-1, bz.N_ACTIONS)
    imitation = masked_margin(now.float(), valid_labels, cfg["margin"], trust)
    return td, risk, imitation, individual, value.detach().mean()


def train_one_setting(setting, seed, budget_seconds, cfg=None):
    if TRAIN_OPPONENT_MODE == "mixed":
        raise ValueError("Staff Base is for evaluation only. Do not use mixed mode.")
    if DEVICE.type != "cuda":
        raise RuntimeError("Enable a GPU accelerator on Kaggle.")
    if heuristic_policy is None:
        raise RuntimeError("Attach Kaggle model lo2dcoder/heuristic/PyTorch/default/1 or set HEURISTIC_POLICY_PATH.")
    if cfg is None:
        cfg = CFG

    start = time.monotonic()
    deadline = start + max(0.0, budget_seconds - 2.0)
    seed_everything(seed)
    sampler = make_opponent_sampler(seed)
    online = TwinHeadLearner().to(device=DEVICE, memory_format=torch.channels_last)
    target = deepcopy(online).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg["lr"], fused=True)
    scaler = torch.amp.GradScaler("cuda")
    replay = JointStateReplay(cfg["capacity"], DEVICE)
    replay_rng = torch.Generator(device=DEVICE).manual_seed(seed + 2)
    explore_rng = np.random.default_rng(seed + 1)
    advice_rng = np.random.default_rng(seed + 4)
    env = bz.parallel_env(setting, max_cycles=MAX_CYCLES, seed=seed, step_reward=0.0,
                          dead_penalty=-1.0, attack_penalty=-0.02)
    zero_state = np.zeros(STATE_SHAPE, dtype=np.float32)
    history, episodes, opponent_steps = [], [], {}
    stats = dict(live_decisions=0, explored=0, advised=0, followed_h8=0,
                 weak=0, escape_available=0, escape_taken=0)
    steps = updates = 0
    epsilon_sum = 0.0
    latest = None

    def log():
        td, risk, imitation, individual, loss, q_tot = [float(x) for x in latest] if latest else [None] * 6
        recent = episodes[-10:]
        row = dict(env_steps=steps, updates=updates, loss=loss, team_td_loss=td, risk_loss=risk,
                   teacher_loss=imitation, individual_td_loss=individual, q_tot_mean=q_tot,
                   epsilon_mean=epsilon_sum / max(stats["live_decisions"], 1),
                   minutes=(time.monotonic() - start) / 60.0, opponent_steps=dict(opponent_steps),
                   win=float(np.mean([e["winner"] == "red" for e in recent])) if recent else None,
                   death_pct=float(np.mean([100 * e["red_deaths"] / e["n_red"] for e in recent])) if recent else None,
                   **stats)
        history.append(row)
        print(f"[{ALG_NAME} {setting}] {row}")

    try:
        red_slots = team_names(env, "red")
        if len(red_slots) != TEAM_SLOTS:
            raise ValueError(f"Expected {TEAM_SLOTS} red slots, got {len(red_slots)}.")
        while time.monotonic() < deadline:
            ep = len(episodes)
            obs, _ = env.reset(seed=seed + ep)
            state, tick = env.state(), 0
            kind, opponent = sampler()
            live = set(env.agents)
            while time.monotonic() < deadline:
                before, alive_mask = stack_obs(obs, red_slots, live.intersection(obs))
                alive = alive_mask.astype(bool)
                red = [n for n, a in zip(red_slots, alive) if a]
                blue = [n for n in env.agents if n.startswith("blue_")]
                ctx_now = global_context(tick, len(red), len(blue))
                current = before[alive]
                scores, legal = score_with_kaggle_heuristic(current)
                labels = teacher_set(current, scores, legal)
                with torch.no_grad():
                    q, _, weakness, relief = online.training_values(torch.from_numpy(current).to(DEVICE))
                    values = torch.cat((q, weakness[:, None], relief), dim=1).cpu().numpy()
                q, weakness, relief = np.split(values, [bz.N_ACTIONS, bz.N_ACTIONS + 1], axis=1)
                weakness = weakness[:, 0]
                retreat = retreat_candidates(current, legal, weakness, relief, cfg)
                blend = retreat_weight(weakness, retreat)
                epsilon = epsilon_values(q, weakness, steps, cfg)
                chosen, explored, advised = behavior_actions(q, scores, legal, labels, retreat, blend,
                                                             epsilon, explore_rng, advice_rng, cfg)
                conflict = retreat.any(1) & labels.any(1) & ~(labels & retreat).any(1)
                actions = np.zeros(TEAM_SLOTS, dtype=np.int64)
                labels_by_slot = np.zeros((TEAM_SLOTS, bz.N_ACTIONS), dtype=bool)
                trust = np.zeros(TEAM_SLOTS, dtype=np.float32)
                actions[alive], labels_by_slot[alive], trust[alive] = chosen, labels, np.where(conflict, 1.0 - blend, 1.0)

                commands = dict(zip(red, chosen.tolist()))
                if blue:
                    blue_obs = np.stack([obs[n] for n in blue])
                    commands.update(zip(blue, map(int, opponent.act(blue_obs))))
                obs, rewards, terms, truncs, _ = env.step(commands)
                tick += 1
                live = set(env.agents)
                finished = not live.intersection(red_slots) or all(
                    terms.get(n, False) or truncs.get(n, False) for n in live
                )
                following, bootstrap, reward, personal_rewards = team_transition(
                    red_slots, live, obs, rewards, terms, truncs, finished
                )
                if finished:
                    next_state, ctx_next = zero_state, (0.0, 0.0)
                else:
                    next_state = env.state()
                    ctx_next = global_context(
                        tick,
                        sum(n.startswith("red_") for n in live),
                        sum(n.startswith("blue_") for n in live),
                    )
                replay.add(before, following, state, next_state, actions, alive, bootstrap,
                           labels_by_slot, trust, personal_rewards, reward, not finished, ctx_now, ctx_next)
                state = next_state

                steps += 1
                epsilon_sum += float(epsilon.sum())
                idx = np.arange(len(chosen))
                stats["live_decisions"] += len(chosen)
                stats["explored"] += int(explored.sum())
                stats["advised"] += int(advised.sum())
                stats["followed_h8"] += int((advised & labels[idx, chosen]).sum())
                stats["weak"] += int((weakness > 0).sum())
                stats["escape_available"] += int(retreat.any(1).sum())
                stats["escape_taken"] += int(retreat[idx, chosen].sum())
                opponent_steps[kind] = opponent_steps.get(kind, 0) + 1

                ready = replay.size >= max(cfg["warmup"], cfg["batch_size"])
                if ready and steps % cfg["train_every"] == 0 and time.monotonic() < deadline:
                    optimizer.zero_grad(set_to_none=True)
                    batch = replay.sample(cfg["batch_size"], replay_rng)
                    td, risk, imitation, individual, q_tot = team_losses(online, target, batch, cfg, DEVICE.type)
                    loss = (td + cfg["risk_loss_weight"] * risk + cfg["teacher_weight"] * imitation
                            + cfg["individual_td_weight"] * individual)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(online.parameters(), cfg["grad_clip"], foreach=True)
                    scaler.step(optimizer)
                    scaler.update()
                    updates += 1
                    latest = tuple(x.detach() for x in (td, risk, imitation, individual, loss, q_tot))
                    if updates % cfg["target_every"] == 0:
                        target.load_state_dict(online.state_dict())
                if finished:
                    episodes.append(dict(env.get_stats(), training_opponent=kind))
                if steps % cfg["log_every"] == 0:
                    log()
                if finished:
                    break
    finally:
        env.close()
    if not history or history[-1]["env_steps"] != steps:
        log()
    evidence = dict(version=ALG_NAME, mixer=MIXER_ARCHITECTURE, q_architecture=Q_ARCHITECTURE,
                    setting=setting, seed=seed, heuristic_sha256=HEURISTIC_SHA256,
                    heuristic_ratio=HEURISTIC_RATIO, training_opponent_mode=TRAIN_OPPONENT_MODE,
                    config=cfg, gpu=torch.cuda.get_device_name(DEVICE),
                    history=history, episode_opponents=[e["training_opponent"] for e in episodes])
    (Path(OUT_DIR) / f"{ALG_NAME}_{setting}_training.json").write_text(json.dumps(evidence), encoding="utf-8")
    return online.eval(), history, episodes
