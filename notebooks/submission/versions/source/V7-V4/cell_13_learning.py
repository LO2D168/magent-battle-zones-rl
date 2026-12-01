VDN_CFG = dict(
    max_cycles=500, gamma=0.99, lr=2e-4,
    batch_size=8, replay_size=512, warmup=64,
    train_every=4, target_every=150,
    epsilon_start=1.0, epsilon_end=0.05, epsilon_decay_steps=50000,
    max_grad_norm=10.0, log_every=1000, grad_every=1000,
    reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
    approach_coef=0.05, amp=True, require_cuda=True,
)


class JointReplay:
    def __init__(self, capacity, device, use_state):
        self.device = device
        self.capacity = capacity
        self.size = self.cursor = 0
        self.obs = torch.empty((capacity, 2, TEAM_SLOTS, 13, 13, 7), dtype=torch.float16, device=device)

        self.slots = torch.empty((capacity, TEAM_SLOTS, 5), dtype=torch.float32, device=device)

        self.team = torch.empty((capacity, 6), dtype=torch.float32, device=device)
        self.state = (torch.empty((capacity, 2, 45, 45, 7), dtype=torch.float16, device=device)
                      if use_state else None)

    def add(self, obs, next_obs, slot_fields, team_fields, state, next_state):
        row = self.cursor
        self.obs[row].copy_(torch.from_numpy(np.stack((obs, next_obs))))
        self.slots[row].copy_(torch.from_numpy(slot_fields))
        self.team[row].copy_(torch.from_numpy(team_fields))
        if self.state is not None:
            self.state[row].copy_(torch.from_numpy(np.stack((state, next_state))))
        self.cursor = (row + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, count, rng):
        rows = torch.randint(self.size, (count,), device=self.device, generator=rng)
        states = self.state.index_select(0, rows).float() if self.state is not None else None
        return (self.obs.index_select(0, rows).float(), self.slots.index_select(0, rows),
                self.team.index_select(0, rows), states)


def masks_for_step(names, next_obs, live, terms, truncs, finished):
    next_alive = np.asarray([n in live and n in next_obs for n in names], dtype=np.bool_)
    slot_done = np.asarray([terms.get(n, False) or truncs.get(n, False) for n in names], dtype=np.bool_)
    return next_alive, next_alive & ~slot_done & (not finished)


def training_rewards(names, obs, next_obs, rewards, alive, terms, cfg):
    personal = np.asarray([rewards.get(n, 0.0) for n in names], dtype=np.float32)

    phi_before = obs[..., 3].sum((1, 2))
    phi_after = np.asarray([next_obs[n][..., 3].sum() if n in next_obs and not terms.get(n, False)
                            else 0.0 for n in names], dtype=np.float32)
    shaped = personal + cfg["approach_coef"] * (cfg["gamma"] * phi_after - phi_before)
    return personal, float((shaped * alive).sum() / TEAM_SLOTS)


def gather_q(q, action):
    return q.float().gather(-1, action.unsqueeze(-1)).squeeze(-1)


def double_next(online, target):
    return gather_q(target, online.float().argmax(-1))


def vdn_losses(online, target, batch, gamma, device_type, amp):
    pair, slots, team, states = batch
    count = pair.shape[0]
    current = pair[:, 0].reshape(-1, 13, 13, 7)
    following = pair[:, 1].reshape(-1, 13, 13, 7)
    action = slots[..., 0].long()
    alive = slots[..., 1].bool()
    next_alive = slots[..., 2].bool()
    state = states[:, 0] if states is not None else None
    next_state = states[:, 1] if states is not None else None
    with torch.autocast(device_type, dtype=torch.float16, enabled=amp):
        team_now, individual_now = online.both_heads(current)
        value = online.mix(gather_q(team_now.reshape(count, TEAM_SLOTS, 21), action),
                           alive, state, team[:, 2:4])
        with torch.no_grad():
            team_online, individual_online = online.both_heads(following)
            team_target, individual_target = target.both_heads(following)
            utility = double_next(team_online, team_target).reshape(count, TEAM_SLOTS)
            next_value = target.mix(utility, next_alive, next_state, team[:, 4:6])
            expected_team = team[:, 0] + gamma * next_value.masked_fill(team[:, 1] == 0, 0.0)
            if individual_now is not None:
                personal_next = double_next(individual_online, individual_target).reshape(count, TEAM_SLOTS)
                expected_personal = slots[..., 3] + gamma * personal_next.masked_fill(slots[..., 4] == 0, 0.0)
    team_loss = F.smooth_l1_loss(value, expected_team)
    if individual_now is None:
        return team_loss, None
    personal_value = gather_q(individual_now.reshape(count, TEAM_SLOTS, 21), action)
    errors = F.smooth_l1_loss(personal_value, expected_personal, reduction="none")
    individual_loss = errors.masked_fill(~alive, 0.0).sum() / alive.sum().clamp_min(1)
    return team_loss, individual_loss


def auxiliary_weight(progress):
    progress = min(1.0, max(0.0, progress))
    return MU_START + (MU_END - MU_START) * progress


def gradient_stats(encoder, team_loss, individual_loss):
    params = tuple(encoder.parameters())
    a = torch.autograd.grad(team_loss, params, retain_graph=True)
    b = torch.autograd.grad(individual_loss, params, retain_graph=True)
    a = torch.cat([g.flatten() for g in a])
    b = torch.cat([g.flatten() for g in b])
    a_norm, b_norm = a.norm(), b.norm()
    cosine = torch.dot(a, b) / (a_norm * b_norm).clamp_min(1e-12)
    return torch.stack((a_norm, b_norm, cosine)).detach().cpu().tolist()


def train_one_setting(setting, seed, budget_seconds, cfg=VDN_CFG):
    if TRAIN_OPPONENT_MODE != "random":
        raise ValueError("Staff Base is for evaluation only. Set TRAIN_OPPONENT_MODE to random.")
    cuda = DEVICE.type == "cuda"
    if cfg["require_cuda"] and not cuda:
        raise RuntimeError("Enable a GPU accelerator on Kaggle.")
    start = time.monotonic()
    duration = max(0.0, budget_seconds - 1.5)
    deadline = start + duration
    seed_everything(seed)
    online = AgentQ().to(device=DEVICE, memory_format=torch.channels_last)
    target = deepcopy(online).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg["lr"], fused=cuda)
    amp = cuda and cfg["amp"]
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=amp)
    replay = JointReplay(cfg["replay_size"], DEVICE, USE_STATE_BIAS)
    sampling = torch.Generator(device=DEVICE).manual_seed(seed + 2)
    env = bz.parallel_env(setting, max_cycles=cfg["max_cycles"], seed=seed, **cfg["reward_args"])
    red = team_names(env, "red")
    blue = team_names(env, "blue")
    assert len(red) == TEAM_SLOTS == len(blue)
    opponent = RandomPolicy(seed=seed + 901)
    steps = updates = 0
    history, episodes = [], []
    last_loss = last_team = last_individual = None
    last_grad = None
    epsilon = cfg["epsilon_start"]
    mu = auxiliary_weight(0.0)
    zeros = np.zeros((45, 45, 7), dtype=np.float32) if USE_STATE_BIAS else None
    print(f"[{ALG_NAME} {setting}] CUDA={cuda}, AMP={amp}, state={USE_STATE_BIAS}, "
          f"individual={USE_INDIVIDUAL}, mu={MU_START}->{MU_END}")

    def log():
        recent = episodes[-10:]
        win = float(np.mean([e["winner"] == "red" for e in recent])) if recent else float("nan")
        death = (float(np.mean([100 * e["red_deaths"] / e["n_red"] for e in recent]))
                 if recent else float("nan"))
        row = dict(env_steps=steps, updates=updates, minutes=(time.monotonic()-start)/60,
                   episodes=len(episodes), epsilon=epsilon, mu=mu, win=win, death_pct=death,
                   loss=float(last_loss) if last_loss is not None else float("nan"),
                   team_loss=float(last_team) if last_team is not None else float("nan"),
                   individual_loss=float(last_individual) if last_individual is not None else None,
                   encoder_grad=last_grad)
        history.append(row)
        print(f"[{ALG_NAME} {setting}] {row}")

    def context(step, alive, live):
        return ((cfg["max_cycles"] - step) / cfg["max_cycles"],
                (int(alive.sum()) - sum(n in live for n in blue)) / TEAM_SLOTS)

    try:
        obs, _ = env.reset(seed=seed)
        live = set(env.agents)
        current, alive = stack_obs(obs, red, live)
        state = env.state() if USE_STATE_BIAS else None
        tick = 0
        while time.monotonic() < deadline:
            remaining = max(0.0, 1.0 - steps / cfg["epsilon_decay_steps"])
            epsilon = cfg["epsilon_end"] + (cfg["epsilon_start"] - cfg["epsilon_end"]) * remaining
            with torch.no_grad(), torch.autocast(DEVICE.type, dtype=torch.float16, enabled=amp):
                greedy = online(torch.as_tensor(current, device=DEVICE)).argmax(-1).cpu().numpy()
            random_actions = np.random.randint(21, size=TEAM_SLOTS)
            actions = np.where(np.random.random(TEAM_SLOTS) < epsilon, random_actions, greedy)
            xb, mb = stack_obs(obs, blue, live)
            commands = {n: int(a) for n, a, keep in zip(red, actions, alive) if keep}
            commands.update({n: int(a) for n, a, keep in zip(blue, opponent.act(xb), mb) if keep})

            next_obs, rewards, terms, truncs, _ = env.step(commands)
            next_live = set(env.agents)
            finished = not next_live
            following, _ = stack_obs(next_obs, red, next_live.intersection(next_obs))
            next_alive, personal_bootstrap = masks_for_step(red, next_obs, next_live,
                                                             terms, truncs, finished)
            personal, team_reward = training_rewards(red, current, next_obs, rewards, alive, terms, cfg)
            slots = np.column_stack((actions, alive, next_alive, personal, personal_bootstrap)).astype(np.float32)
            next_state = (zeros if finished else env.state()) if USE_STATE_BIAS else None
            if USE_STATE_BIAS:
                before = context(tick, alive, live)
                after = (0.0, 0.0) if finished else context(tick+1, next_alive, next_live)
            else:
                before = after = (0.0, 0.0)
            team = np.asarray((team_reward, not finished, *before, *after), dtype=np.float32)
            replay.add(current, following, slots, team, state, next_state)
            steps += 1
            tick += 1

            ready = replay.size >= max(cfg["warmup"], cfg["batch_size"])
            if ready and steps % cfg["train_every"] == 0 and time.monotonic() < deadline:
                optimizer.zero_grad(set_to_none=True)
                diagnostic = USE_INDIVIDUAL and (updates+1) % cfg["grad_every"] == 0
                team_loss, individual_loss = vdn_losses(
                    online, target, replay.sample(cfg["batch_size"], sampling), cfg["gamma"],
                    DEVICE.type, amp and not diagnostic,
                )
                mu = auxiliary_weight((time.monotonic()-start) / max(duration, 1e-6))
                loss = team_loss
                if individual_loss is not None:
                    loss = loss + mu * individual_loss
                    if diagnostic:
                        g_team, g_individual, cosine = gradient_stats(online.encoder, team_loss, individual_loss)
                        last_grad = dict(update=updates+1, team_norm=g_team, individual_norm=g_individual,
                                         cosine=cosine, mu=mu)
                        print(f"[{ALG_NAME} {setting} gradients] {last_grad}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(online.parameters(), cfg["max_grad_norm"], foreach=cuda)
                scaler.step(optimizer)
                scaler.update()
                updates += 1
                last_loss, last_team = loss.detach(), team_loss.detach()
                last_individual = individual_loss.detach() if individual_loss is not None else None
                if updates % cfg["target_every"] == 0:
                    target.load_state_dict(online.state_dict())

            obs, live, current, alive, state = next_obs, next_live, following, next_alive, next_state
            if finished:
                episodes.append(env.get_stats())
                if time.monotonic() < deadline:
                    obs, _ = env.reset()
                    live = set(env.agents)
                    current, alive = stack_obs(obs, red, live)
                    state = env.state() if USE_STATE_BIAS else None
                    tick = 0
            if steps % cfg["log_every"] == 0:
                log()
    finally:
        env.close()
    if not history or history[-1]["env_steps"] != steps:
        log()
    return online.eval(), history, episodes
