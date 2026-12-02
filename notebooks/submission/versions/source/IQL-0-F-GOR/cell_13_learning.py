"""Uses §4's Kaggle-uploaded TorchScript H8 policy (lo2dcoder/heuristic/PyTorch/default/1)."""

class KaggleHeuristicBot:
    """Delegates H8 scoring and opponent actions to §4's Kaggle heuristic_policy."""

    def __init__(self, seed=0):
        if heuristic_policy is None:
            raise RuntimeError(
                "Attach Kaggle model lo2dcoder/heuristic/PyTorch/default/1 or set HEURISTIC_POLICY_PATH."
            )
        self.rng = np.random.default_rng(seed)

    def score_actions(self, obs):
        batch = np.asarray(obs, dtype=np.float32)
        if batch.size == 0:
            return np.empty((0, 21), dtype=np.float32), np.empty((0, 21), dtype=bool)
        with torch.inference_mode():
            scores, legal = heuristic_policy.m.score_actions(torch.from_numpy(batch))
        return scores.numpy(), legal.numpy()

    def act(self, obs):
        scores, legal = self.score_actions(obs)
        if scores.size == 0:
            return np.empty((0,), dtype=np.int64)
        tie_break = self.rng.uniform(0.0, 1e-5, size=scores.shape)
        return np.where(legal, scores + tie_break, -np.inf).argmax(axis=1).astype(np.int64)


def advised_probabilities(scores, candidates, weight, temperature):
    """Blend a soft tactical preference with uniform over all course actions."""
    uniform = 1.0 / scores.shape[1]
    recommended = candidates & np.isfinite(scores)
    peak = np.where(recommended, scores, -np.inf).max(axis=1, keepdims=True)
    low = np.where(recommended, scores, np.inf).min(axis=1, keepdims=True)
    count = recommended.sum(axis=1)


    informative = (count == 1) | ((count > 1) & ((peak - low).ravel() > 1e-8))
    best = recommended & (scores == peak)
    probabilities = np.full(scores.shape, uniform, dtype=np.float64)
    active = informative & (weight > 0)
    if active.any():
        centered = np.where(recommended[active], scores[active] - peak[active], -np.inf)
        preference = np.exp(centered.astype(np.float64) / temperature)
        preference /= preference.sum(axis=1, keepdims=True)
        probabilities[active] = (1 - weight) * uniform + weight * preference
    return probabilities, best, active


def guide_exploration(observations, actions, explore, adviser, rng, weight, temperature):
    """Replace only exploratory draws. Keep the sampled action for replay."""
    indices = np.flatnonzero(explore)
    if adviser is None or indices.size == 0:
        return 0, 0, 0
    scores, candidates = adviser.score_actions(observations[indices])
    probabilities, best, active = advised_probabilities(
        scores, candidates, weight, temperature,
    )
    chosen = indices[active]
    if chosen.size == 0:
        return 0, 0, 0
    cdf = probabilities[active].cumsum(axis=1)
    cdf[:, -1] = 1.0
    draw = (rng.random(chosen.size)[:, None] >= cdf).sum(axis=1)
    actions[chosen] = draw
    followed = int(best[active][np.arange(chosen.size), draw].sum())
    ties = int((best[active].sum(axis=1) > 1).sum())
    return chosen.size, followed, ties



IQL_CONFIG = dict(
    gamma=0.99, lr=2e-4, batch_size=128, capacity=32768, warmup=2048,
    train_every=4, target_tau=0.005, hard_sync_every=150, grad_clip=10.0,
    epsilon_end=0.08, epsilon_decay_steps=12000, log_every=1000,
    guidance_weight=0.5, guidance_temperature=0.35, guidance_decay_steps=25000,
    h8_max_probability=0.5, h8_start_steps=1000, h8_ramp_steps=24000,
    team_reward_mix=0.5, amp=True, require_cuda=True,
)


class DeviceReplay:
    def __init__(self, capacity, device):
        self.capacity = capacity
        self.device = device
        self.observations = torch.empty((capacity, 2, 13, 13, 7), dtype=torch.float16, device=device)

        self.metadata = torch.empty((capacity, 3), dtype=torch.float32, device=device)
        self.cursor = 0
        self.size = 0

    def add(self, obs, actions, rewards, next_obs, terminal):
        count = len(actions)
        observations = np.empty((count, 2, 13, 13, 7), dtype=np.float16)
        observations[:, 0] = obs
        observations[:, 1] = next_obs
        metadata = np.empty((count, 3), dtype=np.float32)
        metadata[:, 0], metadata[:, 1], metadata[:, 2] = actions, rewards, ~terminal
        packed = torch.from_numpy(observations).to(self.device)
        packed_meta = torch.from_numpy(metadata).to(self.device)
        end = min(self.capacity, self.cursor + count)
        first = end - self.cursor
        self.observations[self.cursor:end].copy_(packed[:first])
        self.metadata[self.cursor:end].copy_(packed_meta[:first])
        if first < count:
            self.observations[:count - first].copy_(packed[first:])
            self.metadata[:count - first].copy_(packed_meta[first:])
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def sample(self, count, rng):
        indices = torch.randint(self.size, (count,), device=self.device, generator=rng)
        observations = self.observations.index_select(0, indices)
        metadata = self.metadata.index_select(0, indices)
        return (observations[:, 0].float(), metadata[:, 0].long(), metadata[:, 1],
                observations[:, 1].float(), metadata[:, 2])


def exchange_reward(local_rewards, before, after, finished, mix):
    red_before, blue_before = before
    red_after, blue_after = after
    balance_before = red_before - blue_before
    balance_after = red_after - blue_after
    terminal_result = float(np.sign(balance_after)) if finished else 0.0
    team_signal = 0.5 * (balance_after - balance_before) + 2.0 * terminal_result
    return (1.0 - mix) * local_rewards + mix * team_signal


def opponent_probability(steps, cfg):
    progress = (steps - cfg["h8_start_steps"]) / cfg["h8_ramp_steps"]
    return cfg["h8_max_probability"] * min(1.0, max(0.0, progress))


def guidance_weight_at(steps, cfg):
    remaining = max(0.0, 1.0 - steps / cfg["guidance_decay_steps"])
    return cfg["guidance_weight"] * remaining


def h8_actions(adviser, observations, rng):
    scores, allowed = adviser.score_actions(observations)
    scores = scores + rng.uniform(0.0, 1e-5, size=scores.shape)
    return np.where(allowed, scores, -np.inf).argmax(axis=1)


def ddqn_return(next_online, next_target, rewards, bootstrap, gamma):
    best = next_online.argmax(dim=1, keepdim=True)
    future = next_target.gather(1, best).squeeze(1)
    return rewards + gamma * future.masked_fill(bootstrap == 0, 0.0)


@torch.no_grad()
def update_target(target, online, tau, updates, hard_every):
    if tau > 0:
        torch._foreach_lerp_(list(target.parameters()), list(online.parameters()), tau)
    elif updates % hard_every == 0:
        target.load_state_dict(online.state_dict())


def train_one_setting(setting, seed, budget_seconds, cfg=IQL_CONFIG):
    global TRAIN_OPPONENT_MODE
    if TRAIN_OPPONENT_MODE not in ("random", "heuristic_random_2_1", "random_h8_curriculum"):
        raise ValueError("Staff Base is for evaluation only. Start with TRAIN_OPPONENT_MODE = 'random'.")
    use_cuda = DEVICE.type == "cuda"
    if cfg["require_cuda"] and not use_cuda:
        raise RuntimeError("Enable a GPU accelerator on Kaggle before running this learner.")
    if not 0 <= cfg["guidance_weight"] < 1 or not np.isfinite(cfg["guidance_temperature"]) or cfg["guidance_temperature"] <= 0:
        raise ValueError("Guidance needs 0 <= weight < 1 and a finite positive temperature.")
    if not all(0 <= cfg[k] <= 1 for k in ("h8_max_probability", "team_reward_mix", "target_tau")):
        raise ValueError("H8 probability, team reward mix and target tau must be within [0, 1].")
    if cfg["capacity"] < max(81, cfg["warmup"], cfg["batch_size"]):
        raise ValueError("Replay capacity must fit 81 agents, warm-up, and batch size.")

    start = time.monotonic()
    deadline = start + max(0.0, budget_seconds - 1.5)
    TRAIN_OPPONENT_MODE = "random_h8_curriculum" if cfg["h8_max_probability"] > 0 else "random"
    seed_everything(seed)
    amp = use_cuda and cfg["amp"]
    online = AgentQ().to(device=DEVICE, memory_format=torch.channels_last)
    target = deepcopy(online).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg["lr"], fused=use_cuda)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=amp)
    replay = DeviceReplay(cfg["capacity"], DEVICE)
    sampler = torch.Generator(device=DEVICE).manual_seed(seed + 2)
    exploration = np.random.default_rng(seed + 1)
    opponent_rng = np.random.default_rng(seed + 3)
    guidance_rng = np.random.default_rng(seed + 4)
    curriculum_rng = np.random.default_rng(seed + 5)
    adviser = KaggleHeuristicBot() if cfg["guidance_weight"] or cfg["h8_max_probability"] else None

    env = bz.parallel_env(setting, max_cycles=500, seed=seed, step_reward=0.0,
                          dead_penalty=-1.0, attack_penalty=-0.02)
    steps = updates = transitions = 0
    explored = advised = followed = ties = 0
    history, episodes = [], []
    last_loss = None
    epsilon = 1.0
    h8_episode = False
    opponent_counts = {"random": 0, "h8": 0}
    print(f"[{ALG_NAME} {setting}] {DEVICE=} {amp=} replay={replay.device} "
          f"opponents={TRAIN_OPPONENT_MODE} config={cfg}")

    def log():
        recent = episodes[-10:]
        win = float(np.mean([e["winner"] == "red" for e in recent])) if recent else float("nan")
        death_pct = (float(np.mean([100 * e["red_deaths"] / e["n_red"] for e in recent]))
                     if recent else float("nan"))
        loss_value = float(last_loss) if last_loss is not None else float("nan")
        row = dict(env_steps=steps, updates=updates, transitions=transitions,
                   minutes=(time.monotonic() - start) / 60, epsilon=epsilon,
                   win=win, death_pct=death_pct, loss=loss_value,
                   explored=explored, advised=advised, followed=followed, ties=ties,
                   random_episodes=opponent_counts["random"], h8_episodes=opponent_counts["h8"])
        history.append(row)
        print(f"[{ALG_NAME} {setting}] {row}")

    try:
        obs, _ = env.reset(seed=seed)
        while time.monotonic() < deadline:
            red = [name for name in env.agents if name.startswith("red_")]
            blue = [name for name in env.agents if name.startswith("blue_")]
            current = np.stack([obs[name] for name in red])
            remaining = max(0.0, 1 - steps / cfg["epsilon_decay_steps"])
            epsilon = cfg["epsilon_end"] + (1 - cfg["epsilon_end"]) * remaining
            actions = exploration.integers(bz.N_ACTIONS, size=len(red))
            explore = exploration.random(len(red)) < epsilon
            explored += int(explore.sum())
            weight = guidance_weight_at(steps, cfg)
            if weight > 0 and explore.any():
                n, f, t = guide_exploration(current, actions, explore, adviser, guidance_rng,
                                              weight, cfg["guidance_temperature"])
                advised += n
                followed += f
                ties += t
            if (~explore).any():
                with torch.no_grad(), torch.autocast(DEVICE.type, dtype=torch.float16, enabled=amp):
                    greedy = online(torch.from_numpy(current[~explore]).to(DEVICE)).argmax(1)
                actions[~explore] = greedy.cpu().numpy()

            if h8_episode:
                blue_action = h8_actions(adviser, np.stack([obs[n] for n in blue]), opponent_rng)
            else:
                blue_action = opponent_rng.integers(bz.N_ACTIONS, size=len(blue))
            commands = {name: int(action) for name, action in zip(red, actions)}
            commands.update({name: int(action) for name, action in zip(blue, blue_action)})
            following, rewards, terms, truncs, _ = env.step(commands)
            next_live = set(env.agents)
            finished = not next_live
            stats = env.get_stats() if finished else None
            after = ((stats["red_alive"], stats["blue_alive"]) if finished else
                     (sum(n in next_live for n in red), sum(n in next_live for n in blue)))
            terminal = np.array([terms.get(n, False) or truncs.get(n, False)
                                 or n not in next_live or n not in following for n in red])
            next_obs = np.zeros_like(current)
            for index, name in enumerate(red):
                if not terminal[index]:
                    next_obs[index] = following[name]
            local_reward = np.array([rewards[n] for n in red], dtype=np.float32)
            reward = exchange_reward(local_reward, (len(red), len(blue)), after, finished,
                                     cfg["team_reward_mix"])
            replay.add(current, actions, reward, next_obs, terminal)
            steps += 1
            transitions += len(red)

            if (replay.size >= max(cfg["warmup"], cfg["batch_size"]) and
                    steps % cfg["train_every"] == 0 and time.monotonic() < deadline):
                states, action, reward, next_states, bootstrap = replay.sample(cfg["batch_size"], sampler)
                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=amp):
                    current_q = online(states)
                    with torch.no_grad():
                        online_next_q = online(next_states)
                        target_next_q = target(next_states)
                expected = ddqn_return(online_next_q.float(), target_next_q.float(), reward, bootstrap, cfg["gamma"])
                predicted = current_q.float().gather(1, action[:, None]).squeeze(1)
                loss = F.smooth_l1_loss(predicted, expected)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(online.parameters(), cfg["grad_clip"], foreach=use_cuda)
                scaler.step(optimizer)
                scaler.update()
                last_loss = loss.detach()
                updates += 1
                update_target(target, online, cfg["target_tau"], updates, cfg["hard_sync_every"])

            obs = following
            if finished:
                kind = "h8" if h8_episode else "random"
                opponent_counts[kind] += 1
                episodes.append(dict(stats, training_opponent=kind))
                if time.monotonic() < deadline:
                    h8_episode = curriculum_rng.random() < opponent_probability(steps, cfg)
                    obs, _ = env.reset(seed=seed + len(episodes))
            if steps % cfg["log_every"] == 0:
                log()
    finally:
        env.close()
    if not history or history[-1]["env_steps"] != steps:
        log()
    return online.eval(), history, episodes
