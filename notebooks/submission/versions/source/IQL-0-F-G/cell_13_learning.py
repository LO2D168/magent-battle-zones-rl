"""Uses §4's Kaggle-uploaded TorchScript H8 policy (lo2dcoder/heuristic/PyTorch/default/1)."""

IQL_CONFIG = dict(
    gamma=0.99, lr=2e-4, batch_size=64, capacity=32768, warmup=2048,
    train_every=4, target_every=150, grad_clip=10.0,
    epsilon_end=0.08, epsilon_decay_steps=4500, log_every=500,
)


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


GUIDANCE_WEIGHT = 0.50
GUIDANCE_TEMPERATURE = 1.0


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


def guide_exploration(observations, actions, explore, adviser, rng):
    """Replace only exploratory draws. Keep the sampled action for replay."""
    indices = np.flatnonzero(explore)
    if adviser is None or indices.size == 0:
        return 0, 0, 0
    scores, candidates = adviser.score_actions(observations[indices])
    probabilities, best, active = advised_probabilities(
        scores, candidates, GUIDANCE_WEIGHT, GUIDANCE_TEMPERATURE,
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


class LocalReplay:
    def __init__(self, capacity):
        self.obs = np.empty((capacity, 13, 13, 7), dtype=np.float16)
        self.next_obs = np.empty_like(self.obs)
        self.action = np.empty(capacity, dtype=np.uint8)
        self.reward = np.empty(capacity, dtype=np.float32)
        self.done = np.empty(capacity, dtype=np.bool_)
        self.cursor = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, done):
        indices = (self.cursor + np.arange(len(obs))) % len(self.action)
        self.obs[indices] = obs
        self.action[indices] = action
        self.reward[indices] = reward
        self.next_obs[indices] = next_obs
        self.done[indices] = done
        self.cursor = (self.cursor + len(obs)) % len(self.action)
        self.size = min(self.size + len(obs), len(self.action))

    def sample(self, size, rng, device):
        indices = rng.choice(self.size, size=size, replace=False)
        return (torch.as_tensor(self.obs[indices], dtype=torch.float32, device=device),
                torch.as_tensor(self.action[indices], dtype=torch.long, device=device),
                torch.as_tensor(self.reward[indices], device=device),
                torch.as_tensor(self.next_obs[indices], dtype=torch.float32, device=device),
                torch.as_tensor(self.done[indices], device=device))


def gather(q, action):
    return q.gather(1, action[:, None]).squeeze(1)

@torch.no_grad()
def double_dqn_target(online, target, next_obs, rewards, ends, gamma):
    next_action = online(next_obs).argmax(dim=1)
    continuation = gather(target(next_obs), next_action)
    return rewards + gamma * continuation.masked_fill(ends, 0.0)


def train_one_setting(setting, seed, budget_seconds, cfg=IQL_CONFIG):
    if TRAIN_OPPONENT_MODE != "random":
        raise ValueError("Staff Base is for evaluation only. Set TRAIN_OPPONENT_MODE to random.")
    if not 0 <= GUIDANCE_WEIGHT < 1 or not np.isfinite(GUIDANCE_TEMPERATURE) or GUIDANCE_TEMPERATURE <= 0:
        raise ValueError("Use 0 <= GUIDANCE_WEIGHT < 1 and a positive finite temperature.")
    start = time.monotonic()

    deadline = start + max(0.0, budget_seconds - 1.5)
    seed_everything(seed)
    online = AgentQ().to(DEVICE)
    target = deepcopy(online).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg["lr"])
    replay = LocalReplay(cfg["capacity"])
    exploration = np.random.default_rng(seed + 1)
    sampling = np.random.default_rng(seed + 2)
    opponent = np.random.default_rng(seed + 3)
    advice_rng = np.random.default_rng(seed + 4)
    adviser = KaggleHeuristicBot() if GUIDANCE_WEIGHT > 0 else None
    explored = advised = followed = tied = 0
    print(f"[{ALG_NAME} {setting}] G weight={GUIDANCE_WEIGHT} T={GUIDANCE_TEMPERATURE}")

    env = bz.parallel_env(setting, max_cycles=500, seed=seed, step_reward=0.0,
                          dead_penalty=-1.0, attack_penalty=-0.02)
    steps = updates = transitions = 0
    history, episodes = [], []
    last_loss = float("nan")
    epsilon = 1.0

    def log():
        recent = episodes[-10:]
        win = float(np.mean([e["winner"] == "red" for e in recent])) if recent else float("nan")
        death_pct = (float(np.mean([100 * e["red_deaths"] / e["n_red"] for e in recent]))
                     if recent else float("nan"))
        row = dict(env_steps=steps, updates=updates, transitions=transitions,
                   episodes=len(episodes), epsilon=epsilon, win=win, death_pct=death_pct,
                   loss=last_loss, minutes=(time.monotonic() - start) / 60,
                   exploratory_actions=explored, advised_actions=advised,
                   followed_advice=followed, declined_advice=advised - followed,
                   tied_advice=tied)
        history.append(row)
        print(f"[{ALG_NAME} {setting}] steps={steps} updates={updates} "
              f"eps={epsilon:.3f} win10={win:.2f} death10={death_pct:.1f}% loss={last_loss:.5f} "
              f"advised={advised}/{explored} followed={followed} declined={advised - followed} ties={tied}")

    try:
        obs, _ = env.reset(seed=seed)
        while time.monotonic() < deadline:
            red = [name for name in env.agents if name.startswith("red_")]
            blue = [name for name in env.agents if name.startswith("blue_")]
            if not red:
                raise RuntimeError("Simulator kept a game active with no red agents")
            current = np.stack([obs[name] for name in red])
            remaining = max(0.0, 1 - steps / cfg["epsilon_decay_steps"])
            epsilon = cfg["epsilon_end"] + (1 - cfg["epsilon_end"]) * remaining
            actions = exploration.integers(bz.N_ACTIONS, size=len(red))
            exploit = exploration.random(len(red)) >= epsilon
            explore = ~exploit
            explored += int(explore.sum())
            n_advised, n_followed, n_tied = guide_exploration(current, actions, explore, adviser, advice_rng)
            advised += n_advised
            followed += n_followed
            tied += n_tied
            if exploit.any():
                with torch.no_grad():
                    chosen = online(torch.from_numpy(current[exploit]).to(DEVICE)).argmax(-1)
                    actions[exploit] = chosen.cpu().numpy()
            commands = {name: int(action) for name, action in zip(red, actions)}
            commands.update({name: int(action) for name, action in
                             zip(blue, opponent.integers(bz.N_ACTIONS, size=len(blue)))})
            following, rewards, terms, truncs, _ = env.step(commands)
            next_live = set(env.agents)
            ends = np.array([terms.get(name, False) or truncs.get(name, False)
                             or name not in next_live or name not in following for name in red])
            next_obs = np.zeros_like(current)
            for index, name in enumerate(red):
                if not ends[index]:
                    next_obs[index] = following[name]
            reward = np.array([rewards[name] for name in red], dtype=np.float32)
            replay.add(current, actions, reward, next_obs, ends)
            steps += 1
            transitions += len(red)

            if (replay.size >= max(cfg["warmup"], cfg["batch_size"])
                    and steps % cfg["train_every"] == 0 and time.monotonic() < deadline):
                states, action, reward, next_states, done = replay.sample(cfg["batch_size"], sampling, DEVICE)
                expected = double_dqn_target(online, target, next_states, reward, done, cfg["gamma"])
                loss = F.smooth_l1_loss(gather(online(states), action), expected)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(online.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
                updates += 1
                last_loss = float(loss.detach())
                if updates % cfg["target_every"] == 0:
                    target.load_state_dict(online.state_dict())

            obs = following
            if not next_live:
                episodes.append(env.get_stats())
                if time.monotonic() < deadline:
                    obs, _ = env.reset(seed=seed + len(episodes))
            if steps % cfg["log_every"] == 0:
                log()
    finally:
        env.close()
    if not history or history[-1]["env_steps"] != steps:
        log()
    print(f"[{ALG_NAME} {setting}] finished in {time.monotonic() - start:.1f}s")
    return online.eval(), history, episodes
