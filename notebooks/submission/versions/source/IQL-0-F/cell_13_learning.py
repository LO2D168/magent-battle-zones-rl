IQL_CONFIG = dict(
    gamma=0.99, lr=2e-4, batch_size=64, capacity=32768, warmup=2048,
    train_every=4, target_every=150, grad_clip=10.0,
    epsilon_end=0.08, epsilon_decay_steps=4500, log_every=500,
)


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
                   loss=last_loss, minutes=(time.monotonic() - start) / 60)
        history.append(row)
        print(f"[{ALG_NAME} {setting}] steps={steps} updates={updates} "
              f"eps={epsilon:.3f} win10={win:.2f} death10={death_pct:.1f}% loss={last_loss:.5f}")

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
