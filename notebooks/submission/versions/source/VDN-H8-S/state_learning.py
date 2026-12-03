STATE_SHAPE = (45, 45, 7)
MAX_CYCLES = 500


def choose_training_opponent(seed, episode):
    draw = np.random.default_rng([seed, episode, 519]).integers(2)
    return ("random", "h8")[draw]


def state_sample(env, live, tick, finished):
    if finished:
        return np.zeros(STATE_SHAPE, np.float16), np.zeros(2, np.float32)
    image = np.array(env.state(), dtype=np.float16, copy=True)
    if image.shape != STATE_SHAPE:
        raise ValueError(f"Expected global state {STATE_SHAPE}, got {image.shape}.")
    red = sum(name.startswith("red_") for name in live)
    blue = sum(name.startswith("blue_") for name in live)
    context = np.asarray((max(0, MAX_CYCLES - tick) / MAX_CYCLES,
                          (red - blue) / TEAM_SLOTS), dtype=np.float32)
    return image, context


class StateJointReplay(JointReplay):
    def __init__(self, capacity, device):
        super().__init__(capacity, device)
        self.global_states = torch.empty((capacity, 2, *STATE_SHAPE), dtype=torch.float16, device=device)
        self.context = torch.empty((capacity, 2, 2), dtype=torch.float32, device=device)

    def add(self, obs, following, actions, alive, bootstrap, labels, trust, reward, team_bootstrap,
            state_before, state_after):
        row = self.cursor
        self.global_states[row].copy_(torch.from_numpy(np.stack((state_before[0], state_after[0]))))
        self.context[row].copy_(torch.from_numpy(np.stack((state_before[1], state_after[1]))))
        super().add(obs, following, actions, alive, bootstrap, labels, trust, reward, team_bootstrap)

    def sample(self, size, rng):
        rows = torch.randint(self.size, (size,), device=self.obs.device, generator=rng)
        return (*self.batch_at(rows), self.global_states[rows].float(), self.context[rows])
