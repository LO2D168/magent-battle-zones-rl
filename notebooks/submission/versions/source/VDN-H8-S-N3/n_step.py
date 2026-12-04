from collections import deque
from typing import NamedTuple


class TeamTransition(NamedTuple):
    obs: np.ndarray
    following: np.ndarray
    state: np.ndarray
    next_state: np.ndarray
    actions: np.ndarray
    alive: np.ndarray
    bootstrap: np.ndarray
    labels: np.ndarray
    trust: np.ndarray
    reward: float
    team_bootstrap: bool
    ctx_now: tuple[float, float]
    ctx_next: tuple[float, float]


def n_step_records(pending, transition, horizon, gamma):
    pending.append(transition)
    while pending and (len(pending) == horizon or not transition.team_bootstrap):
        reward = sum(gamma ** offset * step.reward for offset, step in enumerate(pending))
        discount = gamma ** len(pending) if transition.team_bootstrap else 0.0
        yield pending.popleft(), transition, reward, discount


class JointStateReplay:
    def __init__(self, capacity, device):
        self.obs = torch.empty((capacity, 3, TEAM_SLOTS, 13, 13, 7), dtype=torch.float16, device=device)
        self.states = torch.empty((capacity, 2, *STATE_SHAPE), dtype=torch.float16, device=device)
        self.slots = torch.empty((capacity, TEAM_SLOTS, 5), dtype=torch.float32, device=device)
        self.labels = torch.empty((capacity, TEAM_SLOTS, bz.N_ACTIONS), dtype=torch.bool, device=device)
        self.team = torch.empty((capacity, 6), dtype=torch.float32, device=device)
        self.capacity, self.size, self.cursor = capacity, 0, 0

    def add(self, first, endpoint, reward, discount):
        slot_fields = np.column_stack((first.actions, first.alive, first.bootstrap,
                                       endpoint.bootstrap, first.trust)).astype(np.float32)
        team_fields = np.asarray((reward, discount, *first.ctx_now, *endpoint.ctx_next), dtype=np.float32)
        crops = np.stack((first.obs, first.following, endpoint.following)).astype(np.float16)
        states = np.stack((first.state, endpoint.next_state)).astype(np.float16)
        for dest, data in ((self.obs, crops), (self.states, states),
                           (self.slots, slot_fields), (self.labels, first.labels), (self.team, team_fields)):
            dest[self.cursor].copy_(torch.from_numpy(data))
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, size, rng):
        rows = torch.randint(self.size, (size,), device=self.obs.device, generator=rng)
        return (self.obs[rows].float(), self.states[rows].float(),
                self.slots[rows], self.labels[rows], self.team[rows])
