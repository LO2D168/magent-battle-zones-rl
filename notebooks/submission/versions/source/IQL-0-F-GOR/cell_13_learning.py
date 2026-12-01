from dataclasses import dataclass
from math import comb

import numpy as np



_MOVES = np.array([
    (0, -2), (-1, -1), (0, -1), (1, -1), (-2, 0), (-1, 0), (0, 0),
    (1, 0), (2, 0), (-1, 1), (0, 1), (1, 1), (0, 2),
])
_ATTACKS = np.array([
    (-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1),
])
_CENTER = 6
_STAY = 6
_VIEW_Y, _VIEW_X = np.nonzero(
    (np.arange(13)[:, None] - _CENTER) ** 2
    + (np.arange(13)[None, :] - _CENTER) ** 2 <= 36
)
_VIEW = np.column_stack((_VIEW_X - _CENTER, _VIEW_Y - _CENTER))
_DISTANCE_XY = np.abs(_MOVES[:, None, :] - _VIEW[None, :, :])
_STEP_DISTANCE = (_DISTANCE_XY.sum(axis=-1) * 0.5).astype(np.float32)
_CHEBYSHEV = np.ascontiguousarray((_DISTANCE_XY.max(axis=-1) * 0.5).T, dtype=np.float32)
_SUPPORT = np.maximum(0.0, 1.0 - _STEP_DISTANCE * 0.5).astype(np.float32)
_RING = np.nonzero(
    (np.maximum(0, np.abs(_VIEW) - 1).sum(axis=-1) <= 2)
    & (np.max(np.abs(_VIEW), axis=-1) > 1)
)[0]
_MOVE_X, _MOVE_Y = _MOVES.T + _CENTER
_ATTACK_X, _ATTACK_Y = _ATTACKS.T + _CENTER
_CENTER_CELL = (_VIEW_X == _CENTER) & (_VIEW_Y == _CENTER)
_MOVING = (_MOVES != 0).any(axis=1)
_SEARCH = (0.44 * _MOVES[:, 0] + 0.13 * np.abs(_MOVES[:, 1])).astype(np.float32)
_ADJACENT = (_DISTANCE_XY.max(axis=-1) == 1).T
_APPROACH_RING = ((_DISTANCE_XY.max(axis=-1) > 1)
                  & (np.maximum(_DISTANCE_XY - 1, 0).sum(axis=-1) <= 2)).T
_ENEMY_KERNEL = np.ascontiguousarray(np.column_stack((_ADJACENT, _APPROACH_RING)), dtype=np.float32)
_ALLY_KERNEL = np.ascontiguousarray(np.column_stack((_ADJACENT, _SUPPORT.T)), dtype=np.float32)


def _playable(local):


    wall = local[..., 0] > 0
    vertical = wall[:, 6, :] & (wall[:, 3:6, :].all(axis=1) | wall[:, 7:10, :].all(axis=1))
    horizontal = wall[:, :, 6] & (wall[:, :, 3:6].all(axis=2) | wall[:, :, 7:10].all(axis=2))
    inside = np.ones((len(local), len(_VIEW)), dtype=bool)
    for lines, coords in ((vertical, _VIEW_X), (horizontal, _VIEW_Y)):
        low = np.where(lines[:, :6], np.arange(6), -1).max(axis=1)
        high = np.where(lines[:, 7:], np.arange(7, 13), 13).min(axis=1)
        inside &= (coords > low[:, None]) & (coords < high[:, None])
    return inside


_MOVE_CELLS = np.array([np.flatnonzero((_VIEW == offset).all(axis=1))[0] for offset in _MOVES])
_PATCH_Y, _PATCH_X = np.mgrid[1:6, 1:6].reshape(2, 25)
_NEIGHBOR_IDS = 7 * (_PATCH_Y[:, None] + _ATTACKS[:, 1]) + _PATCH_X[:, None] + _ATTACKS[:, 0]
_TARGET_COUNT = np.eye(49, dtype=np.float32)[_NEIGHBOR_IDS].sum(axis=1)
_EGO_TARGETS = _NEIGHBOR_IDS[12]
_SHARED_TARGET = np.ascontiguousarray(_TARGET_COUNT[:, _EGO_TARGETS].T)
_ALLY_Y = _ATTACK_Y[:, None] + _ATTACKS[:, 1]
_ALLY_X = _ATTACK_X[:, None] + _ATTACKS[:, 0]


def _binomial_pmf(count, probability):
    return np.array([
        comb(count, k) * probability**k * (1.0 - probability)**(count - k)
        for k in range(count + 1)
    ])


def _probability_tables():

    finish = np.zeros((8, 6), dtype=np.float32)
    marginal = np.zeros_like(finish)
    for support in range(8):
        pmf = _binomial_pmf(support, 0.5)
        finish[support, : min(len(pmf), 6)] = np.cumsum(pmf[::-1])[::-1][:6]
        marginal[support, : min(len(pmf), 6)] = pmf[:6]


    risk = np.zeros((17, len(_RING) + 1, 6), dtype=np.float32)
    near_pmfs = [_binomial_pmf(count, 0.5) for count in range(17)]
    ring_pmfs = [_binomial_pmf(count, 0.25) for count in range(len(_RING) + 1)]
    for near, near_pmf in enumerate(near_pmfs):
        for ring, ring_pmf in enumerate(ring_pmfs):
            tail = np.cumsum(np.convolve(near_pmf, ring_pmf)[::-1])[::-1][1:7]
            risk[near, ring, :len(tail)] = tail
    return finish, marginal, risk


_FINISH, _MARGINAL, _RISK = _probability_tables()


@dataclass(frozen=True)
class HeuristicWeights:
    hit: float = 1.34
    finish: float = 1.30
    risk: float = 0.45
    approach: float = 0.64
    support: float = 0.10
    crowd: float = 0.64
    recovery: float = 0.48
    marginal_mix: float = 0.20
    allocation: float = 3.4
    coverage: float = 0.45
    reserve_hits: float = 0.16



class HeuristicBot:
    """Score tactical options for each (13, 13, 7) local observation."""

    def __init__(self, weights=HeuristicWeights()):
        self.weights = weights

    def _attack_scores(self, local):
        """Rank adjacent enemies for agents with at least two targets."""
        hp = np.clip(local[:, _ATTACK_Y, _ATTACK_X, 4], 0.0, 1.0)

        support = (local[:, _ALLY_Y, _ALLY_X, 1] > 0).sum(axis=-1) - (local[:, 6, 6, 1] > 0)[:, None]
        extra_hits = np.floor(np.round(hp * 5.0, 6)).astype(np.intp)
        finish = _FINISH[support, extra_hits]
        marginal = _MARGINAL[support, extra_hits]
        weights = self.weights
        score = (weights.hit + weights.finish * (finish + weights.marginal_mix * (marginal - finish))
                 + .18 * (1.0 - hp) + .045 * support + .006 * _ATTACK_Y + .003 * _ATTACK_X)
        if weights.allocation:
            self._allocate_hits(local, score)
        return score

    def _allocate_hits(self, local, score):
        """Reserve hits using only the visible 7x7 patch around each acting unit."""
        patch = local[:, 3:10, 3:10]
        enemies = patch[..., 3].reshape(-1, 49) > 0
        hp = patch[..., 4].reshape(-1, 49)
        remaining = np.floor(np.round(hp * 5.0, 6)) + 1
        allies = patch[:, 1:6, 1:6, 1].reshape(-1, 25) > 0
        options = enemies[:, _NEIGHBOR_IDS].sum(axis=2)


        shared = (enemies[:, _EGO_TARGETS].astype(np.float32) @ _SHARED_TARGET) > 0
        ego_options = options[:, 12, None]
        earlier = (options < ego_options) | ((options == ego_options) & (np.arange(25) < 12))
        competing = allies & shared & earlier
        order = np.argsort(np.where(competing, options, 10), axis=1, kind='stable')
        count = allies.astype(np.float32) @ _TARGET_COUNT
        priority = self.weights.coverage * count - .25 * hp - .002 * np.arange(49)
        rank = np.where(enemies, priority - remaining, -100.)
        ally_hp = patch[:, 1:6, 1:6, 2].reshape(-1, 25)
        damage = 1.0 - self.weights.reserve_hits * (ally_hp < .36)
        batch = np.arange(len(local))
        prior_count = competing.sum(axis=1)
        for step, slot in enumerate(order[:, :prior_count.max()].T):
            target_ids = _NEIGHBOR_IDS[slot]
            candidates = rank[batch[:, None], target_ids]
            choice = candidates.argmax(axis=1)
            chosen = target_ids[batch, choice]
            useful = rank[batch, chosen] > -99.
            remaining[batch, chosen] -= damage[batch, slot] * (step < prior_count)
            rank[batch, chosen] = np.where(useful & (remaining[batch, chosen] > 0),
                                           priority[batch, chosen] - remaining[batch, chosen], -100.)
        final_rank = rank[:, _EGO_TARGETS]
        choice = final_rank.argmax(axis=1)
        useful = final_rank[batch, choice] > -99.
        score[batch[useful], choice[useful]] += self.weights.allocation

    def _recovery(self, view, hp, danger, enemy_visible, observations):
        """Score safe recovery progress and allow injured agents to rejoin."""
        result = np.zeros((len(view), len(_MOVES)), dtype=np.float32)
        needs_help = (hp < 0.8) & (danger[:, _STAY] < 0.45)
        if not needs_help.any():
            return result

        local = view[needs_help]
        hp = hp[needs_help]
        damage = 0.8 - hp
        open_cell = local[..., 0] <= 0

        recoverable = open_cell & (local[..., 5] <= 0)

        boundary = (local[..., 0] > 0).any(axis=1)
        if boundary.any():
            recoverable[boundary] &= _playable(observations[np.flatnonzero(needs_help)[boundary]])
        green = local[..., 6] > 0
        heal_time = damage[:, None] * np.where(green, 50.0, 100.0)

        return_time = _STEP_DISTANCE[_STAY][None, :] * np.where(
            enemy_visible[needs_help, None], 1.0, 0.5
        )
        cost = np.where(recoverable, heal_time + return_time, 1e4)
        best = (cost[:, None, :] + _STEP_DISTANCE[None, :, :]).min(axis=-1)
        progress = (best[:, _STAY, None] - best) * 0.65
        progress[~recoverable.any(axis=1)] = 0.0

        safe_hold = danger[needs_help, _STAY] < 0.08
        worthwhile_hold = recoverable[:, _CENTER_CELL].ravel() & safe_hold & (
            green[:, _CENTER_CELL].ravel() | (hp < 0.38)
        )
        progress[:, _STAY] += worthwhile_hold * (0.28 + 0.75 * damage)
        result[needs_help] = np.clip(progress, -1.0, 1.0) * (1.0 - hp[:, None]) ** 2
        return result

    def score_actions(self, obs):
        """Return finite float32 scores and a bool mask, both shaped (N, 21)."""
        obs = np.asarray(obs, dtype=np.float32)
        if obs.ndim != 4 or obs.shape[1:] != (13, 13, 7):
            raise ValueError("Expected observations with shape (N, 13, 13, 7)")
        hp = np.clip(obs[:, _CENTER, _CENTER, 2], 0.0, 1.0)
        live = (hp > 0.0) | (obs[:, _CENTER, _CENTER, 1] > 0.0)
        scores = np.zeros((len(obs), 21), dtype=np.float32)
        legal = np.zeros(scores.shape, dtype=bool)
        legal[:, _STAY] = True
        if not live.any():
            return scores, legal

        targets = (obs[:, _ATTACK_Y, _ATTACK_X, 3] > 0) & live[:, None]
        target_count = targets.sum(axis=1)
        move_cells = obs[:, _MOVE_Y, _MOVE_X]
        legal[:, :13] = live[:, None] & (move_cells[..., 0] <= 0) & (move_cells[..., 3] <= 0)


        walls = obs[..., 0]
        for action, (dx, dy) in zip((0, 4, 8, 12), ((0, -1), (-1, 0), (1, 0), (0, 1))):
            y, x = 6 + dy, 6 + dx
            boundary = ((walls[:, y, x] > 0)
                        & ((walls[:, y + 3 * dx, x + 3 * dy] > 0)
                           | (walls[:, y - 3 * dx, x - 3 * dy] > 0)))
            legal[:, action] &= ~boundary
        legal[:, _STAY] = True
        legal[:, 13:] = targets
        scores[:, 13:] = self.weights.hit * targets
        multiple = target_count >= 2
        if multiple.any():
            attack = self._attack_scores(obs[multiple])

            attack -= np.where(targets[multiple], attack, np.inf).min(axis=1, keepdims=True)
            scores[multiple, 13:] = self.weights.hit + attack

        moving = live & (target_count == 0)
        if moving.any():
            local = obs if moving.all() else obs[moving]
            scores[moving, :13] = self._move_scores(local, hp[moving])
        return scores, legal

    def _move_scores(self, local, hp):
        weights = self.weights
        view = local[:, _VIEW_Y, _VIEW_X]
        ally = (view[..., 1] > 0).astype(np.float32)
        ally[:, _CENTER_CELL] = 0
        enemy = view[..., 3] > 0
        rows, targets = np.nonzero(enemy)
        geometry = ally @ _ALLY_KERNEL
        adjacent_allies = geometry[:, :13]
        support = np.minimum(geometry[:, 13:] / 3, 1.0)
        strength_kernel = _SUPPORT[_STAY]
        friend_power = (ally * (0.5 + 0.5 * view[..., 2])) @ strength_kernel
        enemy_power = (enemy * (0.5 + 0.5 * view[..., 4])) @ strength_kernel
        balance = (hp + friend_power - enemy_power) / (1.0 + hp + friend_power + enemy_power)

        risk = np.zeros((len(local), 13), dtype=np.float32)
        approach = np.broadcast_to(_SEARCH, risk.shape).copy()
        enemy_visible = np.zeros(len(local), dtype=bool)
        if len(rows):
            starts = np.r_[0, np.flatnonzero(np.diff(rows)) + 1]
            active = rows[starts]
            enemy_visible[active] = True
            distance = np.minimum.reduceat(_CHEBYSHEV[targets], starts, axis=0)
            approach[active] = distance[:, _STAY, None] - distance
            counts = (enemy[active].astype(np.float32) @ _ENEMY_KERNEL).astype(np.intp)


            hits_minus_one = np.floor(np.round(hp[active] * 5.0, 6)).astype(np.intp)
            risk[active] = _RISK[counts[:, :13], counts[:, 13:], hits_minus_one[:, None]]
        occupied = (view[:, _MOVE_CELLS, 1] > 0) & _MOVING
        crowd = .76 * occupied + .03 * adjacent_allies
        recovery = self._recovery(view, hp, risk, enemy_visible, local)
        score = (weights.approach * (1 + .25 * balance[:, None]) * approach
                 + weights.support * support - weights.crowd * crowd
                 - weights.risk * (1 + .6 * np.maximum(0, -balance[:, None])) * risk
                 + weights.recovery * recovery)
        score[:, _STAY] -= .13
        return score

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
    if TRAIN_OPPONENT_MODE not in ("random", "random_h8_curriculum"):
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
    adviser = HeuristicBot() if cfg["guidance_weight"] or cfg["h8_max_probability"] else None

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
