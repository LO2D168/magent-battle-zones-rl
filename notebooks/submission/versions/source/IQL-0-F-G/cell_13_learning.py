IQL_CONFIG = dict(
    gamma=0.99, lr=2e-4, batch_size=64, capacity=32768, warmup=2048,
    train_every=4, target_every=150, grad_clip=10.0,
    epsilon_end=0.08, epsilon_decay_steps=4500, log_every=500,
)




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
    adviser = HeuristicBot() if GUIDANCE_WEIGHT > 0 else None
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
