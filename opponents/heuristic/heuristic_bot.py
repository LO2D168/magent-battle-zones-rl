"""Local-observation Battle-Zones opponent based on the H8 heuristic design."""

from dataclasses import dataclass
from math import comb

import numpy as np


# Offsets are (dx, dy) in Battle-Zones action order. Blue is already mirrored.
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
    # Outside-map padding is zero. Identify each visible straight border and
    # exclude cells beyond it, including two-step jumps from the map edge.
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
    # Index k is the number of extra hits needed after our own hit.
    finish = np.zeros((8, 6), dtype=np.float32)
    marginal = np.zeros_like(finish)
    for support in range(8):
        pmf = _binomial_pmf(support, 0.5)
        finish[support, : min(len(pmf), 6)] = np.cumsum(pmf[::-1])[::-1][:6]
        marginal[support, : min(len(pmf), 6)] = pmf[:6]

    # Current and next adjacent hits share a prior. The wider ring uses 0.25.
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
    """Produce one int64 action per (13, 13, 7) local observation."""

    def __init__(self, seed=0, weights=HeuristicWeights()):
        self.rng = np.random.default_rng(seed)
        self.weights = weights

    def _attack_scores(self, local):
        """Rank adjacent enemies for agents with at least two targets."""
        hp = np.clip(local[:, _ATTACK_Y, _ATTACK_X, 4], 0.0, 1.0)
        # All eight target neighbourhoods include the acting unit once.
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
        # Fewest alternatives first. Ties use canonical grid order, which
        # nearby agents can reproduce independently from overlapping views.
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
        # A red cell disables healing, including a cell marked both red and green.
        recoverable = open_cell & (local[..., 5] <= 0)
        # Only injured agents near a wall need the full playable healing area.
        boundary = (local[..., 0] > 0).any(axis=1)
        if boundary.any():
            recoverable[boundary] &= _playable(observations[np.flatnonzero(needs_help)[boundary]])
        green = local[..., 6] > 0
        heal_time = damage[:, None] * np.where(green, 50.0, 100.0)
        # Approximate the return leg as travel back toward the current local front.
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
        # Only a two-cell cardinal move could land past the one-cell border.
        # Check the continuation of the wall to distinguish it from an isolated obstacle.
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
            # Preserve the ranking and give each visible strike precedence over movement.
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
            # These agents have no current adjacent attacker. The lookup
            # estimates next-step danger around each possible destination.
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

    def act(self, obs):
        """Notebook policy interface. Empty batches are supported."""
        scores, legal = self.score_actions(obs)
        # Seeded tie breaking avoids identical choices in symmetric positions.
        tie_break = self.rng.uniform(0.0, 1e-5, size=scores.shape)
        return np.where(legal, scores + tie_break, -np.inf).argmax(axis=1).astype(np.int64)
