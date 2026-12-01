"""Local-observation Battle-Zones opponent based on the H8 heuristic design."""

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
    """Produce one int64 action per (13, 13, 7) local observation."""

    def __init__(self, seed=0, weights=HeuristicWeights()):
        self.rng = np.random.default_rng(seed)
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

    def act(self, obs):
        """Notebook policy interface. Empty batches are supported."""
        scores, legal = self.score_actions(obs)

        tie_break = self.rng.uniform(0.0, 1e-5, size=scores.shape)
        return np.where(legal, scores + tie_break, -np.inf).argmax(axis=1).astype(np.int64)



import hashlib
import io
import zipfile
from pathlib import Path

TEACHER_SHA = "40e62e9dbfeb45b77c1e88d1bec640b6cddde38da14f12e9626f03bafcb85136"
BANK_PROTOCOL = "iql0f-h8-v4-bank-4"
SNAPSHOT_EPISODES = (1, 3, 7)
CHECKPOINT_EVERY_UPDATES = 10000
MARGIN = 0.2
CONFIG = dict(gamma=0.99, lr=2e-4, batch_size=64, capacity=32768, warmup=2048,
              train_every=4, target_every=150, grad_clip=10.0, epsilon_end=0.08,
              epsilon_half_life=1000, epsilon_uncertainty=0.12, epsilon_weakness=0.18,
              log_every=500, guidance_weight=0.7, guidance_top_share=0.75,
              guidance_temperature=1.0, q_temperature=0.25, max_q_log_odds=3.,
              retreat_relative_cutoff=0.5, risk_loss_weight=0.2)


def teacher_set(obs, scores, legal):

    valid = legal & np.isfinite(scores)
    ranked = np.where(valid, scores.astype(np.float64), -np.inf)
    peak = ranked.max(1, keepdims=True)
    possible = valid & (ranked > peak - 1e-5)
    counts = valid.sum(1)
    live = (obs[:, 6, 6, 1] > 0) | (obs[:, 6, 6, 2] > 0)
    informative = live & ((counts == 1) | (possible.sum(1) < counts))
    return possible & informative[:, None]


def masked_margin(q, teacher, margin=MARGIN, trust=None):

    labeled = teacher.any(1)
    floor = torch.finfo(q.dtype).min
    top = q.masked_fill(~teacher, floor).amax(1)
    competitor = q.masked_fill(teacher, floor).amax(1)
    top = torch.where(labeled, top, 0.0)
    hinge = (competitor - top + margin).clamp_min(0)
    if trust is not None:
        hinge = hinge * trust
    return hinge.masked_fill(~labeled, 0).sum() / labeled.sum().clamp_min(1)


def retreat_candidates(obs, legal, weakness, relief, cfg):
    cells = obs[:, _MOVE_Y, _MOVE_X]
    moves = legal[:, :13] & _MOVING & (cells[..., 1] == 0)
    moves &= (cells[..., 5] == 0) | (obs[:, 6, 6, 5:6] > 0)
    gains = np.where(moves & (weakness[:, None] > 0), relief[:, :13], 0.).clip(min=0)
    best = gains.max(1, keepdims=True)
    mask = np.zeros_like(legal)
    mask[:, :13] = (gains > 0) & (gains >= cfg["retreat_relative_cutoff"] * best)
    return mask


def retreat_weight(weakness, retreat):
    return (2 * weakness / (1 + weakness)) * retreat.any(1)


def epsilon_values(q, weakness, steps, cfg):
    top = np.partition(q, -2, axis=1)[:, -2:]
    uncertainty = np.exp(-(top[:, 1] - top[:, 0]) / cfg["q_temperature"])
    decay = np.exp2(-steps / cfg["epsilon_half_life"])
    extra = cfg["epsilon_uncertainty"] * uncertainty + cfg["epsilon_weakness"] * weakness
    floor = cfg["epsilon_end"]
    start = cfg.get("epsilon_start", 1.)
    return floor + (start - floor) * decay + (1 - floor) * (1 - decay) * extra


def guidance_probabilities(q, scores, legal, priority, retreat, blend, cfg, available=None):
    """Tilt a tactical prior by Q across competing suggestions, then mix in free exploration."""
    weight = cfg["guidance_weight"]
    uniform = (np.full(q.shape, 1.0 / q.shape[1]) if available is None
               else available / available.sum(axis=1, keepdims=True))
    active = (priority.any(1) | retreat.any(1)) & (weight > 0)
    probabilities = uniform.copy()
    if not active.any():
        return probabilities, active
    top, escape = priority[active], retreat[active]
    ranked = np.where(legal[active] & np.isfinite(scores[active]), scores[active], -np.inf)
    peak = ranked.max(1, keepdims=True)
    soft = np.exp((ranked - np.where(np.isfinite(peak), peak, 0)) / cfg["guidance_temperature"])
    soft /= np.maximum(soft.sum(1, keepdims=True), 1.e-12)
    top_share = cfg["guidance_top_share"]
    h8 = top_share * top / top.sum(1, keepdims=True).clip(min=1) + (1 - top_share) * soft
    mix = np.where(top.any(1), blend[active], 1.)[:, None]
    prior = (1 - mix) * h8 + mix * escape / escape.sum(1, keepdims=True).clip(min=1)
    values = q[active].astype(np.float64)
    highest = np.where(prior > 0, values, -np.inf).max(1, keepdims=True)
    log_ratio = ((values - highest) / cfg["q_temperature"]).clip(-cfg["max_q_log_odds"], 0)
    advised = prior * np.exp(log_ratio)
    probabilities[active] = (1 - weight) * uniform[active] + weight * advised / advised.sum(1, keepdims=True)
    return probabilities, active


def behavior_actions(q, scores, legal, labels, retreat, blend, epsilon, explore_rng, advice_rng, cfg,
                     available=None):
    actions = q.argmax(1)
    explore = explore_rng.random(len(q)) < epsilon
    probs, active = guidance_probabilities(q[explore], scores[explore], legal[explore],
                                           labels[explore], retreat[explore], blend[explore], cfg,
                                           available=None if available is None else available[explore])
    cdf = probs.cumsum(axis=1)
    if available is None:
        cdf[:, -1] = 1.
    else:
        columns = np.arange(q.shape[1])
        last = np.where(available[explore], columns, 0).max(1)
        cdf[columns >= last[:, None]] = 1.
    actions[explore] = (advice_rng.random((len(probs), 1)) >= cdf).sum(1)
    advised = np.zeros(len(q), dtype=bool)
    advised[explore] = active
    return actions, explore, advised


def risk_prediction_loss(predictions, actions, current_risk, next_risk, bootstrap):
    predicted = predictions.gather(1, actions[:, None]).squeeze(1)
    delta = (next_risk - current_risk).detach()
    per_row = F.smooth_l1_loss(predicted, delta, reduction="none")
    return (per_row * bootstrap).sum() / bootstrap.sum().clamp_min(1)


def bank_name(setting):
    return f"v4_h8_risk_q_bank_{setting}.zip"


def bank_path(setting):
    name = bank_name(setting)
    override = os.environ.get("V4_BANK_DIR")
    if override:
        return Path(override) / name
    paths = list(Path("/kaggle/input").rglob(name))
    if len(paths) != 1:
        raise RuntimeError(f"Attach one V4 output containing {name} as Kaggle Input, or set V4_BANK_DIR.")
    return paths[0]


class SnapshotBank:
    def __init__(self, setting, seed, control, device, cfg=CONFIG, *,
                 output_path=None, input_path=None, protocol=BANK_PROTOCOL):
        self.control, self.device = control, device
        self.output_path = output_path
        self.models, self.payloads, self.hashes = {}, {}, {}
        self.meta = dict(protocol=protocol, teacher=TEACHER_SHA, q_architecture=Q_ARCHITECTURE,
                         setting=setting, seed=seed,
                         snapshot_episodes=list(SNAPSHOT_EPISODES), learner_config=dict(cfg))
        if control:
            return
        with zipfile.ZipFile(input_path or bank_path(setting)) as z:
            manifest = json.loads(z.read("manifest.json"))
            if any(manifest.get(k) != v for k, v in self.meta.items()):
                raise ValueError("V4 bank belongs to a different setting, seed, teacher or training configuration.")
            if not manifest["files"]:
                raise ValueError("V4 bank is empty. Use the output from a completed V4 run.")
            for ep, digest in manifest["files"].items():
                ep = int(ep)
                raw = z.read(f"{ep}.pt")
                if ep not in SNAPSHOT_EPISODES or hashlib.sha256(raw).hexdigest() != digest:
                    raise ValueError("Invalid V4 snapshot ID or SHA-256.")
                model = AgentQ()
                model.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
                self.models[ep] = model.to(device).eval().requires_grad_(False)
                self.hashes[ep] = digest

    def begin_episode(self, ep, online):
        if self.control and ep in SNAPSHOT_EPISODES:
            model = deepcopy(online).eval().requires_grad_(False)
            self.models[ep] = model
            stream = io.BytesIO()
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, stream)
            self.payloads[ep] = stream.getvalue()
            self.hashes[ep] = hashlib.sha256(self.payloads[ep]).hexdigest()
        available = sorted(k for k in self.models if k <= ep)

        rng = np.random.default_rng([self.meta["seed"], ep, 519])
        slot = int(rng.integers(3))
        if slot == 2 and available:
            pick = int(rng.choice(available))
            return f"snapshot_{pick}", self.models[pick]
        return ("h8", None) if slot == 1 else ("random", None)

    def save(self):
        if self.control:
            path = self.output_path or Path(OUT_DIR) / bank_name(self.meta["setting"])
            temp = path.with_suffix(".tmp")
            with zipfile.ZipFile(temp, "w") as z:
                for ep, raw in self.payloads.items():
                    z.writestr(f"{ep}.pt", raw)
                z.writestr("manifest.json", json.dumps(dict(self.meta, files=self.hashes)))
            temp.replace(path)


@torch.no_grad()
def greedy_actions(model, obs, device):
    return model(torch.from_numpy(obs).to(device)).argmax(1).cpu().numpy()


def save_step_checkpoint(model, setting, steps, updates):
    folder = Path(OUT_DIR) / "checkpoints"
    folder.mkdir(exist_ok=True)
    path = folder / f"{ALG_NAME}_{setting}_u{updates:06d}.pt"
    save_policy(model, path)
    return dict(path=f"checkpoints/{path.name}", updates=updates, env_steps=steps,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())



TEAM_SLOTS = 81
VDN_CFG = dict(CONFIG, capacity=512, batch_size=4, warmup=64)
TEACHER_WEIGHT = 0.5
VDN_BANK_PROTOCOL = "vdn-h8-bank-1"


class JointReplay:
    def __init__(self, capacity, device):
        self.obs = torch.empty((capacity, 2, TEAM_SLOTS, 13, 13, 7), dtype=torch.float16, device=device)
        self.slots = torch.empty((capacity, TEAM_SLOTS, 4), dtype=torch.float32, device=device)
        self.labels = torch.empty((capacity, TEAM_SLOTS, bz.N_ACTIONS), dtype=torch.bool, device=device)
        self.team = torch.empty((capacity, 2), dtype=torch.float32, device=device)
        self.capacity, self.size, self.cursor = capacity, 0, 0

    def add(self, obs, following, actions, alive, bootstrap, labels, trust, team_reward, team_bootstrap):
        slot_fields = np.column_stack((actions, alive, bootstrap, trust)).astype(np.float32)
        team_fields = np.asarray((team_reward, team_bootstrap), dtype=np.float32)
        images = np.stack((obs, following)).astype(np.float16)
        for dest, data in ((self.obs, images), (self.slots, slot_fields),
                           (self.labels, labels), (self.team, team_fields)):
            dest[self.cursor].copy_(torch.from_numpy(data))
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, size, rng):
        rows = torch.randint(self.size, (size,), device=self.obs.device, generator=rng)
        return self.obs[rows].float(), self.slots[rows], self.labels[rows], self.team[rows]


def team_value(q, actions, live):
    utilities = q.float().gather(-1, actions.unsqueeze(-1)).squeeze(-1)

    return utilities.masked_fill(~live, 0.).sum(-1) / q.shape[-2]


def vdn_losses(online, target, batch, cfg, device_type):
    pair, slots, labels, team = batch
    batch_size, _, slot_count = pair.shape[:3]
    obs, following = (image.reshape(-1, 13, 13, 7) for image in pair.unbind(dim=1))
    actions = slots[..., 0].long()
    alive, bootstrap = slots[..., 1].bool(), slots[..., 2].bool()
    trust = slots[..., 3].reshape(-1)
    with torch.autocast(device_type, dtype=torch.float16, enabled=device_type == "cuda"):
        now, risk_prediction, risk_now, _ = online.training_values(obs)
        with torch.no_grad():
            next_online, _, risk_next, _ = online.training_values(following)
            next_target = target(following)
    qt = now.reshape(batch_size, slot_count, -1)
    next_actions = next_online.float().reshape_as(qt).argmax(-1)
    value = team_value(qt, actions, alive)
    future = team_value(next_target.reshape_as(qt), next_actions, bootstrap)
    expected = team[:, 0] + cfg["gamma"] * future.masked_fill(team[:, 1] == 0, 0.)
    td = F.smooth_l1_loss(value, expected)
    risk = risk_prediction_loss(risk_prediction.float(), actions.reshape(-1), risk_now.float(),
                                risk_next.float(), (bootstrap & team[:, 1:2].bool()).reshape(-1))
    valid_labels = (labels & alive[..., None]).reshape(-1, bz.N_ACTIONS)
    imitation = masked_margin(now.float(), valid_labels, trust=trust)
    return td, risk, imitation


def vdn_bank_file(setting):
    return Path(OUT_DIR) / f"vdn_h8_bank_{setting}.zip"


def diagnostic_bank_path(setting):
    if ALG_NAME == "vdn_h8_survival":
        return parent_path(f"vdn_h8_bank_{setting}.zip")
    return bank_path(setting) if os.environ.get("V4_BANK_DIR") else vdn_bank_file(setting)


def vdn_bank(setting, seed, device, cfg):
    if os.environ.get("V4_BANK_DIR"):
        return SnapshotBank(setting, seed, False, device)
    return SnapshotBank(setting, seed, True, device, cfg, output_path=vdn_bank_file(setting),
                        protocol=VDN_BANK_PROTOCOL)


def vdn_transition(red_slots, live, following, rewards, terms, truncs, finished):
    next_obs, _ = stack_obs(following, red_slots, live.intersection(following))
    bootstrap = np.asarray(
        [not finished and name in live and name in following
         and not terms.get(name, False) and not truncs.get(name, False) for name in red_slots],
        dtype=bool,
    )

    team_reward = sum(rewards.get(name, 0.) for name in red_slots) / len(red_slots)
    return next_obs, bootstrap, team_reward


def train_one_setting(setting, seed, budget_seconds, cfg=None):
    global TRAIN_OPPONENT_MODE
    if DEVICE.type != "cuda":
        raise RuntimeError("Enable a GPU accelerator on Kaggle.")
    survival = ALG_NAME == "vdn_h8_survival"
    if cfg is None:
        cfg = SURVIVAL_CFG if survival else VDN_CFG
    mode = ("random_h8_v11_frozen" if survival else
            "random_h8_v4_snapshots" if os.environ.get("V4_BANK_DIR") else "random_h8_vdn_snapshots")
    if TRAIN_OPPONENT_MODE not in ("random", mode):
        raise ValueError("Training opponents must be Random, H8 or the selected local snapshot bank.")
    TRAIN_OPPONENT_MODE = mode
    start = time.monotonic()
    deadline = start + max(0., budget_seconds - 2.)
    if setting == "easy" and mode == "random_h8_v4_snapshots":
        vdn_bank("hard", TRAIN_SEEDS["hard"], torch.device("cpu"), cfg)
    if survival and setting == "easy":
        for needed_setting in ("easy", "hard"):
            parent_path(f"vdn_h8_{needed_setting}_state.pt")
            parent_path(f"vdn_h8_bank_{needed_setting}.zip")
    bank = survival_bank(setting, seed, DEVICE) if survival else vdn_bank(setting, seed, DEVICE, cfg)
    seed_everything(seed)
    online = (load_parent_model(setting, guarded=True) if survival else AgentQ())
    online = online.to(device=DEVICE, memory_format=torch.channels_last)
    target = deepcopy(online).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg["lr"], fused=True)
    scaler = torch.amp.GradScaler("cuda")
    replay = JointReplay(cfg["capacity"], DEVICE)
    replay_rng = torch.Generator(device=DEVICE).manual_seed(seed + 2)
    explore_rng = np.random.default_rng(seed + 1)
    advice_rng = np.random.default_rng(seed + 4)
    teacher = HeuristicBot()
    env = bz.parallel_env(setting, max_cycles=500, seed=seed, step_reward=0.,
                          dead_penalty=-1., attack_penalty=-0.02)
    history, episodes, checkpoints = [], [], []
    opponent_steps = {}
    stats = dict(live_decisions=0, explored=0, advised=0, followed_h8=0,
                 weak=0, escape_available=0, escape_taken=0)
    if survival:
        stats.update(guarded_decisions=0, guarded_attacks=0)
    steps = updates = 0
    epsilon_sum = 0.
    latest = None

    def log():
        td, risk, imitation, loss = [float(x) for x in latest] if latest else [None] * 4
        recent = episodes[-10:]
        row = dict(env_steps=steps, updates=updates, loss=loss, team_td_loss=td, risk_loss=risk,
                   teacher_loss=imitation, epsilon_mean=epsilon_sum/max(stats["live_decisions"], 1),
                   minutes=(time.monotonic()-start)/60, opponent_steps=dict(opponent_steps),
                   win=float(np.mean([e["winner"] == "red" for e in recent])) if recent else None,
                   death_pct=float(np.mean([100*e["red_deaths"]/e["n_red"] for e in recent])) if recent else None,
                   **stats)
        if survival:
            row["teacher_weight"] = survival_margin(updates, cfg)
        history.append(row)
        print(f"[{ALG_NAME} {setting}] {row}")

    try:
        red_slots = team_names(env, "red")
        if len(red_slots) != TEAM_SLOTS:
            raise ValueError(f"Expected {TEAM_SLOTS} red slots, got {len(red_slots)}.")
        while time.monotonic() < deadline:
            ep = len(episodes)
            obs, _ = env.reset(seed=seed + ep)
            kind, rival = bank.begin_episode(ep, online)
            opp_seed = int(np.random.SeedSequence([seed, ep, 901]).generate_state(1)[0])
            blue_h8 = HeuristicBot(seed=opp_seed)
            blue_random = np.random.default_rng(opp_seed)
            live = set(env.agents)
            earlier_deaths = 0
            while time.monotonic() < deadline:
                before, alive_mask = stack_obs(obs, red_slots, live.intersection(obs))
                alive = alive_mask.astype(bool)
                red = [name for name, active in zip(red_slots, alive) if active]
                blue = [name for name in env.agents if name.startswith("blue_")]
                current = before[alive]
                scores, legal = teacher.score_actions(current)
                labels = teacher_set(current, scores, legal)
                with torch.no_grad():
                    q, _, weakness, relief = online.training_values(torch.from_numpy(current).to(DEVICE))
                    values = torch.cat((q, weakness[:, None], relief), dim=1).cpu().numpy()
                q, weakness, relief = np.split(values, [bz.N_ACTIONS, bz.N_ACTIONS + 1], axis=1)
                weakness = weakness[:, 0]
                available = q != MASKED_Q if survival else None
                if available is not None:
                    labels &= available
                    legal &= available
                retreat = retreat_candidates(current, legal, weakness, relief, cfg)
                blend = retreat_weight(weakness, retreat)
                epsilon = epsilon_values(q, weakness, steps, cfg)
                chosen, explored, advised = behavior_actions(q, scores, legal, labels, retreat, blend,
                                                            epsilon, explore_rng, advice_rng, cfg, available)
                if available is not None:
                    guarded = ~available[:, -1]
                    stats["guarded_decisions"] += int(guarded.sum())
                    stats["guarded_attacks"] += int((guarded & (chosen >= len(MOVE_OFFSETS))).sum())
                conflict = retreat.any(1) & labels.any(1) & ~(labels & retreat).any(1)
                actions = np.zeros(TEAM_SLOTS, dtype=np.int64)
                labels_by_slot = np.zeros((TEAM_SLOTS, bz.N_ACTIONS), dtype=bool)
                trust = np.zeros(TEAM_SLOTS, dtype=np.float32)
                actions[alive], labels_by_slot[alive], trust[alive] = chosen, labels, np.where(conflict, 1-blend, 1.)

                commands = dict(zip(red, chosen.tolist()))
                if kind == "random":
                    blue_actions = blue_random.integers(bz.N_ACTIONS, size=len(blue))
                elif blue:
                    blue_obs = np.stack([obs[name] for name in blue])
                    blue_actions = blue_h8.act(blue_obs) if kind == "h8" else greedy_actions(rival, blue_obs, DEVICE)
                else:
                    blue_actions = []
                commands.update(zip(blue, map(int, blue_actions)))
                obs, rewards, terms, truncs, _ = env.step(commands)
                live = set(env.agents)
                finished = not live.intersection(red_slots) or all(
                    terms.get(name, False) or truncs.get(name, False) for name in live
                )
                following, bootstrap, reward = vdn_transition(red_slots, live, obs, rewards, terms, truncs, finished)
                episode_stats = env.get_stats() if survival or finished else None
                if survival:
                    deaths = episode_stats["red_deaths"]
                    reward -= cfg["extra_death_penalty"] * (deaths - earlier_deaths) / TEAM_SLOTS
                    earlier_deaths = deaths
                replay.add(before, following, actions, alive, bootstrap, labels_by_slot, trust, reward, not finished)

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
                    td, risk, imitation = vdn_losses(online, target, batch, cfg, DEVICE.type)
                    margin_weight = survival_margin(updates, cfg) if survival else TEACHER_WEIGHT
                    loss = td + cfg["risk_loss_weight"] * risk + margin_weight * imitation
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(online.parameters(), cfg["grad_clip"], foreach=True)
                    scaler.step(optimizer)
                    scaler.update()
                    updates += 1
                    latest = tuple(item.detach() for item in (td, risk, imitation, loss))
                    if updates % cfg["target_every"] == 0:
                        target.load_state_dict(online.state_dict())
                    if updates % CHECKPOINT_EVERY_UPDATES == 0 and time.monotonic() < deadline - 2:
                        checkpoints.append(save_step_checkpoint(online, setting, steps, updates))
                if finished:
                    episodes.append(dict(episode_stats, training_opponent=kind))
                if steps % cfg["log_every"] == 0:
                    log()
                if finished:
                    break
    finally:
        env.close()
    if not history or history[-1]["env_steps"] != steps:
        log()
    bank.save()
    evidence = dict(version=ALG_NAME, algorithm="double_vdn", setting=setting, seed=seed,
                    teacher=TEACHER_SHA, teacher_weight=TEACHER_WEIGHT, margin=MARGIN,
                    q_architecture=Q_ARCHITECTURE, normalization=TEAM_SLOTS, config=cfg,
                    gpu=torch.cuda.get_device_name(DEVICE), training_opponent_mode=mode,
                    snapshot_protocol=bank.meta["protocol"], snapshots=bank.hashes, history=history,
                    checkpoints=checkpoints, episode_opponents=[e["training_opponent"] for e in episodes])
    if survival:
        evidence["parent_script_version_id"] = 376688372
        evidence["parent_state_sha256"] = PARENT_HASHES[f"vdn_h8_{setting}_state.pt"]
    (Path(OUT_DIR) / f"{ALG_NAME}_{setting}_training.json").write_text(json.dumps(evidence), encoding="utf-8")
    return online.eval(), history, episodes



from collections import Counter, defaultdict


AGREEMENT_GROUPS = ("all", "search", "approach", "in_range", "single_target", "multiple_targets",
                    "allies_nearby_no_contact", "injured_no_contact", "low_hp", "flank")


def flank_decisions(positions, observations, actions):


    near, striking = defaultdict(list), defaultdict(list)
    for row, target_col in np.argwhere(observations[:, _ATTACK_Y, _ATTACK_X, 3] > 0):
        direction = _ATTACKS[target_col]
        target = tuple(positions[row] + direction)
        near[target].append((int(row), direction))
        if actions[row] == 13 + target_col:
            striking[target].append((int(row), direction))

    def flank_members(entries):
        members = set()
        for i, (first, u) in enumerate(entries):
            for second, v in entries[i+1:]:
                if np.dot(u, v) <= 0:
                    members.update((first, second))
        return members

    involved = np.zeros(len(actions), dtype=bool)
    opportunities = coordinated = 0
    for target, entries in near.items():
        members = flank_members(entries)
        if members:
            opportunities += 1
            involved[list(members)] = True
            coordinated += int(bool(flank_members(striking[target])))
    return involved, Counter(engaged_target_frames=len(near), flank_opportunities=opportunities,
                             coordinated_strikes=coordinated)


def diagnostic_episode(setting, seed, actor, driver, other, device):


    bot = HeuristicBot(seed=seed + 1)
    tactical_features = LocalActionFeatures().to(device).eval()
    counts = Counter()
    env = bz.parallel_env(setting, max_cycles=500)
    try:
        obs, _ = env.reset(seed=seed)
        while env.agents:
            red = [n for n in env.agents if n.startswith("red_")]
            blue = [n for n in env.agents if n.startswith("blue_")]
            x = np.stack([obs[n] for n in red])
            student = greedy_actions(actor, x, device)
            source_action = bot.act(x)
            played = source_action if driver == "h8" else student
            scores, legal = bot.score_actions(x)
            labels = teacher_set(x, scores, legal)
            live_label = labels.any(axis=1)
            agreed = labels[np.arange(len(red)), student]
            with torch.no_grad():
                risk, relief = local_tactics(tactical_features(torch.from_numpy(x).to(device)))
                tactical = torch.cat((risk[:, None], relief), dim=1).cpu().numpy()
            retreat = retreat_candidates(x, legal, tactical[:, 0], tactical[:, 1:], CONFIG)
            idx = np.arange(len(red))
            counts["weak_decisions"] += int((tactical[:, 0] > 0).sum())
            counts["escape_opportunities"] += int(retreat.any(1).sum())
            counts["actor_escapes"] += int(retreat[idx, student].sum())
            counts["h8_escapes"] += int(retreat[idx, source_action].sum())
            counts["suggested_decisions"] += int((labels | retreat).any(1).sum())
            counts["actor_outside_suggestions"] += int(((labels | retreat).any(1)
                                                         & ~(agreed | retreat[idx, student])).sum())
            counts["red_decisions"] += len(red)
            counts["unlabeled"] += int((~live_label).sum())
            handle = env.handles[0]
            by_name = {env.possible_agents[int(i)]: p for i, p in
                       zip(env.env.get_agent_id(handle), env.env.get_pos(handle))}
            pos = np.stack([by_name[n] for n in red])
            flank, counters = flank_decisions(pos, x, played)
            counts.update(counters)
            alternative = student if driver == "h8" else source_action
            _, other_counts = flank_decisions(pos, x, alternative)
            actor_counts, h8_counts = ((other_counts, counters) if driver == "h8" else (counters, other_counts))
            counts["actor_strikes_same_states"] += actor_counts["coordinated_strikes"]
            counts["h8_strikes_same_states"] += h8_counts["coordinated_strikes"]
            target_count = legal[:, 13:].sum(1)
            contact = target_count > 0
            visible = (x[..., 3] > 0).any(axis=(1, 2))
            allies_nearby = (x[:, 4:9, 4:9, 1] > 0).sum(axis=(1, 2)) > 1
            hp = x[:, 6, 6, 2]
            situations = (live_label, ~visible, visible & ~contact, contact, target_count == 1,
                          target_count >= 2, allies_nearby & ~contact, (hp < .8) & ~contact,
                          hp <= .35, flank)
            for group, where in zip(AGREEMENT_GROUPS, situations):
                select = live_label & where
                counts[group + "_n"] += int(select.sum())
                counts[group + "_match"] += int((select & agreed).sum())
            commands = dict(zip(red, played.tolist()))
            blue_action = other.act(np.stack([obs[n] for n in blue]))
            commands.update(zip(blue, blue_action.tolist()))
            obs, *_ = env.step(commands)
        stats = env.get_stats()
    finally:
        env.close()
    result = dict(counts)
    for group in AGREEMENT_GROUPS:
        n = counts[group + "_n"]
        result[group + "_agreement"] = counts[group + "_match"]/n if n else None
    for metric, num, den in (("flank_creation_rate", "flank_opportunities", "engaged_target_frames"),
                             ("flank_execution_rate", "coordinated_strikes", "flank_opportunities"),
                             ("actor_escape_rate", "actor_escapes", "escape_opportunities"),
                             ("h8_escape_rate", "h8_escapes", "escape_opportunities"),
                             ("actor_outside_rate", "actor_outside_suggestions", "suggested_decisions")):
        result[metric] = counts[num]/counts[den] if counts[den] else None
    return dict(driver=driver, setting=setting, seed=seed, winner=stats["winner"],
                survivor_diff=int(stats["red_alive"]-stats["blue_alive"]), **result)


def run_h8_diagnostics(seeds=(731001, 731002, 731003), checkpoint_update=None):
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Specify distinct held-out seeds.")
    rows = []
    hashes = {}
    output = Path(OUT_DIR)
    tags = f"_u{checkpoint_update:06d}" if checkpoint_update is not None else ""
    for setting in ("easy", "hard"):
        path = output / f"{ALG_NAME}_{setting}.pt"
        if checkpoint_update is not None:
            path = output / "checkpoints" / f"{ALG_NAME}_{setting}{tags}.pt"
        hashes[setting] = hashlib.sha256(path.read_bytes()).hexdigest()
        actor = torch.jit.load(str(path), map_location=DEVICE).eval()

        bank_file = diagnostic_bank_path(setting)
        with zipfile.ZipFile(bank_file) as z:
            manifest = json.loads(z.read("manifest.json"))
            snapshot_ep = min((int(k) for k in manifest["files"]), default=None)
            if snapshot_ep is not None:
                raw = z.read(f"{snapshot_ep}.pt")
                if hashlib.sha256(raw).hexdigest() != manifest["files"][str(snapshot_ep)]:
                    raise ValueError("Diagnostic snapshot hash mismatch.")
                snapshot = AgentQ().to(DEVICE).eval()
                snapshot.load_state_dict(torch.load(io.BytesIO(raw), map_location=DEVICE, weights_only=True))
        names = ["random", "h8"] + ([f"snapshot_{snapshot_ep}"] if snapshot_ep is not None else [])
        if base_policy is not None:
            names.append("staff")
        for name in names:
            for seed in seeds:
                for driver in ("h8", "actor"):
                    seed_everything(seed)
                    if name == "random":
                        blue = RandomPolicy(seed=seed+2)
                    elif name == "h8":
                        blue = HeuristicBot(seed=seed+2)
                    elif name == "staff":
                        blue = base_policy
                    else:
                        blue = TorchPolicy(snapshot, device=DEVICE, deterministic=True)
                    row = diagnostic_episode(setting, seed, actor, driver, blue, DEVICE)
                    rows.append(dict(opponent=name, **row))
        print(f"{ALG_NAME}: finished {setting} diagnostics")
    out = output / f"{ALG_NAME}{tags}_h8_diagnostics.json"
    out.write_text(json.dumps(dict(teacher=TEACHER_SHA, actor_sha256=hashes, seeds=list(seeds),
                                   staff_attached=base_policy is not None, checkpoint_update=checkpoint_update,
                                   rows=rows),
                              indent=2, allow_nan=False), encoding="utf-8")
    print(out)
    print("setting / opponent / red | wins-draws-losses | mean survivors (red-blue) | "
          "agreement in flank | flanks/engaged | executed/flanks")
    for group in sorted({(r["setting"], r["opponent"], r["driver"]) for r in rows}):
        part = [r for r in rows if (r["setting"], r["opponent"], r["driver"]) == group]
        winners = Counter(r["winner"] for r in part)
        def ratio(num, den):
            hits, total = sum(r[num] for r in part), sum(r[den] for r in part)
            return f"{hits}/{total} ({hits/total:.1%})" if total else "0/0 (n/a)"
        print(*group, f"{winners['red']}-{winners['draw']}-{winners['blue']}",
              f"{np.mean([r['survivor_diff'] for r in part]):+.1f}", ratio("flank_match","flank_n"),
              ratio("flank_opportunities","engaged_target_frames"),
              ratio("coordinated_strikes","flank_opportunities"), sep=" | ")
    return rows



SURVIVAL_CFG = dict(VDN_CFG, lr=1.e-4, epsilon_start=.35, extra_death_penalty=.25,
                    margin_end=.1, margin_decay_updates=10000)
PARENT_HASHES = {
    "vdn_h8_easy_state.pt": "b7381e8c9484d0c2add3d21d04f5bedbc3bfa59c818296faeb4f4865924dc770",
    "vdn_h8_hard_state.pt": "661d5399e89ec70d7ad20bc0621ea4de4c82762012e406366db6d53d52b8ebb0",
    "vdn_h8_bank_easy.zip": "38f7259eccbe95e1afc2c9ff02879db2cd1ba16b13b83c2616679c9dfa2b4a7b",
    "vdn_h8_bank_hard.zip": "c9e247e9c62f81511175793c50e928aa590cb369284bf760496d9b79bec7f759",
}


def parent_path(name):
    folder = os.environ.get("VDN_V11_DIR")
    paths = [Path(folder) / name] if folder else sorted(Path("/kaggle/input").rglob(name))
    for path in paths:
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == PARENT_HASHES[name]:
            return path
    raise FileNotFoundError(f"Attach the Kaggle v11 Output containing the exact {name} (scriptVersionId 376688372).")


def load_parent_model(setting, guarded=False):
    model = SurvivalAgentQ() if guarded else AgentQ()
    path = parent_path(f"vdn_h8_{setting}_state.pt")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model


def survival_bank(setting, seed, device):
    return SnapshotBank(setting, seed, False, device, VDN_CFG, protocol=VDN_BANK_PROTOCOL,
                        input_path=parent_path(f"vdn_h8_bank_{setting}.zip"))


def survival_margin(updates, cfg):
    progress = min(1., updates / cfg["margin_decay_updates"])
    return TEACHER_WEIGHT + (cfg["margin_end"] - TEACHER_WEIGHT) * progress


def score_h8_pair(actor, setting, seeds):
    env = bz.parallel_env(setting, max_cycles=500)
    try:
        rows = [run_episode(env, actor, HeuristicBot(seed=seed + 2), seed)[0] for seed in seeds]
    finally:
        env.close()
    n = len(rows)
    return dict(
        wins=sum(row["winner"] == "red" for row in rows),
        draws=sum(row["winner"] == "draw" for row in rows),
        losses=sum(row["winner"] == "blue" for row in rows),
        deaths_pct=100 * sum(row["red_deaths"] for row in rows) / sum(row["n_red"] for row in rows),
        kills_pct=100 * sum(row["red_kills"] for row in rows) / sum(row["n_blue"] for row in rows),
        survivor_diff=sum(row["red_alive"] - row["blue_alive"] for row in rows) / n,
        mean_steps=sum(row["frames"] for row in rows) / n,
        episodes=[dict(seed=seed, **row) for seed, row in zip(seeds, rows)],
    )


def run_h8_matches():
    destination = Path(OUT_DIR)
    competitors = {}
    actor_hashes = {}
    for setting in ("easy", "hard"):
        actor_path = destination / f"{ALG_NAME}_{setting}.pt"
        actor_hashes[setting] = hashlib.sha256(actor_path.read_bytes()).hexdigest()
        competitors[setting] = {
            "parent_v11": TorchPolicy(load_parent_model(setting), device=DEVICE, deterministic=True),
            "parent_v11_with_guard": TorchPolicy(load_parent_model(setting, guarded=True),
                                               device=DEVICE, deterministic=True),
            "fine_tuned": load_policy(str(actor_path), deterministic=True),
        }
    for update in (10000, 20000):
        paths = {setting: destination / "checkpoints" / f"{ALG_NAME}_{setting}_u{update:06d}.pt"
                 for setting in competitors}
        if all(path.is_file() for path in paths.values()):
            for setting, path in paths.items():
                competitors[setting][f"fine_tuned_u{update:06d}"] = load_policy(str(path), deterministic=True)
    rows = []
    for source, setting, count in (("easy", "easy", 20), ("hard", "hard", 50), ("easy", "hard", 50)):
        seeds = range(731001, 731001 + count)
        for name, actor in competitors[source].items():
            result = score_h8_pair(actor, setting, seeds)
            print(f"{source}->{setting} {name} vs H8: "
                  f"{result['wins']}/{result['draws']}/{result['losses']}, "
                  f"losses={result['deaths_pct']:.2f}% kills={result['kills_pct']:.2f}%")
            rows.append(dict(actor=name, actor_setting=source, arena=setting, **result))
    output_path = destination / "vdn_h8_survival_vs_h8.json"
    output_path.write_text(json.dumps(dict(teacher_sha256=TEACHER_SHA, parent_script_version_id=376688372,
                                          fine_tuned_actor_sha256=actor_hashes, rows=rows),
                                     indent=2, allow_nan=False), encoding="utf-8")
    return rows
