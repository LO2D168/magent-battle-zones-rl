"""Inference-only tactical probes against the frozen v31 Hard actor."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import battle_zones as bz
from battle_zones.env import MOVE_OFFSETS, VIEW_RADIUS
import numpy as np
import torch

from battle_rl.course import sha256, starter_namespace


SEEDS = (917501, 917502, 917503)
MODES = ("h8", "cohesion", "green")
STAY = MOVE_OFFSETS.index((0, 0))
r = VIEW_RADIUS
y, x = np.mgrid[-r:r + 1, -r:r + 1]
OFFSETS = np.stack((x.ravel(), y.ravel()), axis=1)
IN_VIEW = (OFFSETS ** 2).sum(1) <= r ** 2
OTHER = IN_VIEW & (OFFSETS != 0).any(1)
MOVES = np.asarray(MOVE_OFFSETS)
LANDINGS = (MOVES[:, 1] + r) * (2 * r + 1) + MOVES[:, 0] + r
DISTANCE = ((MOVES[:, None, :] - OFFSETS[None, :, :]) ** 2).sum(2)
NEAR = (DISTANCE <= 9).astype(np.float32)


def local_features(obs):
    view = obs.reshape(-1, (2 * r + 1) ** 2, 7)
    ally = (view[..., 1] > 0) & OTHER
    enemy = (view[..., 3] > 0) & IN_VIEW
    return view, ally, enemy


def bonus(mode, obs, legal):
    view, ally, enemy = local_features(obs)
    cells = view[:, LANDINGS]
    moving_only = ~legal[:, len(MOVES):].any(1)
    live = obs[:, r, r, 1] > 0
    open_cell = (cells[..., 1] == 0) | (np.arange(len(MOVES)) == STAY)
    stays_open = open_cell & moving_only[:, None] & live[:, None]
    if mode == "cohesion":
        distance = np.where(ally[:, None, :], DISTANCE, 200).min(2)
        edge = np.clip((distance - 25) / 11, 0, 1)
        return -0.35 * edge * stays_open * ally.any(1)[:, None]
    green = (cells[..., 6] > 0) & (cells[..., 5] == 0)
    injury = np.clip((0.8 - obs[:, r, r, 2]) / 0.8, 0, 1)[:, None]
    support = ally.astype(np.float32) @ NEAR.T
    threat = (enemy.astype(np.float32) @ NEAR.T) > 0
    group = np.clip(support / 2, 0, 1) * np.clip((6 - support) / 2, 0, 1)
    return 0.50 * injury * group * green * ~threat * stays_open


def check_scenarios():
    obs = np.zeros((3, 13, 13, 7), dtype=np.float32)
    obs[:, r, r, 1] = 1
    obs[:, r, r, 2] = 0.5
    obs[:, r, r + 5, 1] = 1
    obs[:, r, r + 1, 6] = 1
    obs[:, r - 1, r + 1, 1] = 1
    obs[0, r - 1, r + 1, 1] = 0
    obs[2, r, r, 2] = 1.0
    legal = np.zeros((3, 21), dtype=bool)
    legal[:, :len(MOVES)] = True
    left = MOVE_OFFSETS.index((-2, 0))
    right = MOVE_OFFSETS.index((1, 0))
    cohesion = bonus("cohesion", obs, legal)
    green = bonus("green", obs, legal)
    assert cohesion[0, left] < cohesion[0, right]
    assert green[1, right] > 0 and green[2, right] == 0
    obs[1, r, r + 1, 5] = 1
    assert bonus("green", obs, legal)[1, right] == 0
    legal[0, len(MOVES)] = True
    assert not bonus("cohesion", obs, legal)[0].any()


class Telemetry:
    def __init__(self):
        self.contacted = False
        self.telemetry = dict(live_decisions=0, isolated=0, eligible_isolation=0,
                              green_injured=0, green_injured_with_ally=0, green_full=0, injured=0,
                              changed_argmax=0)

    def record(self, obs, changed=None):
        view, ally, enemy = local_features(obs)
        live = obs[:, r, r, 1] > 0
        self.contacted |= bool(enemy[live].any())
        if self.contacted:
            hp = obs[:, r, r, 2]
            green = (obs[:, r, r, 6] > 0) & (obs[:, r, r, 5] == 0)
            wounded_green = live & green & (hp < 0.8)
            green_neighbor = ally & (NEAR[STAY] > 0) & (view[..., 6] > 0) & (view[..., 5] == 0)
            self.telemetry["live_decisions"] += int(live.sum())
            if live.sum() >= 2:
                self.telemetry["eligible_isolation"] += int(live.sum())
                self.telemetry["isolated"] += int((live & ~ally.any(1)).sum())
            self.telemetry["green_injured"] += int(wounded_green.sum())
            self.telemetry["green_injured_with_ally"] += int((wounded_green & green_neighbor.any(1)).sum())
            self.telemetry["green_full"] += int((live & green & (hp >= 0.95)).sum())
            self.telemetry["injured"] += int((live & (hp < 0.8)).sum())
            if changed is not None:
                self.telemetry["changed_argmax"] += int((changed & live).sum())


class ObservableActor(Telemetry):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def act(self, obs):
        self.record(obs)
        return self.actor.act(obs)


class ObservableH8(Telemetry):
    def __init__(self, model, mode):
        super().__init__()
        self.model, self.mode = model, mode

    @torch.inference_mode()
    def act(self, obs):
        tensor = torch.as_tensor(obs, dtype=torch.float32)
        scores, legal = self.model.score_actions(tensor)
        baseline = self.model._selection_logits(scores, legal)
        logits = baseline
        if self.mode != "h8":
            changed = scores.clone()
            changed[:, :len(MOVES)] += torch.from_numpy(bonus(self.mode, obs, legal.numpy())).float()
            logits = self.model._selection_logits(changed, legal)

        self.record(obs, (baseline.argmax(1) != logits.argmax(1)).numpy())
        return torch.distributions.Categorical(logits=logits).sample().numpy()


def init_worker(v31, starter, h8):
    global kit, v31_actor, h8_module
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    kit = starter_namespace(starter, device="cpu")
    v31_actor = kit["load_policy"](str(v31))
    h8_module = torch.jit.load(str(h8), map_location="cpu").eval()


def play(task):
    mode, seed, side = task
    probe = ObservableH8(h8_module, mode)
    v31 = ObservableActor(v31_actor)
    red, blue = (probe, v31) if side == "red" else (v31, probe)
    kit["seed_everything"](seed)
    env = bz.parallel_env("hard", max_cycles=500)
    try:
        stats, _ = kit["run_episode"](env, red, blue, seed)
    finally:
        env.close()
    other = "blue" if side == "red" else "red"
    return dict(mode=mode, seed=seed, side=side, winner=stats["winner"], frames=int(stats["frames"]),
                alive=int(stats[f"{side}_alive"]), opponent_alive=int(stats[f"{other}_alive"]),
                v31=v31.telemetry, **probe.telemetry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--league', type=Path, required=True)
    parser.add_argument('--heuristic', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    check_scenarios()
    entry = next(r for r in json.loads((args.league / "roster.json").read_bytes()) if r["id"] == "v31")
    v31 = args.league / entry["path"]
    assert sha256(v31) == entry["sha256"]
    assert sha256(args.heuristic) == "f0a727980b3236db01d4edf1a2a513478caae4e33ebd7eccde5453d380ba0a7c"
    tasks = [(mode, seed, side) for mode in MODES for seed in SEEDS for side in ("red", "blue")]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("fork"), initializer=init_worker,
                             initargs=(v31, args.league / "starter_kit.ipynb", args.heuristic)) as pool:
        results = list(pool.map(play, tasks))
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Completed {len(results)} Hard inference-only matches", flush=True)
