"""Build the self-contained TorchScript version of the team's NumPy opponent."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Tuple

import numpy as np
import torch
from torch import Tensor, nn

import heuristic_bot as source


class HeuristicPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        dx, dy = np.trunc(source._MOVES.T / 2).astype(np.int64)
        midpoint = (6 + dy) * 13 + 6 + dx
        sideways = 3 * dx * 13 + 3 * dy
        for name, data in {
            "midpoint": midpoint, "border_left": midpoint + sideways,
            "border_right": midpoint - sideways, "long_move": (dx != 0) | (dy != 0),
            "view_ids": source._VIEW_Y * 13 + source._VIEW_X,
            "view_x": source._VIEW_X, "view_y": source._VIEW_Y,
            "move_ids": source._MOVE_Y * 13 + source._MOVE_X,
            "attack_ids": source._ATTACK_Y * 13 + source._ATTACK_X,
            "ally_ids": source._ALLY_Y * 13 + source._ALLY_X,
            "attack_y": source._ATTACK_Y, "attack_x": source._ATTACK_X,
            "neighbor_ids": source._NEIGHBOR_IDS, "ego_targets": source._EGO_TARGETS,
            "target_count": source._TARGET_COUNT, "shared_target": source._SHARED_TARGET,
            "finish": source._FINISH, "marginal": source._MARGINAL, "risk": source._RISK,
            "ally_kernel": source._ALLY_KERNEL, "enemy_kernel": source._ENEMY_KERNEL,
            "strength_kernel": source._SUPPORT[6], "search": source._SEARCH,
            "distance": source._CHEBYSHEV.T, "step_distance": source._STEP_DISTANCE,
            "moving": source._MOVING, "move_cells": source._MOVE_CELLS,
        }.items():
            self.register_buffer(name, torch.from_numpy(np.ascontiguousarray(data)))
        self.center = int(np.flatnonzero(source._CENTER_CELL)[0])
        weights = source.HeuristicWeights()
        for name, value in vars(weights).items():
            setattr(self, "w_" + name, float(value))
        # Integrate the original uniform tie-breaking noise only when different
        # scores are within 1e-5. Equal best scores have equal probability.
        nodes, weights_gauss = np.polynomial.legendre.leggauss(11)
        self.register_buffer("nodes", torch.from_numpy((nodes + 1) * .5))
        self.register_buffer("integration_weights", torch.from_numpy(weights_gauss * .5))

    def _hit_bins(self, hp: Tensor) -> Tensor:
        return torch.floor(torch.round(hp * 5.0, decimals=6)).long()

    def _attacks(self, obs: Tensor) -> Tensor:
        n = obs.size(0)
        flat = obs.reshape(n, 169, 7)
        hp = flat[:, self.attack_ids, 4].clamp(0, 1)
        support = (flat[:, self.ally_ids, 1] > 0).sum(2) - (flat[:, 84, 1:2] > 0).long()
        bins = self._hit_bins(hp)
        finish = self.finish[support, bins]
        score = (self.w_hit + self.w_finish * (finish + self.w_marginal_mix * (self.marginal[support, bins] - finish))
                 + .18 * (1 - hp)).double() + .045 * support.double() + .006 * self.attack_y.double() + .003 * self.attack_x.double()

        patch = obs[:, 3:10, 3:10]
        enemies = patch[..., 3].reshape(n, 49) > 0
        enemy_hp = patch[..., 4].reshape(n, 49)
        remaining = (self._hit_bins(enemy_hp) + 1).float()
        allies = patch[:, 1:6, 1:6, 1].reshape(n, 25) > 0
        options = enemies[:, self.neighbor_ids].sum(2)
        shared = (enemies[:, self.ego_targets].float() @ self.shared_target) > 0
        slots = torch.arange(25, device=obs.device)
        earlier = (options < options[:, 12:13]) | ((options == options[:, 12:13]) & (slots < 12))
        competing = allies & shared & earlier
        # Unique integer keys implement NumPy's stable ordering on equal option counts.
        order = (torch.where(competing, options, 10) * 25 + slots).argsort(1)
        priority = (self.w_coverage * (allies.float() @ self.target_count) - .25 * enemy_hp).double()
        priority = priority - .002 * torch.arange(49, device=obs.device, dtype=torch.float64)
        rank = torch.where(enemies, priority - remaining, -100.)
        ally_hp = patch[:, 1:6, 1:6, 2].reshape(n, 25)
        damage = 1. - self.w_reserve_hits * (ally_hp < .36).double()
        rows = torch.arange(n, device=obs.device)
        prior = competing.sum(1)
        for i in range(int(prior.max())):
            slot = order[:, i]
            ids = self.neighbor_ids[slot]
            choice = rank.gather(1, ids).argmax(1)
            chosen = ids[rows, choice]
            useful = rank[rows, chosen] > -99.
            left = (remaining[rows, chosen] - damage[rows, slot] * (i < prior)).float()
            remaining[rows, chosen] = left
            rank[rows, chosen] = torch.where(useful & (left > 0), priority[rows, chosen] - left, -100.)
        final_rank = rank[:, self.ego_targets]
        choice = final_rank.argmax(1)
        score[rows, choice] += (final_rank[rows, choice] > -99.).double() * self.w_allocation
        return score

    def _inside(self, lines: Tensor, coords: Tensor) -> Tensor:
        axis = torch.arange(13, device=lines.device)
        low = torch.where(lines[:, :6], axis[:6], -1).amax(1, keepdim=True)
        high = torch.where(lines[:, 7:], axis[7:], 13).amin(1, keepdim=True)
        return (coords > low) & (coords < high)

    def _recovery(self, obs: Tensor, view: Tensor, hp: Tensor, risk: Tensor, seen: Tensor) -> Tensor:
        result = torch.zeros_like(risk)
        ids = torch.nonzero((hp < .8) & (risk[:, 6] < .45)).flatten()
        if ids.numel() == 0:
            return result
        cells = view[ids]
        h = hp[ids]
        missing = .8 - h
        wall = obs[ids, :, :, 0] > 0
        vertical = wall[:, 6, :] & (wall[:, 3:6, :].all(1) | wall[:, 7:10, :].all(1))
        horizontal = wall[:, :, 6] & (wall[:, :, 3:6].all(2) | wall[:, :, 7:10].all(2))
        open_cells = (cells[..., 0] <= 0) & (cells[..., 5] <= 0)
        open_cells = open_cells & self._inside(vertical, self.view_x) & self._inside(horizontal, self.view_y)
        green = cells[..., 6] > 0
        heal = missing[:, None].double() * torch.where(green, 50., 100.)
        travel = self.step_distance[6] * torch.where(seen[ids, None], 1., .5)
        cost = torch.where(open_cells, heal + travel, 1e4)
        best = (cost[:, None, :] + self.step_distance).amin(2)
        progress = (best[:, 6:7] - best) * .65
        progress = torch.where(open_cells.any(1, keepdim=True), progress, 0.)
        hold = open_cells[:, self.center] & (risk[ids, 6] < .08) & (green[:, self.center] | (h < .38))
        progress[:, 6] += hold * (.28 + .75 * missing)
        result[ids] = (progress.clamp(-1, 1) * (1 - h[:, None]).square()).float()
        return result

    def _moves(self, obs: Tensor, hp: Tensor) -> Tensor:
        view = obs.reshape(-1, 169, 7)[:, self.view_ids]
        ally = (view[..., 1] > 0).float()
        ally[:, self.center] = 0
        enemy = view[..., 3] > 0
        seen = enemy.any(1)
        geometry = ally @ self.ally_kernel
        friendly = (ally * (.5 + .5 * view[..., 2])) @ self.strength_kernel
        hostile = (enemy * (.5 + .5 * view[..., 4])) @ self.strength_kernel
        balance = (hp + friendly - hostile) / (1 + hp + friendly + hostile)
        counts = (enemy.float() @ self.enemy_kernel).long()
        risk = self.risk[counts[:, :13], counts[:, 13:], self._hit_bins(hp)[:, None]]
        distance = torch.where(enemy[:, None, :], self.distance, 20.).amin(2)
        approach = torch.where(seen[:, None], distance[:, 6:7] - distance, self.search)
        occupied = (view[:, self.move_cells, 1] > 0) & self.moving
        crowd = .76 * occupied.double() + .03 * geometry[:, :13]
        recovery = self._recovery(obs, view, hp, risk, seen)
        score = (self.w_approach * (1 + .25 * balance[:, None]) * approach
                 + self.w_support * (geometry[:, 13:] / 3.).clamp(max=1)).double()
        score = score - self.w_crowd * crowd - self.w_risk * (1 + .6 * (-balance[:, None]).clamp(min=0)) * risk + self.w_recovery * recovery
        score[:, 6] -= .13
        return score.float()

    def score_actions(self, obs: Tensor) -> Tuple[Tensor, Tensor]:
        if obs.dim() != 4 or obs.size(1) != 13 or obs.size(2) != 13 or obs.size(3) != 7:
            raise ValueError("Expected a batch of (13, 13, 7) observations")
        obs = obs.float()
        n = obs.size(0)
        flat = obs.reshape(n, 169, 7)
        hp = obs[:, 6, 6, 2].clamp(0, 1)
        live = (hp > 0) | (obs[:, 6, 6, 1] > 0)
        targets = (flat[:, self.attack_ids, 3] > 0) & live[:, None]
        cells = flat[:, self.move_ids]
        legal_moves = live[:, None] & (cells[..., 0] <= 0) & (cells[..., 3] <= 0)
        wall = flat[:, self.midpoint, 0] > 0
        beyond = (flat[:, self.border_left, 0] > 0) | (flat[:, self.border_right, 0] > 0)
        legal_moves = legal_moves & ~(self.long_move & wall & beyond)
        legal_moves[:, 6] = True
        legal = torch.cat((legal_moves, targets), 1)
        scores = torch.zeros((n, 21), dtype=obs.dtype, device=obs.device)
        scores[:, 13:] = self.w_hit * targets.float()
        count = targets.sum(1)
        multi = torch.nonzero(count >= 2).flatten()
        if multi.numel() > 0:
            hits = self._attacks(obs[multi])
            lowest = hits.masked_fill(~targets[multi], float("inf")).amin(1, keepdim=True)
            scores[multi, 13:] = (self.w_hit + (hits - lowest)).float()
        movers = torch.nonzero(live & (count == 0)).flatten()
        if movers.numel() > 0:
            scores[movers, :13] = self._moves(obs[movers], hp[movers])
        return scores, legal

    def forward(self, obs: Tensor) -> Tensor:
        scores, legal = self.score_actions(obs)
        return self._selection_logits(scores, legal)

    def _selection_logits(self, scores: Tensor, legal: Tensor) -> Tensor:
        best = scores.masked_fill(~legal, -1e30).amax(1, keepdim=True)
        delta = (scores.double() - best.double()) / 1e-5
        high = torch.where(legal, (1 + delta).clamp(0, 1), 0.)
        logits = torch.where(high == 1, 0., -1000.).float()
        ambiguous = torch.nonzero(((high > 0) & (high < 1)).any(1)).flatten()
        if ambiguous.numel() > 0:
            # P(i wins) = integral of the other actions' uniform CDFs over
            # i's support above the largest unperturbed score. Split at CDF
            # breakpoints. Each product has degree <= 20 on each interval.
            ends = high[ambiguous].sort(1).values
            left = torch.cat((torch.zeros_like(ends[:, :1]), ends[:, :-1]), 1)
            width = ends - left
            points = left[:, :, None] + width[:, :, None] * self.nodes
            cdf = (points[..., None] + 1 - high[ambiguous, None, None, :]).clamp(0., 1.)
            density = cdf.prod(3, keepdim=True) / cdf.clamp(min=1e-300)
            density = density * (points[..., None] < high[ambiguous, None, None, :])
            probability = ((density * self.integration_weights[None, None, :, None]).sum(2) * width[:, :, None]).sum(1)
            logits[ambiguous] = torch.where(probability > 0, probability.clamp(min=1e-300).log(), -1000.).float()
        return logits


def main():
    output = Path(__file__).with_name("heuristic_policy.pt")
    with TemporaryDirectory(dir=output.parent) as staging:
        candidate = Path(staging) / output.name
        scripted = torch.jit.script(HeuristicPolicy().eval())
        torch.jit.save(scripted, str(candidate))
        reloaded = torch.jit.load(str(candidate), map_location="cpu")
        for n in (0, 1, 7, 81):
            logits = reloaded(torch.zeros(n, 13, 13, 7))
            assert logits.shape == (n, 21) and torch.isfinite(logits).all()
        os.replace(candidate, output)
    print(output, output.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
