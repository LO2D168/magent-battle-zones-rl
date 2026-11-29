"""Check the shipped .pt through the course loader and the Battle-Zones simulator."""
import ast
import json
from pathlib import Path

import battle_zones as bz
import numpy as np
import torch

from heuristic_bot import HeuristicBot


def main():
    root = Path(__file__).resolve().parent
    cells = json.loads((root.parents[1] / "notebooks/submission/A_value_based.ipynb").read_bytes())["cells"]
    tree = ast.parse("".join(cells[5]["source"]))
    names = {"Policy", "TorchPolicy", "load_policy", "team_names", "stack_obs"}
    helpers = [node for node in tree.body if getattr(node, "name", "") in names]
    scope = dict(np=np, torch=torch, DEVICE=torch.device("cpu"), bz=bz)
    exec(compile(ast.Module(body=helpers, type_ignores=[]), "course_loader", "exec"), scope)
    torch.manual_seed(7309)
    actor = scope["load_policy"](str(root / "heuristic_policy.pt"))
    # Exercise rare near-ties that game trajectories may never contain. For
    # two tied leaders and one laggard, the laggard wins with probability h^3/3.
    tie_scores = torch.zeros((4, 21))
    tie_mask = torch.zeros_like(tie_scores, dtype=torch.bool)
    tie_mask[:, :2] = True
    tie_scores[0, 1] = -5e-6
    tie_mask[1, 2] = True
    tie_scores[1, 2] = -5e-6
    tie_mask[3] = True
    computed = actor.m._selection_logits(tie_scores, tie_mask).softmax(1)
    torch.testing.assert_close(computed[0, :2], torch.tensor([.875, .125]))
    torch.testing.assert_close(computed[1, :3], torch.tensor([23/48, 23/48, 1/24]))
    torch.testing.assert_close(computed[2, :2], torch.tensor([.5, .5]))
    torch.testing.assert_close(computed[3], torch.full((21,), 1/21))
    reference = HeuristicBot(seed=3053)
    rng = np.random.default_rng(7109)
    total = unique = near_ties = 0

    def compare(obs):
        nonlocal total, unique, near_ties
        scores, legal = reference.score_actions(obs)
        tensor = torch.from_numpy(obs)
        actual_scores, actual_legal = actor.m.score_actions(tensor)
        if not np.array_equal(actual_legal.numpy(), legal):
            i, a = np.argwhere(actual_legal.numpy() != legal)[0]
            raise AssertionError((i, a, actual_legal[i, a], legal[i, a], np.argwhere(obs[i, :, :, 0] > 0)))
        np.testing.assert_allclose(actual_scores.numpy(), scores, atol=6e-7, rtol=3e-7)
        logits = actor.m(tensor)
        assert logits.shape == (len(obs), 21) and torch.isfinite(logits).all()
        action = actor.act(obs)
        assert action.shape == (len(obs),)
        if len(obs):
            masked = np.where(legal, scores, -np.inf).astype(float)
            high = np.clip(1. + (masked - masked.max(1, keepdims=True)) / 1e-5, 0., 1.)
            probs = logits.softmax(1).numpy()
            assert (probs[high == 0] < 1e-12).all()
            assert (high[np.arange(len(obs)), action] > 0).all()
            clear = (high > 0).sum(1) == 1
            np.testing.assert_array_equal(action[clear], reference.act(obs)[clear])
            exact_ties = ~((high > 0) & (high < 1)).any(1)
            expected = (high[exact_ties] == 1).astype(float)
            expected /= expected.sum(1, keepdims=True)
            np.testing.assert_allclose(probs[exact_ties], expected, atol=1e-7)
            # Independent closed form for the most common nontrivial case.
            pairs = (~exact_ties) & ((high > 0).sum(1) == 2)
            if pairs.any():
                runner_up = (high[pairs] > 0) & (high[pairs] < 1)
                np.testing.assert_allclose(probs[pairs][runner_up], high[pairs][runner_up]**2/2, atol=2e-7)
            unique += int(clear.sum())
            near_ties += int((~exact_ties).sum())
            total += len(obs)
        return action

    for n in (0, 1, 7, 81):
        compare(np.zeros((n, 13, 13, 7), np.float32))
    for n in (1, 7, 81, 169):
        obs = np.zeros((n, 13, 13, 7), np.float32)
        occupants = rng.choice(4, (n, 13, 13), p=[.65, .16, .16, .03])
        obs[..., 0] = occupants == 3
        obs[..., 1] = occupants == 1
        obs[..., 3] = occupants == 2
        for channel in (2, 4):
            obs[..., channel] = obs[..., channel - 1] * rng.random((n, 13, 13))
        obs[..., 5:] = rng.integers(0, 2, (n, 13, 13, 2))
        obs[:, 6, 6, :5] = [0, 1, .4, 0, 0]
        compare(obs[:, :, ::-1, :].copy())

    for setting in ("easy", "hard"):
        env = bz.parallel_env(setting, max_cycles=500)
        try:
            obs, _ = env.reset(seed=7309)
            red, blue = (scope["team_names"](env, side) for side in ("red", "blue"))
            other = HeuristicBot(seed=111)
            while env.agents:
                live = set(env.agents)
                xr, mr = scope["stack_obs"](obs, red, live)
                xb, mb = scope["stack_obs"](obs, blue, live)
                compare(xr)
                ar, ab = other.act(xr), compare(xb)
                actions = {a: int(v) for a, v, m in zip(red + blue, np.r_[ar, ab], np.r_[mr, mb]) if m}
                obs, *_ = env.step(actions)
            print(setting, "completed", env.frames, "steps", flush=True)
        finally:
            env.close()
    print(total, "observation rows;", unique, "unique winners;", near_ties, "unequal near-ties")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
