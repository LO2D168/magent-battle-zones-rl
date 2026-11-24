"""Verify the original environment, evaluator, and exported TorchScript contract."""

import argparse
import json
from pathlib import Path
import tempfile
import time

from battle_rl.course import starter_namespace, verify_tree


def inspect_environment(kit):
    bz, np = kit["bz"], kit["np"]
    results = {}
    for setting in ("easy", "hard"):
        env = bz.parallel_env(setting)
        try:
            obs, _ = env.reset(seed=8)
            assert len(obs) == len(env.agents) == 162
            assert all(value.shape == (13, 13, 7) and value.dtype == np.float32 for value in obs.values())
            assert env.action_space("red_0").n == 21
            state = env.state()
            assert state.shape == (45, 45, 7) and state.dtype == np.float32
            assert np.array_equal(state[:, ::-1, [0, 3, 4, 1, 2, 5, 6]], env.state(team="blue"))
            assert np.array_equal(obs["red_0"], obs["blue_0"])
            assert np.array_equal(bz.MIRROR_ACTION[bz.MIRROR_ACTION], np.arange(21))
            assert np.array_equal(state[..., 5:], state[:, ::-1, 5:])
            _, _, mult = bz.rasterize(env.zones, 45)
            assert np.array_equal(mult, env.recover_map)
            assert np.all(mult[state[..., 5] > 0] == 0)
            assert np.all(mult[state[..., 6] > 0] == 2)
            assert np.all(mult[(state[..., 5:] == 0).all(-1)] == 1)
            env.reset(seed=9)
            different = not np.array_equal(env.state()[..., 5:], state[..., 5:])
            assert different == (setting == "hard")
            env.reset(seed=8)
            assert np.array_equal(env.state(), state)
            assert bz.render_state(state, cell=4).shape == (180, 180, 3)
            start = time.perf_counter()
            stats, _ = kit["run_episode"](
                env, kit["RandomPolicy"](seed=1), kit["RandomPolicy"](seed=2), kit["EVAL_SEED"]
            )
            results[setting] = dict(stats, steps_per_second=round(stats["frames"] / (time.perf_counter() - start), 1))
            assert not env.agents and 0 < stats["frames"] <= 500
            assert stats["red_kills"] == 81 - stats["blue_alive"]
            assert stats["red_deaths"] == 81 - stats["red_alive"]
            expected = "red" if stats["red_alive"] > stats["blue_alive"] else "blue" if stats["red_alive"] < stats["blue_alive"] else "draw"
            assert stats["winner"] == expected
        finally:
            env.close()
    return results


def validate_policy(path, torch, device="cpu"):
    model = torch.jit.load(str(path), map_location=device).eval()
    with torch.no_grad():
        for count in (1, 7, 81):
            obs = torch.zeros(count, 13, 13, 7, device=device)
            logits = model(obs)
            if logits.shape != (count, 21):
                raise ValueError(f"{path}: expected a ({count}, 21) output")
            if not logits.is_floating_point() or not torch.isfinite(logits).all():
                raise ValueError(f"{path}: expected finite floating point action scores")


def inspect_regeneration(kit):
    """Check HP after the same legal moves and hit on each terrain type."""
    bz, np = kit["bz"], kit["np"]
    cases = (("normal", [], 8.1), ("red", [bz.Zone("red", 21, 12, 3)], 8.0),
             ("green", [bz.Zone("green", 21, 12, 3)], 8.2))
    measured = {}
    for description, layout, expected in cases:
        env = bz.parallel_env("easy")
        try:
            env.reset(seed=0, options={"zones": layout})
            for red, blue in ((8, 8), (8, 7), (17, 6)):
                moves = dict.fromkeys(env.agents, 6)
                moves.update(red_72=red, blue_72=blue)
                obs, reward, _, _, _ = env.step(moves)
            hp = float(obs["blue_72"][6, 6, 2]) * 10
            assert np.isclose(hp, expected), (description, hp, expected)
            assert np.isclose(reward["red_72"], 0.095)
            measured[description] = round(hp, 2)
        finally:
            env.close()
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--ippo", action="store_true", help="Run a short two-setting reference training smoke")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    kit = starter_namespace(args.workspace / "starter_kit.ipynb", ippo=True, device=args.device)
    torch = kit["torch"]
    torch.set_num_threads(1)
    print(f"Course source files verified: {verify_tree(args.workspace / 'battle_zones.zip', args.workspace / 'vendor')}")
    print(f"torch={torch.__version__}, simulator={kit['bz'].__version__}, device={args.device}")
    print(json.dumps(inspect_environment(kit), indent=2))
    print(f"Post-hit HP by zone: {inspect_regeneration(kit)}")
    with tempfile.TemporaryDirectory() as directory:
        for setting in ("easy", "hard") if args.ippo else ("easy",):
            path = str(Path(directory) / f"ippo_{setting}.pt")
            actor_critic = kit["ActorCritic"]().to(args.device)
            if args.ippo:
                cfg = dict(kit["CFG"], train_minutes=0.015, max_cycles=8, rollout_len=8, epochs=1)
                actor_critic, history, episodes = kit["train_ippo"](setting, cfg=cfg)
                assert history and episodes
                print(f"IPPO {setting}: {len(history)} updates, {len(episodes)} short episodes")
            kit["export_actor"](actor_critic, path)
            validate_policy(path, torch, args.device)
            metrics = kit["evaluate"](kit["load_policy"](path), kit["RandomPolicy"](seed=7),
                                      setting, n_episodes=1, max_cycles=8)
            assert metrics["episodes"] == 1 and metrics["win"] + metrics["draw"] + metrics["loss"] == 1
            print(f"TorchScript / exact evaluator passed on {setting}; batch sizes 1, 7, 81")


if __name__ == "__main__":
    main()
