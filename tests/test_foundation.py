import json
import math
from pathlib import Path
import tempfile
import unittest
import zipfile

from battle_rl.budget import TrainingBudget
from battle_rl.course import extract, package_files
from battle_rl.evaluation import MATRIX_A, evaluate_a, evaluate_b
from battle_rl.freeze import notebook_digest


class FoundationTests(unittest.TestCase):
    def test_training_budget_has_one_clock_and_rejects_overage(self):
        timestamp = [100]
        budget = TrainingBudget(total_seconds=60, reserve_seconds=5, clock=lambda: timestamp[0])
        self.assertTrue(budget.can_start(1, until=20))
        timestamp[0] = 120
        self.assertFalse(budget.can_start(1, until=20))
        self.assertTrue(budget.can_start(35))
        timestamp[0] = 160
        self.assertEqual(budget.finish(), 60)
        timestamp[0] += 0.01
        with self.assertRaises(TimeoutError):
            budget.finish()

    def test_zip_validation_and_extraction(self):
        workspace = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            with zipfile.ZipFile(destination / "bad.zip", "w") as archive:
                archive.writestr("battle_zones/../outside.txt", "invalid")
            with zipfile.ZipFile(destination / "bad.zip") as archive, self.assertRaises(ValueError):
                list(package_files(archive))
            original = workspace / "battle_zones.zip"
            if original.exists():
                self.assertEqual(extract(original, destination), 26)
                self.assertEqual(extract(original, destination), 26)
                (destination / "battle_zones/setup.py").write_text("changed", encoding="utf-8")
                with self.assertRaises(ValueError):
                    extract(original, destination)

    def test_official_protocol_dispatch(self):
        calls = []
        seeds = []

        def recording_evaluate(red, blue, setting, **kwargs):
            calls.append((red, blue, setting, kwargs))
            return dict(win=0.6, draw=0.2, loss=0.2, kill_pct=70, death_pct=30, kd_ratio=2, mean_len=500)

        kit = dict(EVAL_SEED=20261216, load_policy=str, evaluate=recording_evaluate,
                   RandomPolicy=lambda seed: f"random-{seed}", seed_everything=seeds.append)
        a = evaluate_a(kit, {"easy": "easy.pt", "hard": "hard.pt"},
                       {"easy": "easy-base.pt", "hard": "hard-base.pt"})
        self.assertEqual([(r["train"], r["setting"], r["episodes"]) for r in a[::2]], list(MATRIX_A))
        self.assertEqual([r["opponent"] for r in a], ["random", "base"] * 3)
        b = evaluate_b(kit, "hard.pt", {"course": "course.pt"})
        self.assertEqual(calls[-1], ("hard.pt", "course.pt", "hard", dict(n_episodes=50, seed=20261216)))
        self.assertTrue(math.isclose(b["score"], 0.7))
        self.assertEqual(seeds, [20261216] * 7)

    def test_frozen_notebook_allows_only_literal_path_changes(self):
        root = Path(__file__).resolve().parents[1]
        template = root / "notebooks/submission/evaluation_B.ipynb"
        data = json.loads(template.read_text(encoding="utf-8"))
        data["metadata"]["battle_rl"] = {"source_revision": "example"}
        config = next(cell for cell in data["cells"] if cell.get("metadata", {}).get("tags") == ["baseline-paths"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evaluation_B.ipynb"

            def digest():
                path.write_text(json.dumps(data), encoding="utf-8")
                return notebook_digest(path)

            frozen = digest()
            config["source"] = ['POLICY_PATH = "candidate.pt"\n', 'BASELINE_DIR = "new_bases"']
            config["execution_count"] = 1
            self.assertEqual(frozen, digest())
            data["cells"][-1]["source"].append("\nprint(1)")
            self.assertNotEqual(frozen, digest())
            config["source"].append("\nPOLICY_PATH = build_path()")
            with self.assertRaises(ValueError):
                digest()
