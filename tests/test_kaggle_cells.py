"""Protect the v2 course measurement path in both Git notebook templates."""

import ast
import hashlib
import json
from pathlib import Path
import unittest


class KaggleCellTests(unittest.TestCase):
    def test_course_measurement_cells_match_each_family_starter(self):
        directory = Path(__file__).resolve().parents[1] / "notebooks/submission"
        evaluator_hashes = {
            "value": "9a4e9a43d272dd59ab5ca21bcc16761dc11c9694e221800370fa5b10924c0a63",
            "policy": "b7d802f2692ba0cd70b844c409f243d8cd7367a9fcb3aaef65fd94de304dd319",
        }
        for family, evaluator in evaluator_hashes.items():
            notebook = json.loads((directory / f"A_{family}_based.ipynb").read_bytes())
            protected = {
                "5c178169": "d48323eea81630a9d4eae6f9311c41556280ae5fb07db1f48c10b309827eb227",  # wrappers
                "f86c7263": evaluator,
                "e93bfac3": "5cc775346d2708a993a45f5482fce4c51c01b930dde096070706a9af080343ef",  # export check
                "87d6dabb": "3f7a6c0c25bdc5e2a490acc22bba28153fd93119be3151db42d501a13fb66d49",  # A results
            }
            cells = [cell for cell in notebook["cells"] if cell.get("id") in protected]
            with self.subTest(family=family):
                self.assertEqual([cell["id"] for cell in cells], list(protected))
                for cell in cells:
                    self.assertEqual(cell["cell_type"], "code")
                    source = "".join(cell["source"]).encode("utf-8")
                    self.assertEqual(hashlib.sha256(source).hexdigest(), protected[cell["id"]], cell["id"])

    def test_value_cells_use_kaggle_heuristic_and_reject_mixed_mode(self):
        submission = Path(__file__).resolve().parents[1] / "notebooks/submission"
        notebook = json.loads((submission / "A_value_based.ipynb").read_bytes())
        cell_9 = "".join(notebook["cells"][9]["source"])
        cell_11 = "".join(notebook["cells"][11]["source"])
        cell_13 = "".join(notebook["cells"][13]["source"])

        for idx, text in ((9, cell_9), (11, cell_11), (13, cell_13)):
            ast.parse(text, filename=f"A_value_based.ipynb:cell_{idx}")

        self.assertIn("f0a727980b3236db01d4edf1a2a513478caae4e33ebd7eccde5453d380ba0a7c", cell_9)
        self.assertIn("HEURISTIC_RATIO = 2.0 / 3.0", cell_9)
        self.assertIn("TRAIN_OPPONENT_MODE = 'heuristic_random_2_1'", cell_9)
        self.assertIn("Staff Base is for evaluation only", cell_9)
        self.assertIn("Staff Base is for evaluation only", cell_13)
        self.assertIn("make_opponent_sampler", cell_13)
        self.assertIn("heuristic_policy", cell_13)
        self.assertNotIn("class HeuristicBot", cell_13)

        source_dir = submission / "versions/source"
        for path in sorted(source_dir.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            with self.subTest(path=str(path.relative_to(source_dir))):
                ast.parse(text, filename=str(path))
                self.assertNotIn("class HeuristicBot", text)
