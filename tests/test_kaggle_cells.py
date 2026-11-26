"""Protect the v2 course measurement path in both Git notebook templates."""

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
