import unittest
from unittest.mock import patch

from scripts.validate_submission import a_revisions, validate_a_rows


class CourseResultsTests(unittest.TestCase):
    def test_freeze_resolves_each_a_source_independently(self):
        freeze = {"revision": "b" * 40}
        self.assertEqual(a_revisions(freeze), dict.fromkeys(("value_based", "policy_based"), "b" * 40))
        freeze["a_revisions"] = {"value_based": "1" * 40, "policy_based": "2" * 40}
        with patch("scripts.validate_submission.subprocess.check_output",
                   side_effect=["1" * 40 + "\n", "2" * 40 + "\n"]):
            self.assertEqual(a_revisions(freeze), freeze["a_revisions"])
        del freeze["a_revisions"]["policy_based"]
        with self.assertRaisesRegex(ValueError, "both A source revisions"):
            a_revisions(freeze)

    def test_v2_metrics_require_all_six_evaluated_pairs(self):
        rows = []
        for experiment, setting, count in (("easy_to_easy", "easy", 20),
                                            ("hard_to_hard", "hard", 50),
                                            ("easy_to_hard", "hard", 50)):
            for opponent in ("random", "base_policy"):
                rows.append(dict(experiment=experiment, setting=setting, episodes=count,
                                 opponent=opponent, status="evaluated", eval_seed=20261216,
                                 metrics=dict(setting=setting, episodes=count, win=0.5, draw=0.2,
                                              loss=0.3, kill_pct=50, death_pct=40, kd_ratio=1.25,
                                              mean_len=480)))
        data = dict(rows=rows, family="value-based", algorithm="vdn")
        validate_a_rows(data, "value_based", "vdn")
        with self.assertRaisesRegex(ValueError, "Staff Base is for evaluation only"):
            validate_a_rows(dict(data, training_opponent_mode="mixed"), "value_based", "vdn")
        with self.assertRaisesRegex(ValueError, "Wrong result file"):
            validate_a_rows(data, "policy_based", "mappo")
        rows[-1].update(status="pending_base_policy", metrics=None)
        with self.assertRaisesRegex(ValueError, "Missing official evaluation"):
            validate_a_rows(data, "value_based", "vdn")
