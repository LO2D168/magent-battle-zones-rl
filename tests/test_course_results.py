import unittest

from scripts.validate_submission import validate_a_rows


class CourseResultsTests(unittest.TestCase):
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
        with self.assertRaisesRegex(ValueError, "Wrong result file"):
            validate_a_rows(data, "policy_based", "mappo")
        rows[-1].update(status="pending_base_policy", metrics=None)
        with self.assertRaisesRegex(ValueError, "Missing official evaluation"):
            validate_a_rows(data, "value_based", "vdn")
