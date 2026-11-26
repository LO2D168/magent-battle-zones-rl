# Evidence handoff

Choose one ID per execution, for example `YYYYMMDD-vdn-v1-seed123`. In `runs/<run-id>/manifest.json` record the family, algorithm version, source commit, status (smoke, completed, failed or interrupted as appropriate), training seeds, environment and dependency versions, hardware, Easy/Hard/combined training seconds and opponent setup. Record the exact completed Kaggle version URL, each artifact's filename, SHA-256 and download location. Label development and official evaluation separately.

For the existing comparison script, use `status: completed`, `training.budget_seconds`, `training.actual_seconds`, `hardware.comparison_group` and an `evaluation` array. Each row records `train`, `setting`, `opponent`, `protocol`, `seeds`, `episodes`, `win`, `draw`, `loss`, `kill_pct`, `death_pct`, `kd_ratio` and `mean_len`. Keep `run_id`, `family` and `algorithm_version` at the top level. The report owner can run `python scripts/research_evidence.py --run <run-id>` with `PYTHONPATH=src` to inspect comparable manifest rows.

The A notebooks both emit a file named `results_A.json`. Keep the two downloads separate, then follow the [submission checklist](../docs/SUBMISSION_CHECKLIST.md) to merge them. Raw logs, plots and private notes stay local. A result report moves to `reports/results/` only on the lead's explicit publication request.
