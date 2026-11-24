# Run manifests

Each experimental run writes `runs/<run-id>/manifest.json` before execution and records a final state: pending, running, completed, failed or interrupted. Keep only lightweight evidence here. Store raw logs, replays, traces and models outside Git.

Use an ID like `20261128T031500Z-qmix-v0.1.0-seed0`. Include: `run_id`, `family`, `algorithm_version`, `git_commit`, `environment_sha256`, `dependency_versions`, `config_sha256`, `training_seeds`, `training` (settings, opponent, budget_seconds, actual_seconds, env_steps, agent_transitions, gradient_updates and training metrics), `evaluation`, `artifacts` (checksum and location), `hardware` (comparison_group, CPU/GPU, memory), `status` and reproduction command.

Every evaluation row includes `train`, `setting`, `opponent`, `protocol`, full map `seeds`, `episodes`, `win`, `draw`, `loss`, `kill_pct`, `death_pct`, `kd_ratio` and `mean_len`. Keep per-episode data outside Git or add a lightweight verified summary.
