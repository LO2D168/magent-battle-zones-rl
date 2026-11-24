# Experiment protocol

1. Observe a concrete limitation. Register an idea in `ideas/` with a falsifiable prediction, baseline, budget, protocol and promotion criterion. Commit the prediction before evidence-generating runs.
2. Use committed source, exact simulator SHA-256, resolved dependency versions and a hashed config. Record hardware and repository SHA. Label dirty runs as debugging only.
3. Train against permitted opponents. Start with Random and compare to a fixed mixed pool of authorized internal snapshots. Preserve development training seeds, separate held-out development map/opponent seeds, and seal official outcomes until final evaluation.
4. Use equal budgets and paired map seeds for comparisons. Report per-opponent results, win/draw/loss, kill/death percentages, K/D, episode lengths and actual runtime. Use whole episodes in an episode bootstrap, preserve pairs for differences, and treat training seed as the top-level replicate when available.
5. Write or finalize the manifest under `runs/<run-id>/manifest.json` even on interrupted or failed runs. Recover analyses from the manifest and local artifacts.
6. Have a teammate or independent reviewer check mathematics, fairness, uncertainty, budget and direct evidence. Choose the next test or promotion and append a version report. Never promote solely from a smoke or Random win rate.

Prefer three independent training seeds when affordable, report sample counts and distinguish variability over maps from variability over fitted policies. Never infer an effective sample size of 81 independent units from one team episode. See [compute budget](COMPUTE_BUDGET.md).
