# Algorithm development evidence

One report per actual version, with semantic-style versions. Major changes redesign the method, minor changes alter model or learning behavior, and patches fix a bounded issue. Keep historical reports and append corrections.

Valid statuses: PROPOSED, IMPLEMENTED, SMOKE_TESTED, EXPERIMENTED, VALIDATED, CHAMPION, REJECTED. Promote to validated or champion only against recorded comparable evidence. One version can have many run IDs.

Use [version template](VERSION_TEMPLATE.md), [version index](VERSION_INDEX.md), [leaderboard](LEADERBOARD.md), [champions](CHAMPIONS.md), [failed experiments](FAILED_EXPERIMENTS.md) and [backlog](IMPROVEMENT_BACKLOG.md).

From the checkout set `PYTHONPATH=src` and run `python scripts/research_evidence.py --out algorithm_reports/LEADERBOARD.md`. Optionally pass `--run RUN-ID --report algorithm_reports/path/version.md` for a brief on selected evidence. Keep exported briefs inside the authorized team workspace.
