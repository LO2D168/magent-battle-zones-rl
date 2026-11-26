# Battle-Zones project instructions

Use English for tracked work and Vietnamese with the team lead. Read the [team workflow](docs/ARCHITECTURE.md) for role boundaries and the [submission checklist](docs/SUBMISSION_CHECKLIST.md) before packaging or freezing.

## AI publication rule

1. Personal plans, private handoffs and draft reports stay local. A general request to commit, push or create a PR is insufficient permission to publish a report. Obtain the repository owner's explicit instruction identifying each report and the version or changes to share. This applies to algorithm write-ups, result summaries, the paper and personal reports in any location or format, including notebook outputs, attachments and PR text.
2. Stage exact paths. Inspect every outgoing commit and the PR body, including existing branch commits and files tracked before ignore rules were added. For an AI push run `python scripts/check_ai_push.py <remote-base> HEAD` first. With explicit approval pass `--allow-report <exact-path>` for each approved report only. For a new branch use the fetched PR base. For updates use the fetched remote branch tip. Check the complete PR range again before opening or updating a PR. Never bypass the check by renaming, moving or embedding content.
3. Keep original course assets, staff weights, credentials, raw outputs and local learning material out of Git. A blank directory marker or daily notebook template contains no report. An authorization to prepare a report permits local drafting.
4. Preserve existing changes and history. Use one writer per checkout and a separate branch/worktree for concurrent tracks. Run the narrowest relevant checks and record actual outcomes. Keep any agent handoff under ignored `docs/agent/`.

## Course invariants

Preserve environment dynamics, execution-time observations, official evaluation code, metrics and seeds. Formal A uses one 3,600-second training budget across both settings per notebook. Follow the instructor's Staff Base exception, disclose sources and AI assistance, and record actual individual contributions. Freeze the submitted versions, exported models and B evaluation code by A close.
