# Battle-Zones project instructions

Use English for tracked work and Vietnamese with the team lead. Read the [team workflow](docs/ARCHITECTURE.md) for role boundaries and the [submission checklist](docs/SUBMISSION_CHECKLIST.md) before packaging or freezing.

For a value version, comparison, issue, Kaggle evidence update or decision on the next edge, follow the [version workflow](docs/VERSION_WORKFLOW.md). Keep value research tickets in the ignored local tracker. Ask for the lead's prediction before offering yours, obtain their exact-edge decision before implementation, and let them interpret logs before your critique and viva. Ask the lead to resolve design conflicts. Record new algorithm ideas as designs and link measured claims to actual runs.

Name every new training version `<algorithm>-<training-configuration>`, for example `VDN-H8-H100`. Make training-configuration changes only in §4 **Experiment Configuration**. Train each run and setting from scratch with freshly initialized learner weights. Check the [training version gate](docs/VERSION_WORKFLOW.md#training-version-gate) before packaging or launching.

For experimental evaluation or ranking, apply the [assignment metric and scoring rules](docs/VERSION_WORKFLOW.md#experimental-scoring).

Cite papers that inform a version in its edge card and development report. Follow the [source attribution workflow](docs/VERSION_WORKFLOW.md#source-attribution).

## AI publication rule

1. Personal plans, private handoffs and draft reports stay local. A general request to commit, push or create a PR is insufficient permission to publish a report. Obtain the repository owner's explicit instruction identifying each report and the version or changes to share. This applies to algorithm write-ups, result summaries, the paper and personal reports in any location or format, including notebook outputs, attachments and PR text.
2. Stage exact paths. Inspect every outgoing commit and the PR body, including existing branch commits and files tracked before ignore rules were added. For an AI push run `python scripts/check_ai_push.py <remote-base> HEAD` first. With explicit approval pass `--allow-report <exact-path>` for each approved report only. For a new branch use the fetched PR base. For updates use the fetched remote branch tip. Check the complete PR range again before opening or updating a PR. Never bypass the check by renaming, moving or embedding content.
3. Keep original course assets, staff weights, credentials, raw outputs and local learning material out of Git. A blank directory marker or daily notebook template contains no report. An authorization to prepare a report permits local drafting.
4. Preserve existing changes and history. Use one writer per checkout and a separate branch/worktree for concurrent tracks. Run the narrowest relevant checks and record actual outcomes. Keep any agent handoff under ignored `docs/agent/`.

## Course invariants

Work on the assigned track independently. Each algorithm owner chooses their own source commit, Kaggle version and run schedule. The report owner writes and analyzes available evidence independently. Another member's PR, review, training run or sign-off is not a prerequisite for starting or completing a track. Aggregate family artifacts at submission.

Before editing, reviewing or running either A notebook, use the [Kaggle section map and role policy](notebooks/submission/README.md). Identify the family, section and intended change in the PR. Use the corresponding team copy of the instructor's notebook on Kaggle GPU for all training, including smoke training. Use the checkout for source review, packaging, unit tests and inspection of downloaded artifacts.

Implement learning changes in §§4–6. Preserve the course evaluation and export contracts throughout the notebook, including helpers, callers and any added cells. Keep diagnostics separate from official results. Run `python -m unittest discover -s tests -p test_kaggle_cells.py -v` before packaging. If the instructor updates a starter, compare its published version and document the changed contract before updating the pinned checks. A successful test or build establishes no Kaggle run or score. Record a completed version URL and its outputs before marking training complete.

Use all course-provided baselines, including Staff Base, exclusively for evaluation. Exclude them from training, including weight initialization and training opponent pools, per the instructor's clarification.

Preserve environment dynamics, execution-time observations, official evaluation code, metrics and seeds. Formal A uses one 3,600-second training budget across both settings per notebook. Disclose sources and AI assistance, and record actual individual contributions. Freeze the submitted versions, exported models and B evaluation code by A close.
