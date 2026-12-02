# Repository architecture and team workflow

## Ownership

| Owner | Independent work | Deliverable |
|---|---|---|
| Value owner / lead | Develops, trains and evaluates the value notebook on Kaggle. Assembles the course submissions and checks receipts. | Completed value version, two actors, family JSON and run manifest. |
| Policy owner | Develops, trains and evaluates the policy notebook on Kaggle. Owns the policy source, runs and export checks. | Completed policy version, two actors, family JSON and run manifest. |
| Report owner | Writes the formulation, methods and analysis, prepares figures and records individual contributions and AI use. Checks each claim against evidence as it becomes available. | IEEE report with citations and links to the runs used. |

Each member owns their branch, daily notebook and schedule. Each algorithm owner can train and finish their Kaggle version from their own Git commit. Family outputs come together for final comparison and course submission.

## Where work lives

| Location | Contents and publication |
|---|---|
| `notebooks/submission/` | Editable VDN and MAPPO notebooks and the B evaluation template. Git commits version the code. Each formal Kaggle run also has its own saved version link. |
| `src/battle_rl/`, `scripts/`, `tests/` | Shared environment checks, evaluation, notebook packaging, aggregation and freeze validation. Algorithm changes start in the relevant family notebook. |
| `notebooks/daily/` | One short notebook per person and day with completed work, commit/run reference, observations and next handoff. Keep outputs clear and private drafts in `local/`. |
| `runs/<run-id>/manifest.json` | Evidence index. Connects one run to code, seeds, time, Kaggle version and model hashes. |
| `models/{value_based,policy_based}/<run-id>/` | Downloaded team TorchScript actors for evaluation. Share via the saved private Kaggle output and checksum. The local weights stay ignored by default. |
| `reports/value_based/`, `reports/policy_based/` | Approved method write-ups. Use version or run ID in filenames. |
| `reports/results/` | Approved measured comparisons and result files. Keep the two raw A downloads in separate run folders before combining. |
| `report/` | Report owner's approved IEEE source or final PDF. Author drafts and analysis remain local until the lead identifies what to share. |
| `local/`, `docs/agent/`, `notebooks/generated/` | Ignored personal preparation, handoffs and generated notebooks. |

## Daily development on Kaggle

For value-track design, edge selection, implementation, comparison and interpretation, use the [version workflow](VERSION_WORKFLOW.md). It governs the research steps within the family owner's Kaggle and handoff process below.

1. **Start a scoped branch.** Use `value/<change>`, `policy/<change>` or `report/<change>` from current `main`. State the change and the check you intend to run. Keep personal plans in `local/`. Use separate checkouts when working concurrently on the same machine.
2. **Establish a baseline on Kaggle.** Each algorithm owner uses their own private copy of the matching instructor starter, enables GPU and attaches the authorized inputs. Smoke-test and reload the Easy and Hard actors. Record the baseline Git commit and Kaggle version for comparisons. When testing one change, hold seeds, map set, opponents and budget fixed. Follow the [cell policy](../notebooks/submission/README.md).
3. **Version the source.** Sync your changed Kaggle cells into your Git template, run the protected-cell check and commit the selected configuration. Keep the source commit reachable in the team repo. Open a scoped PR when ready to integrate, with the change, commit and actual verification. You can run your own commit before merge. Inspect the diff and PR text for private material. Apply the [publication rule](../AGENTS.md) before an AI includes any report.
4. **Keep a daily record.** Note completed work, commit or run references, checks and any handoff in your [daily notebook](../notebooks/daily/template.ipynb). The report owner can draft the problem, methods and table layouts in parallel and add results as completed runs become available.

## Formal A run and handoff

Each algorithm owner sets `SMOKE_TEST=False`, packages their family notebook at their chosen SHA, imports it into their private Kaggle copy and uses **Save Version → Save & Run All**. Verify all six evaluated rows, both actors and the Easy/Hard/total training times. Each notebook has 3,600 seconds total training for Easy and Hard. If a run needs a fix, the affected owner updates their source and reruns that notebook.

As soon as a run is ready, the owner hands over its completed version URL, source SHA, two model hashes and family JSON. Link the [run manifest](../runs/README.md) in the daily notebook and keep the two `results_A.json` downloads in their respective run folders. The report owner traces table rows to these outputs, checks that comparisons use matching evaluation settings and asks the relevant owner about discrepancies. Corrections travel through the affected run and its evidence.

## Course milestones

| Deadline in Vietnam, 23:59 | What to finish |
|---|---|
| 8 Dec 2026 · A and freeze | The lead collects the two saved versions and their individual SHAs, verifies four actors and combines the family JSONs. The lead records the exact B nominee and its hash and freezes B at the evaluator's tagged commit. |
| 12 Dec 2026 · B | The lead uses the nominated actor and frozen evaluator with the two permitted path edits. Submit the executed evaluation, `results_B.json` and full analysis source. |
| 16 Dec 2026 · Report | The report owner reconciles the final tables, credits actual contributions and delivers the IEEE PDF. Each member prepares for the individual interview. |

The lead checks the submission receipt for each milestone. Use the [submission checklist](SUBMISSION_CHECKLIST.md) for filenames, validation commands and freeze details.
