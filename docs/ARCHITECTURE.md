# Repository architecture and team workflow

## Ownership

| Owner | Independent work | Deliverable |
|---|---|---|
| Value owner / lead | Develops, trains and evaluates the value notebook on Kaggle. Manages final course submission. | Completed value version, two actors, family JSON and run manifest. |
| Policy owner | Develops, trains and evaluates the policy notebook on Kaggle on their own schedule. | Completed policy version, two actors, family JSON and run manifest. |
| Report owner | Writes the formulation, methods and analysis, prepares figures and records contributions. Checks each claim against evidence as it becomes available. | IEEE report with citations and links to the runs used. |

Each member owns their branch, daily notebook and deliverables. The lead selects and records the B nominee when assembling the course submission. Each member prepares for the individual interview.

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

1. The value and policy owners each use their own private Kaggle copy of the instructor's matching starter. Enable GPU and attach the authorized inputs. Develop, smoke-test and evaluate independently under the [cell policy](../notebooks/submission/README.md).
2. Each algorithm owner syncs their own source cells to Git, runs the protected-cell check, and commits the selected configuration. Push the source branch for reproducibility. PRs integrate changes into main on each owner's schedule. A run can use that owner's branch commit before merge. Preserve that commit so the lead can retrieve it at submission.
3. The report owner works on their own branch and timeline, starting with the problem, methods and table layouts. Cite a result when its saved run is available. Add the cross-family comparison once both sets of results exist.
4. Each person records completed work and evidence in their [daily notebook](../notebooks/daily/template.ipynb). Apply the [publication rule](../AGENTS.md) to report content.

## Formal A run and handoff

Each algorithm owner sets `SMOKE_TEST=False`, packages only their family notebook at their chosen SHA, imports it into their private Kaggle copy and uses **Save Version → Save & Run All**. Verify six evaluated rows, Easy/Hard/total training times and both actors. Record the direct saved version URL, source SHA and model hashes in the [run manifest](../runs/README.md). If a run needs a fix, only that owner updates their source and reruns the affected notebook.

At the A deadline the lead collects the two saved versions, merges the two family JSONs and verifies the four actors. Record each A notebook's own SHA, the exact nominee and the frozen B evaluator's tagged revision in the [submission checklist](SUBMISSION_CHECKLIST.md). This is the integration point for the course. The report owner draws the final comparison from these results. After freeze, B uses the nominated actor and frozen evaluator with the permitted path edits.
