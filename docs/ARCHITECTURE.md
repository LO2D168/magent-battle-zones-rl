# Repository architecture and team workflow

## Ownership

| Role | Owns | Handoff and review |
|---|---|---|
| Value owner / repo lead | VDN notebook, value experiments, Git integration and submission receipts | Sends value evidence to the writer. Reviews policy PRs and reconciles the two A submissions. |
| Policy owner | MAPPO notebook, policy experiments and exported actors | Sends policy evidence to the writer. Reviews value PRs, checks actor reload and independently reproduces an evaluation. |
| Report owner | Evidence tables, figures, Easy/Hard and transfer analysis, IEEE paper and contribution ledger | Traces each reported number to a run and saved Kaggle version. Asks both algorithm owners to verify method descriptions and results. |

All three review the nominee and its evidence. The lead records the exact filename and checksum. Each member prepares to explain both algorithms and the experimental protocol in the individual interview.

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

## A working day

1. **Open a small branch.** Use `value/<change>`, `policy/<change>` or `report/<change>` from current main. State the change and intended check. Algorithm owners can work concurrently in separate checkouts. Keep private hypotheses in local notes.
2. **Establish the reference on Kaggle.** Each algorithm owner opens their instructor-linked starter, uses Copy & Edit to create the team's copy and enables a GPU. Use that family copy for smoke training, experiments and the final run. Follow the [section map and upload steps](../notebooks/submission/README.md), attach the course data and Staff Base, and reload both Easy and Hard exports. Identify the baseline by Git commit and Kaggle version. For a development comparison, change one factor and hold seeds, map set, opponent and budget fixed. Keep smoke scores labelled.
3. **Review and run.** Ask the other algorithm owner to review code and protocol. Commit the version to run. Build the notebooks from that commit, enable a Kaggle GPU and use Save Version → Save & Run All for the selected full run. The writer checks that each required case has metrics and both training phase times are recorded.
4. **Hand off evidence.** Each algorithm owner downloads the two inference actors and family JSON, records their source and SHA-256, and links the manifest in the daily notebook. The writer checks a sample result against the source row, compares both methods at equal evaluation settings, and returns discrepancies to the owner before citing a number.
5. **Merge and publish.** Open a scoped PR with the source revision, exact verification and reviewer. The lead reviews the file list. For reports, the lead names the specific file/version AI may publish. Stage that file alone if ignored. Use a PR description with links to authorized evidence. Keep private text and plots out of commits and the PR description.
6. **Close a milestone.** The lead combines two A results, confirms the nominee with the team and records the A freeze. At B release, use the frozen evaluator and nominee. The writer reconciles the final tables, credits each actual contribution and obtains technical sign-off from both owners. [Submission checklist](SUBMISSION_CHECKLIST.md)

A Git PR reviews team work. The course submission is complete when the lead checks the saved Kaggle version, required files and the course submission receipt.
