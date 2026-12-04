# Version edge card

Copy once per comparison. Keep human entries under the owner's authorship. Use an explicit reason for inapplicable fields. A run ID refers to exactly one execution.

## Before any result

| Field | Entry |
|---|---|
| Version ID, type, edge ID and issue | |
| Parent version and parent_run_id | |
| Control configuration(s) and control_run_id(s) | |
| Root or missing-control explanation | |
| Source SHA and notebook section | |
| Observed problem, earlier evidence IDs, theory or source | |
| Papers, specific components used and project adaptations | |
| Owner's stated motivation and contributions, including AI assistance | |
| Owner's 5–10 line prediction, mechanism and falsifier | |
| Codex critique and counterexample | |
| Exact change approved by the owner and held-fixed factors | |
| Local actor, leakage, terminal, mask and export checks | |
| Learner, actual adviser/opponent ID, weights and SHA, G/O/L, reward, architecture, replay, exploration, efficiency | |
| For G: epsilon, advice exposure gate, score scale/temperature, advice weight and uniform floor | |
| Independent environment, model, exploration and opponent seeds | |
| Easy/Hard settings, opponent suite and budget | |
| Primary metric, expected direction, secondary metrics and acceptance rule | |
| Unit, smoke, screening and confirmation gates | |

## After each execution

| Field | Entry |
|---|---|
| Run IDs, source SHA, completed Kaggle version and setting | |
| Unit and smoke outcomes, actual commands and outputs | |
| Planned/actual seconds, environment steps, optimizer updates and replay samples | |
| Matched wall-clock score/AUC and matched-step score/AUC | |
| Per-seed paired differences, uncertainty and held-out opponents | |
| Behavior, systems metrics, failure replay or diagnostic | |
| For G: advised / live exploratory decisions, followed / declined suggestions among informative advised draws, ties, coverage and matched B0 outcome | |
| Log/JSON locations, two actor hashes and JSON hash | |
| Evaluation report and separate improvement report | |

## Owner review

1. Read the logs. Write one observation that matched the prediction, one surprise and one plausible confounder.
2. Explain the problem → mechanism → evidence → limitation → choice in your own words.
3. Record Codex's counterexample, viva question, your answer and any open uncertainty.
4. Record the evidence status, KEEP / MODIFY / DEFER / REJECT_FOR_MAINLINE, the reason, and the next edge or blocker. For quota debt record the missing run budget and condition to resume.
