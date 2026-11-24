# Submission and freeze

## A by 8 December 2026, 23:59 ICT

- Build the two A notebooks and B evaluator from one committed revision, with a pinned authorized course attachment. Run both A notebooks top to bottom on Kaggle GPU, retaining outputs, dependency versions, seeds, timing and all expected rows (20/50/50 per opponent).
- Retain two actors per family, named `<algo>_easy.pt` and `<algo>_hard.pt`. Merge notebook JSON outputs with `python scripts/collect_results_a.py <submission-dir>` and confirm the official schema.
- Nominate one specific actor with its artifact SHA-256. Archive executed notebook SHA-256 hashes and raw original inputs privately. Freeze B executable content with `battle_rl.freeze.notebook_digest` and confirm the full analysis bundle.
- Create an annotated tag, for example `git tag -a subtask-a-freeze -m "Freeze Subtask A and B evaluation"` only after producing the verified submission revision. Record the tag, full revision, family-to-algorithm mapping, nominee, all model SHA-256 values, and B digest in a local freeze record. Review actual submission before the deadline.
- Run `python scripts/validate_submission.py A --folder <submission-dir> --freeze <freeze.json> --course ..` after installing the project or setting `PYTHONPATH=src`.

The freeze record keys are `tag`, `revision`, `algorithms` (value_based and policy_based), `model_sha256` (filename to digest), `nominated_model` and `b_notebook_digest`. Record the exact `released_baselines` labels after release as a separate verified list in the same local record. The B code digest binds every cell and embedded revision while allowing edits to the two path strings.

## B by 12 December 2026, 23:59 ICT

- Use the frozen B notebook and resolved full analysis source. Edit only actor and baseline paths. Verify the nominee hash and use a baseline directory containing only the verified released collection.
- Run every baseline with the official seed, 50 Hard episodes, nominee red. Save the executed evaluation notebook and `results_B.json`. Run the validator with stage `B` and the same freeze record.
- Confirm the official score and delivery requirements before freeze and after updated instructions if issued. Any variance from the frozen workflow requires instructor guidance.

## Report by 16 December 2026, 23:59 ICT

Build IEEE PDF, verify page limit and links, confirm authors and contributions, include AI disclosure and append run IDs to claims. Verify the actual portal submission receipt for each deliverable.
