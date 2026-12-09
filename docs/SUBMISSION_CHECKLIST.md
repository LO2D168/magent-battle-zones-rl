# Submission and freeze

## A by 8 December 2026, 23:59 ICT

- Each algorithm owner packages and runs their own A notebook from their own source commit. Check the SHA printed by each saved Kaggle version against that owner's manifest. The lead builds B separately with `python scripts/build_notebooks.py --revision <B-source-SHA> --notebook evaluation_B.ipynb`. Attach the course dataset and Staff Base (for §9 evaluation only; never used in training) for A. Configure the authorized original ZIP and starter input for B before freezing. Run A on Kaggle GPU with Save Version → Save & Run All. Record both specific completed version URLs, outputs, dependencies, seeds, Easy/Hard/total training time and all six evaluated rows per family (20/50/50 per opponent).
- Before accepting an A run, check the executed source and training opponent mode. Start from fresh weights and reserve all supplied baselines for evaluation. The submission validator rejects the starter's `mixed` mode.
- Retain four inference actors named `<algo>_easy.pt` and `<algo>_hard.pt`. Copy each family's downloaded `results_A.json` into the local submission folder as `results_A_value_based.json` or `results_A_policy_based.json`. Run `python scripts/collect_results_a.py <submission-dir>` to create one combined `results_A.json`. Place executed A notebooks and the generated B notebook in this folder under their original names.
- Nominate one specific actor with its artifact SHA-256. Archive executed notebook SHA-256 hashes and raw original inputs privately. Freeze B executable content with `battle_rl.freeze.notebook_digest` and confirm the full analysis bundle.
- Create an annotated tag, for example `git tag -a subtask-a-freeze -m "Freeze Subtask A and B evaluation"` at the verified B source commit (pass its full SHA as the tag target). Record the tag, full revision, family-to-algorithm mapping, nominee, all model SHA-256 values, and B digest in a local freeze record. Review actual submission before the deadline.
- Run `python scripts/validate_submission.py A --folder <submission-dir> --freeze <freeze.json> --course ..` after installing the project or setting `PYTHONPATH=src`.

In the freeze record, `tag` and `revision` identify the tagged B evaluator commit. Record the two full Git commit SHAs under `a_revisions.value_based` and `a_revisions.policy_based`. Fetch the owners' commits before validation. Older freeze records without `a_revisions` use the original shared revision. The other keys are `algorithms` (value_based and policy_based), `model_sha256` (filename to digest), `nominated_model` and `b_notebook_digest`. Record the exact `released_baselines` labels after release as a separate verified list in the same local record. The B code digest binds every cell and embedded revision while allowing edits to the two path strings.

## B by 12 December 2026, 23:59 ICT

- Use the frozen B notebook and resolved full analysis source. Edit only actor and baseline paths. Verify the nominee hash and use a baseline directory containing only the verified released collection.
- Run every baseline with the official seed, 50 Hard episodes, nominee red. Save the executed evaluation notebook and `results_B.json`. Run the validator with stage `B` and the same freeze record.
- Confirm the official score and delivery requirements before freeze and after updated instructions if issued. Any variance from the frozen workflow requires instructor guidance.

## Report by 16 December 2026, 23:59 ICT

Build IEEE PDF, verify page limit and links, confirm authors and contributions, include AI disclosure and append run IDs to claims. Verify the actual portal submission receipt for each deliverable.
