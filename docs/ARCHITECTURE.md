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

## Daily development on Kaggle

1. **Start from the matching instructor notebook.** The value owner uses the VDN starter and the policy owner uses MAPPO. Each creates one private team copy with **Copy & Edit** and keeps using it. Enable GPU and attach the course dataset and Staff Base. Follow the [cell map](../notebooks/submission/README.md) for the sections each owner may edit.
2. **Test one change in the family copy.** Use §4 for configuration and §§5–6 for learning changes. Run smoke training on Kaggle and reload both Easy and Hard exports. For a comparison keep seeds, map set, opponent and budget fixed. Record the run as development evidence. The report owner can use this time to prepare table layouts and trace existing evidence.
3. **Bring the source back for review.** On a branch from current main, transfer the changed cells to the matching Git template. Inspect the diff for Kaggle outputs, generated revision cells and private notes. Run the protected-cell test, then push a scoped PR naming the family, sections changed and smoke outcome. The other algorithm owner reviews the change. The lead merges after review and CI. Both owners pull main before starting the next change.
4. **Record the daily handoff.** Each member updates their [daily notebook](../notebooks/daily/template.ipynb) with completed work, commit or run references, and the next person's action. The report owner links preliminary figures to their development runs. Apply the [publication rule](../AGENTS.md) before including report content in a push or PR.

## Formal A run and handoff

| When | Owner | Action and completion evidence |
|---|---|---|
| Both family PRs have merged | Lead | Check both templates have `SMOKE_TEST=False` and B's evaluator is ready. Pull main, record its full commit SHA and build all three notebooks once from that SHA. Give each owner their generated A file and the same SHA; retain the generated B file for freeze. |
| The files are ready | Value and policy owners, in parallel | Import the matching file into the existing team Kaggle copy. Confirm the accelerator, attached inputs and printed revision. Use **Save Version → Save & Run All**. Record the direct link to the successful version, Easy/Hard/total training times, and all six official evaluation rows. Each notebook has 3,600 seconds total training for Easy and Hard. |
| Each run finishes | Respective algorithm owner | Download the Easy/Hard inference actors and the family JSON from that version. Record filenames, SHA-256 and version URL in the [run manifest](../runs/README.md). Keep the two identically named JSON downloads separate. |
| Both handoffs arrive | Report owner and lead | The report owner checks the rows against the saved outputs and uses the validated evidence for curves, comparison and transfer analysis. The lead combines the JSONs, verifies four actors, records the agreed B nominee and completes the [freeze and submission checklist](SUBMISSION_CHECKLIST.md). |

If a run fails because an input or accelerator was missing, correct the Kaggle setup and retry the same packaged source. If the source must change, review and merge the fix, select the new common SHA, rebuild and use matching versions for submission. Keep failed or superseded runs labelled in the handoff.

After the A freeze, use the frozen B evaluator and nominated actor with only the permitted path edits. The lead checks the submission receipts. Both algorithm owners verify the technical claims in the report before the report owner finalizes the IEEE paper.
