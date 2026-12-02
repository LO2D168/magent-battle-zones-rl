# Value research versions

Start with [the owner–Codex workflow](../../../docs/VERSION_WORKFLOW.md). The [registry](registry.json) lists each canonical ID, type, historical aliases, parents, controls, change to test, evidence status, run IDs and ticket key. Use one [edge card](edge-card.md) for each comparison, including separate comparisons in a grouped ticket.

## Work tree and evidence · 2 December 2026

```text
V0 instructor VDN [executed, partial source provenance]
├─ IQL-0 → IQL-0-F [v2 completed, v1 setup failed]
│  ├─ IQL-0-F-G [v3 completed] → IQL-0-F-GOR [v4 completed]
│  └─ V4 G/O/L [v8 and v9 completed]
│     └─ Action-aware V4 Q17 → V4 Q23 [unit checked]
│        └─ V5a with H8 margin [unit checked, matched Kaggle run pending]
│           └─ VDN-H8 [v11 completed; unified 2/3 H8 + 1/3 Random §4]
│              ├─ VDN-H8 Survival [three-cell bundle, warm start from v11]
│              ├─ VDN-H8-S (V15) [active in A_value_based.ipynb; unified 2/3 H8 + 1/3 Random §4]
│              │  └─ VDN-H8-S-V7 (V16) [twin-head personal TD; unified 2/3 H8 + 1/3 Random §4]
│              └─ QMIX-H8 (V17) [monotone QMIX mixer; unified 2/3 H8 + 1/3 Random §4]
└─ V1 → V1-S → V7 → V7-V4 [all unit checked, GPU runs pending]

H8 [Kaggle TorchScript actor lo2dcoder/heuristic/PyTorch/default/1] → tactical advice, opponent and optional teacher
```

The tree traces the implemented variants. The registry gives the full hypothesis DAG, direct controls and ticket keys. H8 variants load the Kaggle-uploaded TorchScript H8 policy (`heuristic_policy.pt`, SHA-256 verified) in §4. Promotion and freeze require the owner's decision. [Registry](registry.json) · [2 December daily notebook](../../daily/2026-12-02-value.ipynb) · [1 December methods](../../../reports/value_based/20261201-value-versions.md) · [1 December results](../../../reports/results/20261201-value-versions.md)

| Version or branch | Source | Run evidence |
|---|---|---|
| Shared §4 Kaggle H8 config | [cell_09_config.py](source/cell_09_config.py) | 2/3 Kaggle H8 + 1/3 Random (`heuristic_random_2_1`) |
| V0 | [Reference manifest](../../../runs/20261127-vdn-v0/manifest.json) | [Evaluation](../../../reports/results/20261127-vdn-v0.md) |
| IQL-0-F | [Cells](source/IQL-0-F) | [v1 failed](../../../runs/20261201-iql0f-v1/manifest.json) · [v2](../../../runs/20261201-iql0f-v2/manifest.json) |
| IQL-0-F-G / GOR | [G cells](source/IQL-0-F-G) · [GOR cells](source/IQL-0-F-GOR) | [v3](../../../runs/20261201-iql0fg-v3/manifest.json) · [v4](../../../runs/20261201-iql0fgor-v4/manifest.json) |
| V1 / V1-S / V7 / V7-V4 | [V1](source/V1) · [V1-S](source/V1-S) · [V7](source/V7) · [V7-V4](source/V7-V4) | Unit checks |
| V4 v8/v9 | [Identical algorithm cells](source/V4-Kaggle-v8-v9) | [v8](../../../runs/20261201-v4-v8/manifest.json) · [v9](../../../runs/20261201-v4-v9/manifest.json) |
| V4 / V5a action-aware Q17 | [V4](source/V4-ActionQ17) · [V5a](source/V5a-ActionQ17) | Unit checks |
| V4 / V5a action-aware Q23 | [V4](source/V4) · [V5a](source/V5a) | Unit checks, shared-bank comparison pending |
| VDN-H8 | [Cells](source/VDN-H8) | [v11](../../../runs/20261201-vdn-h8-v11/manifest.json) |
| VDN-H8 Survival | [Three-cell builder](source/VDN-H8-Survival/build.py) | [Historical v1](../../../runs/20261201-vdn-h8-survival-v1/manifest.json) |
| VDN-H8-S (V15) | [Cells](source/VDN-H8-S) · [Value notebook](../A_value_based.ipynb) | Active template (2/3 Kaggle H8 + 1/3 Random) |
| VDN-H8-S-V7 (V16) | [Cells](source/VDN-H8-S-V7) | Twin-head VDN-S (2/3 Kaggle H8 + 1/3 Random) |
| QMIX-H8 (V17) | [Cells](source/QMIX-H8) | Monotone QMIX mixer (2/3 Kaggle H8 + 1/3 Random) |

Use the value notebook at the recorded Git revision and attach Kaggle model `lo2dcoder/heuristic/PyTorch/default/1`. To reconstruct a research variant, replace **§4, §5 and §6** (`cells 9, 11, 13`) using the variant's `cell_09_config.py` (or the shared [source/cell_09_config.py](source/cell_09_config.py)), `cell_11_network.py`, and `cell_13_learning.py`. Non-H8 variants (`IQL-0-F`, `V1`, `V1-S`, `V7`, `V7-V4`) replace §5 and §6 with `TRAIN_OPPONENT_MODE = 'random'` in §4. Staff Base is used for evaluation. Historical manifests distinguish the Kaggle execution from the Git reproduction with comment formatting removed.

- **Survival bundle.** Run `python notebooks/submission/versions/source/VDN-H8-Survival/build.py`. The three generated cells and notebook go to `local/versions/VDN-H8-Survival/kaggle`. Attach the two pinned VDN-H8 v11 learner state files for the warm start. Training uses the shared H8/Random sampler. Use `run_h8_matches()` after official evaluation to compare the parent, guard-only and fine-tuned actors.
- **H8-only trials.** Run `python notebooks/submission/versions/source/build_h8_only.py`. Both notebooks and a shared §4 go to `local/versions/h8-only/kaggle`. Paste that §4 into the corresponding VDN-H8-S or QMIX-H8 copy to train against H8 in every episode with the existing learner and evaluator.

## Local research tickets

The registry's two-digit ticket key identifies an editable file in the ignored local tracker. For example, key 01 resolves to `local/value-issues/V-01.md`. Open `local/value-issues/README.md` on the research checkout to browse titles and starting blockers. The final freeze ticket accepts whichever eligible candidate the owner chooses.
