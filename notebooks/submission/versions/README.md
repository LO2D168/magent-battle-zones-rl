# Value research versions

Start with [the owner–Codex workflow](../../../docs/VERSION_WORKFLOW.md). The [registry](registry.json) lists each canonical ID, type, historical aliases, parents, controls, change to test, evidence status, run IDs and ticket key. Use one [edge card](edge-card.md) for each comparison, including separate comparisons in a grouped ticket.

## Work tree and evidence · 1 December 2026

```text
V0 instructor VDN [executed, partial source provenance]
├─ IQL-0 → IQL-0-F [v2 completed, v1 setup failed]
│  ├─ IQL-0-F-G [v3 completed] → IQL-0-F-GOR [v4 completed]
│  └─ V4 G/O/L [v8 and v9 completed]
│     └─ Action-aware V4 Q17 → V4 Q23 [unit checked]
│        └─ V5a with H8 margin [unit checked, matched Kaggle run pending]
│           └─ VDN-H8 [v11 completed]
│              └─ VDN-H8 Survival [unit checked, GPU queued]
└─ V1 → V1-S → V7 → V7-V4 [all unit checked, GPU runs pending]

H8 [team actor verified] → tactical advice, opponent and optional teacher
```

The tree traces the implemented variants. The registry gives the full hypothesis DAG, direct controls and ticket keys. VDN-H8 v11 used its own snapshot pool. Its 120 Staff wins are package-level evidence from one training seed pair. Promotion and freeze require the owner's decision. [Registry](registry.json) · [Daily notebook](../../daily/2026-12-01-value.ipynb) · [Methods](../../../reports/value_based/20261201-value-versions.md) · [Results](../../../reports/results/20261201-value-versions.md)

| Version or branch | Source | Run evidence |
|---|---|---|
| V0 | [Reference manifest](../../../runs/20261127-vdn-v0/manifest.json) | [Evaluation](../../../reports/results/20261127-vdn-v0.md) |
| IQL-0-F | [Cells](source/IQL-0-F) | [v1 failed](../../../runs/20261201-iql0f-v1/manifest.json) · [v2](../../../runs/20261201-iql0f-v2/manifest.json) |
| IQL-0-F-G / GOR | [G cells](source/IQL-0-F-G) · [GOR cells](source/IQL-0-F-GOR) | [v3](../../../runs/20261201-iql0fg-v3/manifest.json) · [v4](../../../runs/20261201-iql0fgor-v4/manifest.json) |
| V1 / V1-S / V7 / V7-V4 | [V1](source/V1) · [V1-S](source/V1-S) · [V7](source/V7) · [V7-V4](source/V7-V4) | Unit checks |
| V4 v8/v9 | [Identical algorithm cells](source/V4-Kaggle-v8-v9) | [v8](../../../runs/20261201-v4-v8/manifest.json) · [v9](../../../runs/20261201-v4-v9/manifest.json) |
| V4 / V5a action-aware Q17 | [V4](source/V4-ActionQ17) · [V5a](source/V5a-ActionQ17) | Unit checks |
| V4 / V5a action-aware Q23 | [V4](source/V4) · [V5a](source/V5a) | Unit checks, shared-bank comparison pending |
| VDN-H8 | [Value notebook](../A_value_based.ipynb) | [v11](../../../runs/20261201-vdn-h8-v11/manifest.json) |
| VDN-H8 Survival | [Cells](source/VDN-H8-Survival) | [Queued v1](../../../runs/20261201-vdn-h8-survival-v1/manifest.json) |

Use the value notebook at the recorded Git revision. To reconstruct a research variant, replace §5 and §6 with the linked cell pair. VDN-H8 Survival also calls `run_h8_matches()` in a final cell after course evaluation and uses the v11 output as input. Staff Base is an evaluation opponent. Historical manifests distinguish the Kaggle execution from the Git reproduction with comment formatting removed.

## Local research tickets

The registry's two-digit ticket key identifies an editable file in the ignored local tracker. For example, key 01 resolves to `local/value-issues/V-01.md`. Open `local/value-issues/README.md` on the research checkout to browse titles and starting blockers. The final freeze ticket accepts whichever eligible candidate the owner chooses.
