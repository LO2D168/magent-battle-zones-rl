# Value research versions

Start with [the owner–Codex workflow](../../../docs/VERSION_WORKFLOW.md). The [registry](registry.json) lists each canonical ID, type, historical aliases, parents, controls, change to test, evidence status, run IDs and ticket key. Use one [edge card](edge-card.md) for each comparison, including separate comparisons in a grouped ticket.

The [Value notebook archive](archive/README.md) indexes the selected submission tree and follow-up source.

## Work tree and evidence · 4 December 2026

```text
V0 instructor VDN [executed, partial source provenance]
├─ IQL-0 → IQL-0-F [v2 completed, v1 setup failed]
│  ├─ IQL-0-F-G [v3 completed] → IQL-0-F-GOR [v4 completed]
│  └─ V4 G/O/L [v8 and v9 completed]
│     └─ Action-aware V4 Q17 → V4 Q23 [unit checked]
│        └─ V5a with H8 margin [unit checked, matched Kaggle run pending]
│           └─ VDN-H8 [v11 completed]
│              ├─ VDN-H8-S [v15, v27, v30 H100, v31 HT50Self, v34 H50Self50 evaluated]
│              │  ├─ VDN-H8-S-V7 Twin-Head Individual TD [v16 evaluated]
│              │  ├─ VDN-H8-S-H50 [50% H8 / 50% Random, v39 evaluated]
│              │  ├─ VDN-H8-S-N3-H50Self [3-step team TD, v40 evaluated]
│              │  ├─ VDN-H8-S-Rejoin-H50Self [local recovery and rejoin features, v41 evaluated]
│              │  ├─ VDN-H8-S1 [v36 screened, v37/v38 canceled, branch retired]
│              │  │  └─ VDN-H8-S2 [S1 + V7, unit checked, branch retired]
│              │  └─ VDN-H8-S-PELinear [v42 smoke, v43/v44 canceled, v45/v46 screened]
│              ├─ QMIX-H8 [v17, v28, v32 H100, v33 HT50Self, v35 H50Self50 evaluated]
│              │  ├─ QMIX-H8-V2-PE [shared per-agent context weights]
│              │  │  ├─ H100 v47 vs v32 [screened]
│              │  │  ├─ HT50Self v48 vs v33 [screened]
│              │  │  └─ H50Self50 v49 vs v35 [screened]
│              │  └─ OW-QMIX-H8-V0 [optimistic TD weighting and centralized critic]
│              │     ├─ H100 v50 vs v32 [screened]
│              │     ├─ HT50Self v51 smoke → v52 vs v33 [screened]
│              │     └─ H50Self50 v53 vs v35 [screened]
│              └─ VDN-H8 Survival [three-cell bundle checked, Kaggle run pending]
└─ V1 → V1-S → V7 → V7-V4 [all unit checked, GPU runs pending]

H8 [team actor verified] → tactical advice, opponent and optional teacher
```

The results and matched controls for the December 4 screens are in the [daily notebook](../../daily/2026-12-04-value.ipynb). Kaggle v51 is a smoke run. Screened results use one training seed per setting. The registry records design ancestry, controls and run evidence separately. [Scoring and confirmation](../../../docs/VERSION_WORKFLOW.md#experimental-scoring) · [Registry](registry.json)

| Version or branch | Source | Run evidence |
|---|---|---|
| Shared H8 configuration | [§4](source/cell_09_config.py) | `heuristic_random_2_1` |
| V0 | [Reference manifest](../../../runs/20261127-vdn-v0/manifest.json) | [Evaluation](../../../reports/results/20261127-vdn-v0.md) |
| IQL-0-F | [Cells](source/IQL-0-F) | [v1 failed](../../../runs/20261201-iql0f-v1/manifest.json) · [v2](../../../runs/20261201-iql0f-v2/manifest.json) |
| IQL-0-F-G / GOR | [G cells](source/IQL-0-F-G) · [GOR cells](source/IQL-0-F-GOR) | [v3](../../../runs/20261201-iql0fg-v3/manifest.json) · [v4](../../../runs/20261201-iql0fgor-v4/manifest.json) |
| V1 / V1-S / V7 / V7-V4 | [V1](source/V1) · [V1-S](source/V1-S) · [V7](source/V7) · [V7-V4](source/V7-V4) | Unit checks |
| V4 v8/v9 | [Identical algorithm cells](source/V4-Kaggle-v8-v9) | [v8](../../../runs/20261201-v4-v8/manifest.json) · [v9](../../../runs/20261201-v4-v9/manifest.json) |
| V4 / V5a action-aware Q17 | [V4](source/V4-ActionQ17) · [V5a](source/V5a-ActionQ17) | Unit checks |
| V4 / V5a action-aware Q23 | [V4](source/V4) · [V5a](source/V5a) | Unit checks, shared-bank comparison pending |
| VDN-H8 | [Cells](source/VDN-H8) | [v11](../../../runs/20261201-vdn-h8-v11/manifest.json) |
| VDN-H8-S | [Historical notebook builder](source/VDN-H8-S/build.py) · [Training protocol builder](source/build_h8_only.py) | v15 · [v27](../../../runs/20261202-vdn-h8-s-377126645/manifest.json) · [v30](../../../runs/20261203-vdn-h8-s-h100-v30/manifest.json) · [v31](../../../runs/20261203-vdn-h8-s-ht50self-v31/manifest.json) · [v34](../../../runs/20261203-vdn-h8-s-h50self50-v34/manifest.json) |
| VDN-H8-S-H50 / VDN-H8-S-N3-H50Self | [Notebook and paste-cell builder](source/VDN-H8-S-N3/build.py) | [v39](../../../runs/20261203-vdn-h8-s-h50-377538972/manifest.json) · [v40](../../../runs/20261203-vdn-h8-s-n3-h50self-377539596/manifest.json) |
| VDN-H8-S-Rejoin-H50Self | [Notebook and §5 paste-cell builder](source/VDN-H8-S-Rejoin/build.py) | [v41](../../../runs/20261203-vdn-h8-s-rejoin-h50self-377582574/manifest.json) |
| VDN-H8-S-PELinear | [Notebook and paste-cell builder](source/VDN-H8-S-PELinear/build.py) | [HT50Self v45](../../../runs/20261204-vdn-h8-s-pelinear-ht50self-v45/manifest.json) · [H100 v46](../../../runs/20261204-vdn-h8-s-pelinear-h100-v46/manifest.json) |
| VDN-H8-S1 / VDN-H8-S2 | [Archived algorithm builder](source/VDN-H8-S1-S2/build.py) | Retired by the owner · S1 [v36](../../../runs/20261203-vdn-h8-s1-h50self-377482618/manifest.json) · S2 unit checked |
| QMIX-H8 | [Cells](source/QMIX-H8) · [Training protocol builder](source/build_h8_only.py) | [v28](../../../runs/20261202-qmix-h8-377128338/manifest.json) · [v32](../../../runs/20261203-qmix-h8-h100-v32/manifest.json) · [v33](../../../runs/20261203-qmix-h8-ht50self-v33/manifest.json) · [v35](../../../runs/20261203-qmix-h8-h50self50-v35/manifest.json) |
| QMIX-H8-V2-PE | [Three-cell builder](source/V2-PE/build.py) | [H100 v47](../../../runs/20261204-qmix-h8-v2-pe-h100-v47/manifest.json) · [HT50Self v48](../../../runs/20261204-qmix-h8-v2-pe-ht50self-v48/manifest.json) · [H50Self50 v49](../../../runs/20261204-qmix-h8-v2-pe-h50self50-v49/manifest.json) |
| OW-QMIX-H8-V0 | [H100 builder](source/OW-QMIX-H8-V0/build.py) at `0095b0e`. The mixed runs have their own source hashes. | [H100 v50](../../../runs/20261204-ow-qmix-h8-v0-h100-v50/manifest.json) · [HT50Self smoke v51](../../../runs/20261204-ow-qmix-h8-v0-ht50self-smoke-v51/manifest.json) · [HT50Self v52](../../../runs/20261204-ow-qmix-h8-v0-ht50self-v52/manifest.json) · [H50Self50 v53](../../../runs/20261204-ow-qmix-h8-v0-h50self50-v53/manifest.json) |
| VDN-H8-S-V7 | [Notebook builder](source/VDN-H8-S-V7/build.py) | Kaggle evaluated, evidence local |
| VDN-H8 Survival | [Three-cell builder](source/VDN-H8-Survival/build.py) | Current bundle unit checked · [Historical v1](../../../runs/20261201-vdn-h8-survival-v1/manifest.json) |

Use the value notebook at the recorded Git revision. Replace the algorithm sections specified by each bundle. The historical Survival run attached the v11 output and called `run_h8_matches()` in a separate diagnostic cell. Staff Base is an evaluation opponent. Historical manifests distinguish the Kaggle execution from the Git reproduction with comment formatting removed.

Build VDN-H8-S with `python notebooks/submission/versions/source/VDN-H8-S/build.py`. It writes a complete notebook and both paste cells to `local/versions/VDN-H8-S/kaggle`. Training opponents are Random and the embedded H8 scorer.

Build VDN-H8-S-V7 with `python notebooks/submission/versions/source/VDN-H8-S-V7/build.py`. The two paste cells are in `local/versions/VDN-H8-S-V7/kaggle`. The learner adds an individual Double DQN head and keeps the same opponent selection rule and local inference interface.

Build VDN-H8-Survival with `python notebooks/submission/versions/source/VDN-H8-Survival/build.py`. Each setting initializes a fresh learner after setting its seed and uses the sampler supplied by §4. For Kaggle v29, replace §6 and retain the current configuration. The original Survival source and run manifest describe the historical warm-start setup.

The [archived S1/S2 builder](source/VDN-H8-S1-S2/build.py) reproduces the historical paste cells. S1 combines the Survival action guard and team death penalty. S2 adds the V7 individual TD head. The owner retired both versions after the S1 H50Self comparison and shelved the proposed S2-V7-V4 follow-up.

Build the four VDN-H8-S and QMIX-H8 protocol variants with `python notebooks/submission/versions/source/build_h8_only.py --protocol HT100 --protocol HT50Self`. Each named folder in `local/versions/training-protocols/kaggle` contains §§4–6 and a complete notebook. HT100 uses H8 for every training episode. HT50Self samples H8, live self-play and Random with probabilities 0.50, 0.30 and 0.20. In a self-play episode, Blue greedily uses the current learner on Blue's observations. The original v27 and v28 results provide the per-architecture controls for the 2/3 H8 protocol.

Build `VDN-H8-S-H50Self50` and `QMIX-H8-H50Self50` with `python notebooks/submission/versions/source/build_h8_only.py --protocol H50Self50`. Each uses a 50/50 H8 and live self-play sampler in §4. All other cells match its HT50Self control exactly. Both settings initialize fresh learners. Identify the new protocol in results with `training_opponent_mode=h50self50`.

Build `VDN-H8-S-H50` and `VDN-H8-S-N3-H50Self` with `python notebooks/submission/versions/source/VDN-H8-S-N3/build.py`. The H50 paste cell replaces §4 of v31. The N3 paste cell replaces §6 and adapts Rainbow's multi-step return, equation (2). The complete notebooks use the team's timing harness. [Hessel et al., Rainbow](https://arxiv.org/abs/1710.02298)

Build `VDN-H8-S-Rejoin-H50Self` with `python notebooks/submission/versions/source/VDN-H8-S-Rejoin/build.py`. The paste cell replaces §5 of v31. The five recovery and rejoin features use local observations and feed a learned Q residual. The complete notebook uses the team's timing harness and v31's opponent schedule.

Build `VDN-H8-S-PELinear` with `python notebooks/submission/versions/source/VDN-H8-S-PELinear/build.py`. The builder writes paste cells and notebooks for H2R1, H50, H100, HT50Self, H50Self50 and Random. Only §4 varies across configurations. The training-only weighted sum starts at the original normalized VDN sum, and the exported actor retains its local observation interface.

Build the three ranked QMIX-H8-V2-PE configurations with `python notebooks/submission/versions/source/V2-PE/build.py --protocol H100 --protocol HT50Self --protocol H50Self50`. Each directory under `local/versions/V2-PE/training-configs` contains a notebook and the three paste cells for §§4–6. The variants share §§5–6 and differ only in §4. For the original v28 H8/Random comparison, run the builder without `--protocol` to write the original bundle to `local/versions/V2-PE/kaggle`.

## OW-QMIX research variants

`OW-QMIX-H8-EMA` replaces the periodic target copy in §6 with a lag-matched EMA (`tau = 2/151`) across actor, mixer and centralized critic. `OW-QMIX-H8-DuelingQ` adds a zero-RNG-parity dueling value/advantage head to the actor `AgentQ` in §5 while keeping `CentralQMixCritic` unchanged. `OW-QMIX-H8-ContextMixer` multiplies positive `QMixMixer` `W1` rows by live-mean-normalized pre-action context gates `g_i = 0.5 + sigmoid(z_i)` in §5 and passes current observations to `online.mix` in §6. Build all twelve 25/35-minute packages (fresh `OW-QMIX-H8-V0` controls plus all three descendants across `HT50Self`, `H50Self50`, and `H100`) to `local/versions/OW-QMIX-variants/kaggle` with `python notebooks/submission/versions/source/OW-QMIX-H8-V0/build_variants.py`. Use `--hard-minutes 30` to generate 25/30-minute packages if needed. [Variant builder](source/OW-QMIX-H8-V0/build_variants.py) · [CPU verifier](source/OW-QMIX-H8-V0/verify_variants.py)

## QPLEX research branch

QPLEX-base reuses the QMIX-H8 local actor and trains it with a pooled, positive action-conditioned advantage mixer. Build the H50Self (50% H8, 30% self-play, 20% Random), H50Self50 (50% H8, 50% self-play), and H100 (100% H8) notebooks and §4–6 paste cells with `python notebooks/submission/versions/source/QPLEX-base/build.py`. Each uses 25 minutes for Easy and 35 minutes for Hard by default. The three sets are written to `local/versions/QPLEX-base/kaggle`. [Base builder](source/QPLEX-base/build.py) · [QPLEX paper](https://arxiv.org/abs/2008.01062)

QPLEX-EMA changes the target update in §6. QPLEX-DuelingQ changes the local Q head, and QPLEX-ActionHeads changes the advantage weight head in §5. Build all nine notebooks and paste-cell sets with `python notebooks/submission/versions/source/QPLEX-base/build_variants.py`. Add `--algorithm QPLEX-EMA --hard-minutes 30 --out local/versions/QPLEX-variants/ema-25-30` to build the three 25/30-minute EMA packages in a separate directory. Compare each descendant to Base with the same opponent schedule and budget. [Variant builder](source/QPLEX-base/build_variants.py) · [CPU verifier](source/QPLEX-base/verify_variants.py)

## League reproduction

Use `PYTHONPATH=src python scripts/research/value_league/run_league.py --workdir <local-league-directory> --setting <easy-or-hard>` under Linux or WSL. Prepare the local `roster.json`, inference actors, course starter and environment archive before running. The runner checks the pinned inputs. `check_sides.py` uses the same directory for fresh-environment side controls. The tactical inference and CPU benchmark scripts under `scripts/research/value_tactics/` accept local artifacts as CLI arguments. These are development diagnostics.

## Local research tickets

The registry's two-digit ticket key identifies an editable file in the ignored local tracker. For example, key 01 resolves to `local/value-issues/V-01.md`. Open `local/value-issues/README.md` on the research checkout to browse titles and starting blockers. The final freeze ticket accepts whichever eligible candidate the owner chooses.
