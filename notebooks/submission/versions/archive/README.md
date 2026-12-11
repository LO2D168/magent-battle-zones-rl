# Submission Notebook Archive

This archive preserves the full source notebooks used in the final paper for both tracks.
See the [notebook guide](../../README.md) for setup and Kaggle inputs, [reproducible Value builders](../source) for the editable Value cells, and [A\_value\_based.ipynb](../../A_value_based.ipynb) / [A\_policy\_based.ipynb](../../A_policy_based.ipynb) for the main submission entry points.

---

## 1. Value-Based Track (`25m-34m/`)

The 10 canonical Value-Based milestones (`01`–`10`) are archived in [`25m-34m/`](25m-34m) using a `25/34`-minute Easy/Hard budget (baselines `01`–`03` reflect the initial `25/30`-minute setup, and `04`–`10` use `H50Self50`: 50% CPU `H8` + 50% live self-play).

```text
01 IQL-0-F
└── 02 V4 (v8)
    └── 03 VDN-H8 (v11)
        ├── 04 VDN-H8-S (v34)
        └── 05 QMIX-H8 (v35)
            ├── 06 QMIX-H8-V2-PE (v49)
            └── 07 QPLEX-base (v59)
                ├── 08 QPLEX-EMA (v69)
                ├── 09 QPLEX-ActionHeads (v76)
                └── 10 QPLEX-DuelingQ (v71, selected)
```

| Milestone | Official Notebook (`25m-34m/`) | Core Change & Role |
| --- | --- | --- |
| `01` `IQL-0-F` | [01\_IQL-0-F\_25m\_34m.ipynb](25m-34m/01_IQL-0-F_25m_34m.ipynb) | Individual DDQN + `LocalFeatures`, Random-only |
| `02` `V4` | [02\_V4-v08-v09\_25m\_34m.ipynb](25m-34m/02_V4-v08-v09_25m_34m.ipynb) | Individual DDQN + `H8` exploration prior (`24.26` Hard) |
| `03` `VDN-H8` | [03\_VDN-H8-v11\_25m\_34m.ipynb](25m-34m/03_VDN-H8-v11_25m_34m.ipynb) | Team TD (`sum/81`) + `Q23` + risk head + `H8` margin (`93.98` Hard) |
| `04` `VDN-H8-S` | [04\_VDN-H8-S-H50Self50-v34\_25m\_34m.ipynb](25m-34m/04_VDN-H8-S-H50Self50-v34_25m_34m.ipynb) | + Global state baseline `b(s,c)` on `H50Self50` |
| `05` `QMIX-H8` | [05\_QMIX-H8-H50Self50-v35\_25m\_34m.ipynb](25m-34m/05_QMIX-H8-H50Self50-v35_25m_34m.ipynb) | Slot-indexed monotonic `softplus` mixer (`W1`, `W2`) |
| `06` `QMIX-H8-V2-PE` | [06\_QMIX-H8-V2-PE-H50Self50-v49\_25m\_34m.ipynb](25m-34m/06_QMIX-H8-V2-PE-H50Self50-v49_25m_34m.ipynb) | Permutation-equivariant (`Deep Sets`) mixer rows |
| `07` `QPLEX-base` | [07\_QPLEX-base-H50Self50-v59\_25m\_34m.ipynb](25m-34m/07_QPLEX-base-H50Self50-v59_25m_34m.ipynb) | Duplex dueling advantage mixer (full IGM) |
| `08` `QPLEX-EMA` | [08\_QPLEX-EMA-H50Self50-v69\_25m\_34m.ipynb](25m-34m/08_QPLEX-EMA-H50Self50-v69_25m_34m.ipynb) | Per-update Polyak EMA target (`tau = 2/151`) |
| `09` `QPLEX-ActionHeads` | [09\_QPLEX-ActionHeads-H50Self50-v76\_25m\_34m.ipynb](25m-34m/09_QPLEX-ActionHeads-H50Self50-v76_25m_34m.ipynb) | 4 action-dependent `lambda_i` heads with state softmax gate |
| **`10` `QPLEX-DuelingQ`** | [**10\_QPLEX-DuelingQ-H50Self50-v71\_25m\_34m.ipynb**](25m-34m/10_QPLEX-DuelingQ-H50Self50-v71_25m_34m.ipynb) | **Selected Value baseline:** +129-param local dueling head · [A\_value\_based.ipynb](../../A_value_based.ipynb) · [Kaggle final run](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68/notebook?scriptVersionId=381018027) |

*(Note: 20 post-hoc `25/35m` sensitivity ablations `v4`–`v27` branched from `QPLEX-DuelingQ` are also documented in Appendix B / Table VII of the paper.)*

---

## 2. Policy-Based Track (`policy/`)

All 13 Policy-Based versions (`V0`–`V3.0`) archived from local training runs are stored with outputs stripped in [`policy/`](policy). Only the final selected version attaches its Kaggle link alongside [A\_policy\_based.ipynb](../../A_policy_based.ipynb).

```text
V0 (Baseline)
└── V1 Pilot
    └── V1.1 Pilot
        ├── V1.1 Long (55m, no anchor regression)
        └── V1.2 Hist
            └── V2.0 (Tensor Action Masking)
                └── V2.1 (Raw H8)
                    └── V2.2 (Noisy-H8 + step cost)
                        └── V2.3 (Easy Zone-Channel Dropout)
                            ├── V2.4 (PFSP pool=64)
                            └── V2.5 (25m Hard, mixed Guard)
                                └── V2.6 (Combat-Only Guard, peak Transfer)
                                    └── MASPO V3.0 (SPO, final Policy submission)
```

| Version | Archived Notebook (`policy/`) | Core Change & Result (`E->E` / `H->H` / `E->H` vs. Staff Base) |
| --- | --- | --- |
| `01` `MAPPO V0` | [01\_MAPPO-V0\_baseline.ipynb](policy/01_MAPPO-V0_baseline.ipynb) | Instructor starter, Random-only, no `ValueNorm` (`15.7` / `46.6` / `10.4`) |
| `02` `MAPPO V1 Pilot` | [02\_MAPPO-V1\_pilot.ipynb](policy/02_MAPPO-V1_pilot.ipynb) | Early self-play (`it=24`) + clump penalty (`0.4` / `4.1` / `0.9`) |
| `03` `MAPPO V1.1 Pilot` | [03\_MAPPO-V1.1\_pilot.ipynb](policy/03_MAPPO-V1.1_pilot.ipynb) | Competence Gate + Team Spirit `0.20` + `ExportActor(2.5)` (`91.5` / `90.6` / `77.2`) |
| `04` `MAPPO V1.1 Long` | [04\_MAPPO-V1.1\_long.ipynb](policy/04_MAPPO-V1.1_long.ipynb) | 55m budget + sliding `pool.pop(1)` (`3.3` / `10.3` / `3.6`) |
| `05` `MAPPO V1.2 Hist` | [05\_MAPPO-V1.2\_hist.ipynb](policy/05_MAPPO-V1.2_hist.ipynb) | Unpruned snapshot pool (`max=64`) (`6.2` / `85.5` / `7.4`) |
| `06` `MAPPO V2.0` | [06\_MAPPO-V2.0\_masking.ipynb](policy/06_MAPPO-V2.0_masking.ipynb) | Tensor Invalid Action Masking in `MAPPOActor.forward()` (`87.8` / `93.4` / `60.1`) |
| `07` `MAPPO V2.1` | [07\_MAPPO-V2.1\_h8-raw.ipynb](policy/07_MAPPO-V2.1_h8-raw.ipynb) | Pure `H8` opponent + `step_reward=0` (`72.9` / `93.7` / `65.6`) |
| `08` `MAPPO V2.2` | [08\_MAPPO-V2.2\_noisy-h8.ipynb](policy/08_MAPPO-V2.2_noisy-h8.ipynb) | `Noisy-H8` (`eps: 0.30->0.15`) + `-0.005` step cost (`88.5` / `94.4` / `56.1`) |
| `09` `MAPPO V2.3` | [09\_MAPPO-V2.3\_dropout.ipynb](policy/09_MAPPO-V2.3_dropout.ipynb) | Easy-only Zone-Channel Dropout (`p=0.50`) (`95.3` / `92.9` / `75.3`) |
| `10` `MAPPO V2.4` | [10\_MAPPO-V2.4\_pfsp.ipynb](policy/10_MAPPO-V2.4_pfsp.ipynb) | PFSP on `max_pool=64` (`91.8` / `86.1` / `48.5`) |
| `11` `MAPPO V2.5` | [11\_MAPPO-V2.5\_25m-hard.ipynb](policy/11_MAPPO-V2.5_25m-hard.ipynb) | `V2.3` + `25m` Hard + mixed Guard (`92.9` / `81.4` / `81.5`) |
| **`12` `MAPPO V2.6`** | [12\_MAPPO-V2.6\_combat-guard.ipynb](policy/12_MAPPO-V2.6_combat-guard.ipynb) | Combat-Only Guard (`12m/22m`), **peak Transfer** (`95.96` / `92.30` / **`96.03`**) |
| **`13` `MASPO V3.0`** | [**13\_MASPO-V3.0\_spo.ipynb**](policy/13_MASPO-V3.0_spo.ipynb) | **Final Policy submission** (`PPO-Clip` $\to$ `SPO`, `93.57` / **`94.93`** / `90.15`) · [A\_policy\_based.ipynb](../../A_policy_based.ipynb) · [Kaggle final run](https://www.kaggle.com/code/vanducdo/policy-based-baseline) |
