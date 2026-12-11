# Submission Notebook & Version Archive

This archive indexes the official notebooks, Git revisions, and run manifests referenced in the team technical report across both tracks:
- **Main entry-point notebooks:** [A\_value\_based.ipynb](../../A_value_based.ipynb) · [A\_policy\_based.ipynb](../../A_policy_based.ipynb)
- **Workflow & Kaggle setup:** [notebook guide](../../README.md) · [reproducible Value builders](../source) · [H8 heuristic source](../../../../opponents/heuristic/heuristic_bot.py)

---

## 1. Value-Based Track (10 Paper Milestones — `25m-34m/`)

In the final paper, the canonical Value-Based ladder spans milestones **`01`–`10`** under `H50Self50` (50% compiled CPU `H8` + 50% live greedy self-play; early baselines `01`–`03` reflect `25/30m` budgets, while matched controls `04`–`10` run under the `25/34m` allocation in [`25m-34m/`](25m-34m)). The standalone `H8` TorchScript artifact (`heuristic_policy.pt`, SHA-256 `f0a72798...`) is hosted on Kaggle under `lo2dcoder/heuristic/PyTorch/default/1` and archived in [opponents/heuristic/](../../../../opponents/heuristic).

```text
VDN V0 (course starter)
├── 01 IQL-NoH8 (v2)
│   └── 02 IQL-H8-Prior (v8)
└── 03 VDN-H8 (v11)
    └── 04 VDN-StateBase (V103)
        └── 05 QMIX-Mono (V102)
            └── 06 QMIX-PE (V101)
                └── 07 QPLEX-Base (V100)
                    ├── 08 QPLEX-EMA (V99)
                    ├── 09 QPLEX-ActHeads (V98)
                    └── 10 QPLEX-DuelingQ (V97 / v71, selected)
```

| Milestone | Paper Run (Budget) | Official Notebook (`25m-34m/`) | Historical Design Source (`selected/`) | Main Paper Change & Role |
| --- | --- | --- | --- | --- |
| `01` `IQL-NoH8` | `v2` (`25/30m`) | [01\_IQL-0-F\_25m\_34m.ipynb](25m-34m/01_IQL-0-F_25m_34m.ipynb) | — | Individual DDQN + `LocalFeatures` (`111.4k` params), Random-only |
| `02` `IQL-H8-Prior` | `v8` (`25/30m`) | [02\_V4-v08-v09\_25m\_34m.ipynb](25m-34m/02_V4-v08-v09_25m_34m.ipynb) | [V4-v08-v09.ipynb](selected/V4-v08-v09.ipynb) | Individual DDQN + `H8` exploration prior (`24.26` Hard) |
| `03` `VDN-H8` | `v11` (`25/30m`) | [03\_VDN-H8-v11\_25m\_34m.ipynb](25m-34m/03_VDN-H8-v11_25m_34m.ipynb) | [VDN-H8-v11.ipynb](selected/VDN-H8-v11.ipynb) | Team TD (`sum/81`) + `Q23` + risk head + `H8` margin (`93.98` Hard) |
| `04` `VDN-StateBase` | `V103` (`25/34m`) | [04\_VDN-H8-S-H50Self50-v34\_25m\_34m.ipynb](25m-34m/04_VDN-H8-S-H50Self50-v34_25m_34m.ipynb) | [VDN-H8-S-H50Self50-v34.ipynb](selected/VDN-H8-S-H50Self50-v34.ipynb) | + Global state baseline `b(s,c)` on `H50Self50` (`94.88` Easy, `94.92` T) |
| `05` `QMIX-Mono` | `V102` (`25/34m`) | [05\_QMIX-H8-H50Self50-v35\_25m\_34m.ipynb](25m-34m/05_QMIX-H8-H50Self50-v35_25m_34m.ipynb) | [QMIX-H8-H50Self50-v35.ipynb](selected/QMIX-H8-H50Self50-v35.ipynb) | Slot-indexed monotonic `softplus` mixer (`203.4k` mixer params) |
| `06` `QMIX-PE` | `V101` (`25/34m`) | [06\_QMIX-H8-V2-PE-H50Self50-v49\_25m\_34m.ipynb](25m-34m/06_QMIX-H8-V2-PE-H50Self50-v49_25m_34m.ipynb) | [QMIX-H8-V2-PE-H50Self50-v49.ipynb](selected/QMIX-H8-V2-PE-H50Self50-v49.ipynb) | Permutation-equivariant (`Deep Sets`) hypernetwork rows (`37.7k` mixer) |
| `07` `QPLEX-Base` | `V100` (`25/34m`) | [07\_QPLEX-base-H50Self50-v59\_25m\_34m.ipynb](25m-34m/07_QPLEX-base-H50Self50-v59_25m_34m.ipynb) | [QPLEX-base-H50Self50-v59.ipynb](selected/QPLEX-base-H50Self50-v59.ipynb) | Pooled duplex dueling mixer (full IGM, `94.97` Hard) |
| `08` `QPLEX-EMA` | `V99` (`25/34m`) | [08\_QPLEX-EMA-H50Self50-v69\_25m\_34m.ipynb](25m-34m/08_QPLEX-EMA-H50Self50-v69_25m_34m.ipynb) | [QPLEX-EMA-H50Self50-v69.ipynb](selected/QPLEX-EMA-H50Self50-v69.ipynb) | Per-update Polyak EMA target (`tau = 2/151`) |
| `09` `QPLEX-ActHeads` | `V98` (`25/34m`) | [09\_QPLEX-ActionHeads-H50Self50-v76\_25m\_34m.ipynb](25m-34m/09_QPLEX-ActionHeads-H50Self50-v76_25m_34m.ipynb) | [QPLEX-ActionHeads-H50Self50-v76.ipynb](selected/QPLEX-ActionHeads-H50Self50-v76.ipynb) | 4 action-dependent `lambda_i` heads with state softmax gate |
| **`10` `QPLEX-DuelingQ`** | **`V97`** (`25/34m`) | [**10\_QPLEX-DuelingQ-H50Self50-v71\_25m\_34m.ipynb**](25m-34m/10_QPLEX-DuelingQ-H50Self50-v71_25m_34m.ipynb) | [QPLEX-DuelingQ-H50Self50-v71.ipynb](selected/QPLEX-DuelingQ-H50Self50-v71.ipynb) | **Selected Value baseline:** +129-param local dueling head (`95.08` Hard at 25/34m; `95.18` in 25/35m `v71`) |

### Value-Based Notes: `selected/`, Post-Hoc Ablations, and `followups/`
- **25/34m vs. 25/35m reference:** The notebooks in `25m-34m/` adjust the Hard wall-clock cap to `34.0` minutes (used by the matched controls `V97–V103` in Table I of the paper), whereas the historical `selected/` copies for `07`–`10` use `35.0` minutes (`v59`, `v69`, `v76`, `v71`). In `selected/`, [V4-Q23.ipynb](selected/V4-Q23.ipynb) and [V5a-Q23.ipynb](selected/V5a-Q23.ipynb) preserve the intermediate `Q23` action-feature prototype.
- **Post-hoc ablations (`v4`–`v27` around `v71`):** All 20 `25/35m` sensitivity runs (including the identical-code rerun `v26`) were executed as Kaggle revisions of [`qplex-v71-bgpbo-qg03-1c2ad33840c6`](https://www.kaggle.com/code/trminbo/qplex-v71-bgpbo-qg03-1c2ad33840c6) branched directly from [QPLEX-DuelingQ-H50Self50-v71.ipynb](selected/QPLEX-DuelingQ-H50Self50-v71.ipynb); parameter/code deltas are documented in Appendix B (Table VII) of the paper.
- **Additional `followups/` prototypes:** [followups/](followups) retains `LTFF` / `NewPolicy` exploratory notebooks (`v93`, `v94`, etc.) kept for archival reference outside the canonical 10-milestone paper tables.

---

## 2. Policy-Based Track (13 Paper Versions — `V0`–`V3.0`)

The Policy-Based track maintains a single canonical notebook path, [notebooks/submission/A\_policy\_based.ipynb](../../A_policy_based.ipynb) (currently pinned to **`MASPO V3.0`**), with every milestone `V0`–`V3.0` tracked via its Git source commit, Kaggle execution URL, and evaluated manifest under `runs/`:

| Paper Version | Wall-Clock (E+H) | Source Commit | Manifest & Provenance | Main Change & Result (`E->E` / `H->H` / `E->H` vs. Staff Base) |
| --- | --- | --- | --- | --- |
| `V0` (`MAPPO Baseline`) | `55.0m` | `820de6a8` | [manifest](../../../../runs/20261126-mappo-baseline/manifest.json) · [Kaggle v374357976](https://www.kaggle.com/code/vanducdo/policy-based-baseline/notebook?scriptVersionId=374357976) | Instructor starter, Random-only, no `ValueNorm` (`15.7` / `46.6` / `10.4`) |
| `V1 Pilot` | `15.0m` | `f14641b5` | [manifest](../../../../runs/20261130-mappo-v1/manifest.json) · [Kaggle](https://www.kaggle.com/code/vanducdo/policy-based-baseline) | Early self-play (`it=24`) + clump penalty; cold-start collapse (`0.4` / `4.1` / `0.9`) |
| `V1.1 Pilot` | `20.0m` | `8412e408` | [manifest](../../../../runs/20261201-mappo-v1.1/manifest.json) · [Kaggle](https://www.kaggle.com/code/vanducdo/policy-based-baseline) | Competence Gate + Team Spirit `0.20` + `ExportActor(2.5)` (`91.5` / `90.6` / `77.2`) |
| `V1.1 Long` | `55.0m` | `256ddcdc` | [manifest](../../../../runs/20261202-mappo-v1.1-long/manifest.json) · [Kaggle](https://www.kaggle.com/code/vanducdo/policy-based-baseline) | 55m budget + sliding `pool.pop(1)`; forgetting & cycling (`3.3` / `10.3` / `3.6`) |
| `V1.2 Hist` | `30.2m` | `4357b664` | [manifest](../../../../runs/20261202-mappo-v1.2/manifest.json) · [Kaggle](https://www.kaggle.com/code/vanducdo/policy-based-baseline) | Unpruned pool (`max=64`); recovers Hard (`85.5`), dilutes Easy (`6.2` / `7.4`) |
| `V2.0` (`Masking`) | `20.0m` | `45aa518e` | [manifest](../../../../runs/20261202-mappo-v2.0/manifest.json) · [Kaggle](https://www.kaggle.com/code/vanducdo/policy-based-baseline) | Tensor Invalid Action Masking in `MAPPOActor.forward()` (`87.8` / `93.4` / `60.1`) |
| `V2.1` (`H8-Raw`) | `30.1m` | `ae47ede2` | [manifest](../../../../runs/20261204-mappo-v2.1/manifest.json) · [Kaggle](https://www.kaggle.com/code/vanducdo/policy-based-baseline) | Pure `H8` opponent + `step_reward=0`; Easy 500-step stalling (`72.9` / `93.7` / `65.6`) |
| `V2.2` (`Noisy-H8`) | `30.0m` | `139188dd` | [manifest](../../../../runs/20261204-mappo-v2.2/manifest.json) · [Kaggle](https://www.kaggle.com/code/vanducdo/policy-based-baseline) | `Noisy-H8` (`eps: 0.30->0.15`) + `-0.005` step cost (`88.5` / `94.4` / `56.1`) |
| `V2.3` (`Dropout`) | `30.0m` | `dd9ecd45` | [manifest](../../../../runs/20261204-mappo-v2.3/manifest.json) · [Kaggle](https://www.kaggle.com/code/vanducdo/policy-based-baseline) | Easy-only Zone-Channel Dropout (`p=0.50` on ch `5:7`); Transfer $+22\,\mathrm{pp}$ (`95.3` / `92.9` / `75.3`) |
| `V2.4` (`PFSP`) | `35.0m` | `8e9960eb` | [manifest](../../../../runs/20261205-mappo-v2.4/manifest.json) · [Kaggle](https://www.kaggle.com/code/vanducdo/policy-based-baseline) | PFSP on `max_pool=64`; dilutes latest self-play (`91.8` / `86.1` / `48.5`) |
| `V2.5` (`25m-H`) | `37.0m` | `69e6e66e` | [manifest](../../../../runs/20261205-mappo-v2.5/manifest.json) · [Kaggle](https://www.kaggle.com/code/vanducdo/policy-based-baseline) | `V2.3` + `25m` Hard; mixed Guard inflated by 0%-death Random games (`92.9` / `81.4` / `81.5`) |
| **`V2.6` (`CombatGuard`)** | **`34.0m`** | `0ac8143f` | [manifest](../../../../runs/20261205-mappo-v2.6/manifest.json) · [Kaggle](https://www.kaggle.com/code/vanducdo/policy-based-baseline) | Combat-only Guard (`12m/22m`); **peak Transfer `96.03`** (`95.96` / `92.30` / **`96.03`**) |
| **`V3.0` (`MASPO SPO`)** | **`34.1m`** | `4c1b12e3` | [manifest](../../../../runs/20261207-maspo-v3.0/manifest.json) · [A\_policy\_based.ipynb](../../A_policy_based.ipynb) | Replaces `PPO-Clip` with `SPO` (`spo_eps=0.2`); **final Policy submission** (`93.57` / **`94.93`** in `50.7` steps / `90.15`) |
