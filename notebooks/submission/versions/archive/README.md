# Value notebook source archive

The submission tree (Cây chốt phiên bản) preserves the full source of the selected Value experiments.
The family entry points and training workflow are documented in the [notebook guide](../../README.md).
The editable cells and reproducible builders are in [source](../source).

~~~text
V4
└── V5a
    └── VDN-H8 v11
        ├── VDN-H8-S v34
        └── QMIX-H8 v35
            ├── QMIX-H8-V2-PE v49
            └── QPLEX-base v59
                ├── QPLEX-EMA v69
                ├── QPLEX-ActionHeads v76
                └── QPLEX-DuelingQ v71 (selected)
~~~

| Selected source notebook | Provenance |
| --- | --- |
| [V4-v08-v09](selected/V4-v08-v09.ipynb) | [v8](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=376635261) · [v9](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=376635918) |
| [V4-Q23](selected/V4-Q23.ipynb) | Local Q23 source |
| [V5a-Q23](selected/V5a-Q23.ipynb) | Local Q23 source |
| [VDN-H8-v11](selected/VDN-H8-v11.ipynb) | [v11](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=376688372) |
| [VDN-H8-S-H50Self50-v34](selected/VDN-H8-S-H50Self50-v34.ipynb) | [v34](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=377431114) |
| [QMIX-H8-H50Self50-v35](selected/QMIX-H8-H50Self50-v35.ipynb) | [v35](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=377431938) |
| [QMIX-H8-V2-PE-H50Self50-v49](selected/QMIX-H8-V2-PE-H50Self50-v49.ipynb) | [v49](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=377842925) |
| [QPLEX-base-H50Self50-v59](selected/QPLEX-base-H50Self50-v59.ipynb) | [v59](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=378344479) |
| [QPLEX-EMA-H50Self50-v69](selected/QPLEX-EMA-H50Self50-v69.ipynb) | [v69](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=378681143) |
| [QPLEX-ActionHeads-H50Self50-v76](selected/QPLEX-ActionHeads-H50Self50-v76.ipynb) | [v76](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=379133628) |
| [QPLEX-DuelingQ-H50Self50-v71](selected/QPLEX-DuelingQ-H50Self50-v71.ipynb) | [v71](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=379080540) |

V4 v8 and v9 have identical source. V4 Q23 is the matched source for the local V5a Q23 implementation.
The v34, v35 and v49 notebooks were rebuilt from pinned builders and match the recorded source hashes for §§4–6.
The tree uses H50Self50 (50% H8 and 50% live self-play) for v34, v35, v49, v59, v69, v76 and v71.

## Follow-up source

| Source notebook | Provenance |
| --- | --- |
| [QPLEX-DuelingQ-H50Self50-New-v93](followups/QPLEX-DuelingQ-H50Self50-New-v93.ipynb) | [Kaggle v93](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=380115434) |
| [QPLEX-DuelingQ-H50Self50-NewPolicy-v94](followups/QPLEX-DuelingQ-H50Self50-NewPolicy-v94.ipynb) | [Kaggle v94](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=380209742) |
| [QMIX-H8-HT50Self-NewPolicy](followups/QMIX-H8-HT50Self-NewPolicy.ipynb) | Local research source |
| [QPLEX-DuelingQ-H50Self50-LTFF-Fast](followups/QPLEX-DuelingQ-H50Self50-LTFF-Fast.ipynb) | Local research source |
| [QMIX-H8-HT50Self-LTFF-Fast](followups/QMIX-H8-HT50Self-LTFF-Fast.ipynb) | Local research source |
| [QMIX-H8-H50Self50-LTFF-Fast](followups/QMIX-H8-H50Self50-LTFF-Fast.ipynb) | Local research source |
| [QPLEX-LTFF-Fast-Benchmark](followups/QPLEX-LTFF-Fast-Benchmark.ipynb) | Benchmark source |
| [QMIX-HT50Self-LTFF-Fast-Benchmark](followups/QMIX-HT50Self-LTFF-Fast-Benchmark.ipynb) | Benchmark source |
| [QMIX-H50Self50-LTFF-Fast-Benchmark](followups/QMIX-H50Self50-LTFF-Fast-Benchmark.ipynb) | Benchmark source |

Use the Kaggle inputs described in the [notebook guide](../../README.md).
The V5a Q23 notebook additionally loads the snapshot bank produced by V4 Q23 via an attached Kaggle input or `V4_BANK_DIR`.
