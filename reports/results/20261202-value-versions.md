# Value-track work and results · 2 December 2026

## Completed work

- **VDN-H8-S and Twin-Head Individual TD.** VDN-H8-S adds a state baseline used in training. VDN-H8-S-V7 extends it with a separate individual TD head on the shared local encoder. Both export a local actor.
- **QMIX-H8 and the shared three-cell setup.** QMIX-H8 uses a monotone state-conditioned mixer. The Antigravity session integrated the pinned Kaggle H8 opponent, common H8/Random configuration and three-cell source layout in [PR #45](https://github.com/LO2D168/magent-battle-zones-rl/pull/45).
- **Matched mixer comparison.** The v27 and v28 notebook sources differ only in §5. Both use the same local Q network, §6 learner, seed pair, 25 and 30 minute allocations, and 2/3 H8 plus 1/3 Random episode sampler.
- **Survival package.** The three-cell builder validates the two v11 learner state files and warm-starts the matching setting. It applies the local disadvantage guard in exploration, TD targets and the exported actor. The package trains against H8 and Random under the shared sampler. [Survival builder](../../notebooks/submission/versions/source/VDN-H8-Survival/build.py)
- **H8-only packages.** VDN-H8-S and QMIX-H8 have a shared §4 for a separate trial with H8 in every training episode. Each retains its network, learning cell and official evaluation. The new Survival and H8-only packages passed local checks and await recorded Kaggle results. [H8-only builder](../../notebooks/submission/versions/source/build_h8_only.py)

## Completed Kaggle runs

Each run won 120 of 120 official Staff Base games and 120 of 120 official Random games. Staff metrics pool the 20 Easy → Easy, 50 Hard → Hard and 50 Easy → Hard games by episode count.

| Version | Kaggle run | Training opponents | Staff units lost | Staff steps per game |
|---|---|---|---:|---:|
| VDN-H8-S | [v15](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=376842367) | Random and embedded H8 | 51.04% | 144.40 |
| VDN-H8-S-V7 | [v16](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=376870507) | Random and embedded H8 | 68.18% | 149.42 |
| QMIX-H8 | [v17](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=376948858) | Random, H8 and frozen self-play opponents | 57.52% | 53.92 |
| VDN-H8-S | [v27](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=377126645) | 2/3 H8, 1/3 Random | 55.46% | 75.11 |
| QMIX-H8 | [v28](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=377128338) | 2/3 H8, 1/3 Random | 65.90% | 50.38 |

In the matched v27/v28 comparison, VDN-H8-S lost 10.43 percentage points fewer units and QMIX-H8 finished 24.73 steps sooner per game on average. These are results from one Easy/Hard training seed pair. The older runs used different training protocols.

## Next comparison

Compare each H8-only arm against its matching v27 or v28 control. Track survival and episode length as well as environment steps and optimizer updates. Keep the official Staff/Random evaluation and record any separate H8 evaluation with its own seed schedule.

The value owner selected the experiment scope and ran the Kaggle notebooks. Codex and Antigravity assisted with implementation, verification and analysis.
