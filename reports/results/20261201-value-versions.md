# Value experiments · 1 December 2026

The six completed Kaggle runs use the course evaluator on Tesla T4 with train seeds 123 and 456 and evaluation seed 20261216. The totals below aggregate 20 Easy → Easy, 50 Hard → Hard and 50 Easy → Hard matches per opponent. Each manifest records the six rows, phase timing, updates, Kaggle version and artifact hashes. W–D–L gives counts, with distributions and per-row metrics in the manifests.

| Version | Random W–D–L | Staff Base W–D–L | Logged train s | Run |
|---|---:|---:|---:|---|
| V0 · instructor | 120–0–0 | 5–4–111 | 3301.3 | [Manifest](../../runs/20261127-vdn-v0/manifest.json) |
| IQL-0-F · Kaggle v2 | 120–0–0 | 7–3–110 | 3297.01 | [Manifest](../../runs/20261201-iql0f-v2/manifest.json) |
| IQL-0-F-G · Kaggle v3 | 120–0–0 | 0–0–120 | 3297.01 | [Manifest](../../runs/20261201-iql0fg-v3/manifest.json) |
| IQL-0-F-GOR · Kaggle v4 | 120–0–0 | 0–0–120 | 3297.01 | [Manifest](../../runs/20261201-iql0fgor-v4/manifest.json) |
| V4 · Kaggle v8 | 120–0–0 | 22–0–98 | 3296.02 | [Manifest](../../runs/20261201-v4-v8/manifest.json) |
| V4 · Kaggle v9 | 120–0–0 | 19–2–99 | 3296.03 | [Manifest](../../runs/20261201-v4-v9/manifest.json) |
| VDN-H8 · Kaggle v11 | 120–0–0 | 120–0–0 | 3296.03 | [Manifest](../../runs/20261201-vdn-h8-v11/manifest.json) |

## IQL variants

IQL-0-F-G won all matches against Random, but lost all 120 against Staff. In Hard → Hard, it increased kills against Staff from 18.57% to 50.89% and lost every Red unit in aggregate. The GOR variant added an H8 opponent curriculum and a mixed reward. It still lost 120/120 to Staff. Its Easy → Easy kill rate fell to 3.89%. The result measures the combined changes. The failed first IQL-0-F attempt stopped at dependency installation. [IQL-0-F v1 attempt](../../runs/20261201-iql0f-v1/manifest.json)

## V4 repeats and V5a status

V4 v8 and v9 ran identical algorithm source, seed and snapshot hashes. All 751 overlapping logged points matched apart from time. V8 reached 173,667 Easy and 220,077 Hard steps, ahead of v9's 166,024 and 209,524. Both Hard actors averaged 500 steps per Staff match. V8 won 22 Staff matches overall and v9 won 19 with two draws. The difference is consistent with stopping at different update counts. A checkpoint comparison at equal updates remains open.

The later action-aware V4 and V5a were checked with synthetic fixtures. The original v8/v9 results belong to the older V4 source. V5a needs a completed run with the same snapshot bank as its updated V4 control.

## VDN-H8 and survival

| Setting | Staff W–D–L | Enemies killed | Red losses | Mean steps |
|---|---:|---:|---:|---:|
| Easy → Easy | 20–0–0 | 100.00% | 65.12% | 44.15 |
| Hard → Hard | 50–0–0 | 99.98% | 60.15% | 58.72 |
| Easy → Hard | 50–0–0 | 99.88% | 64.44% | 63.64 |

VDN-H8 won every Staff match in this suite and lost **62.77%** of its units across the 120 matches. Both older V4 Hard actors averaged 500 steps against Staff. The new package changed the network, exploration, replay, team loss and opponent bank together. It reached 109,180 Easy and 129,184 Hard steps. This is evidence from one training seed pair. A matched V5a comparison has no completed run.

Where a positive retreat suggestion existed, actual retreat selections during VDN-H8 training were 2,121/155,384 Easy and 2,137/164,399 Hard. These counts combine exploration and exploitation across training opponents. They motivate inspecting pressure situations on replay. Survival implements an attack filter and increases the replay penalty for deaths. Its private Kaggle run was queued at the end of the update and no result is recorded. The H8 matchup compares v11, v11 with the filter and the fine-tuned actor on the same held-out seeds. [Survival run](../../runs/20261201-vdn-h8-survival-v1/manifest.json)

The next comparison is to inspect saved checkpoints at 10,000 and 20,000 updates, then evaluate wins, units lost, and closing speed against the same opponents. Confirmation requires additional paired training seeds. The owner has yet to record the final research disposition.
