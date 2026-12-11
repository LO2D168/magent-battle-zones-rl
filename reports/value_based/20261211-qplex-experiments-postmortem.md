# QPLEX hyperparameter experiments and technical post-mortem

The two experiment reports cover the Value-based track on `battle_zones==1.0.0` with 81 agents per team and a 500-step episode cap. The hyperparameter runs trained on Kaggle Tesla T4 with H50Self50, an even mixture of H8 and live self-play opponents. The evaluation used seed `20261216`. The three columns below apply the assignment scoring formula on a 0–100 scale to Subtask A Staff Base results. The two Hard-map columns are Staff Hard proxies. See the [scoring workflow](../../docs/VERSION_WORKFLOW.md#experimental-scoring) and the [completed v71 run manifest](../../runs/20261207-qplex-duelingq-h50self50-v71/manifest.json).

## Hyperparameter experiments

[Report 1, pp. 1–6](Report1HyperparameterExperiments.pdf) covers 21 runs at 25/35 minutes (v71 and 20 variants) and five QPLEX runs at 25/34 minutes (V96–V100). All 26 runs won all 50 Hard→Hard games against Staff Base. Score differences at that win rate reflect kills and deaths.

| Run | Easy/Hard budget | Easy→Easy (20) | Hard→Hard (50) | Easy→Hard (50) |
| --- | --- | ---: | ---: | ---: |
| v71 DuelingQ reference | 25/35 min | 94.89 | 95.18 | 95.15 |
| v14, teacher weight 0.60 | 25/35 min | 94.27 | 95.08 | 94.42 |
| v9, teacher weight 0.50 → 0.30 | 25/35 min | 92.70 | 95.03 | 93.12 |
| v22, discount 0.95 and teacher weight 0.65 | 25/35 min | 95.25 | 93.78 | 95.15 |
| V100 QPLEX-Base | 25/34 min | 92.69 | 94.97 | 93.50 |
| V99 QPLEX-EMA | 25/34 min | 94.03 | 94.58 | 93.64 |
| V98 QPLEX-ActionHeads | 25/34 min | 93.92 | 93.83 | 93.63 |
| V97 QPLEX-DuelingQ | 25/34 min | 94.49 | 95.08 | 94.32 |
| V96 snapshot pool | 25/34 min | 93.92 | 94.02 | 94.42 |

| Factor | Observations |
| --- | --- |
| Discount | v71 used 0.99 and had the highest Hard→Hard score. v22 had the highest Easy→Easy score, 0.36 points above v71, with both discount and teacher weight changed. |
| Replay and batch | Selected runs with 512/4 averaged 95.10 on Hard→Hard and 131.8k Hard environment steps. The 1024/8 and 4096/16 groups each averaged 93.91 with 121.2k and 124.4k steps. Other settings varied across these groups. |
| Teacher weight | v14 and v20 both used 0.60 and scored 95.08 and 93.91 on Hard→Hard. The v9 decay schedule retained a high Hard→Hard score with a lower Easy→Easy score. |
| Learning rate and target sync | The reference used learning rate `2e-4` and a hard copy every 150 steps. V99's EMA was 0.39 points below V100 on Hard→Hard. The v13 learning-rate annealing run scored 93.84 on Hard→Hard. |
| Death penalty and retreat | The v6/v7 runs with a stronger death penalty scored 93.78–93.94 on Hard→Hard. v25 combined a wider cohesion radius and retreat supervision, with 77.79 on Easy→Hard and 82% wins there. v27 changed several settings together and raised that row to 94.09. |
| Self-play opponents | V96 sampled eight opponent snapshots uniformly, saving one every 12,000 steps. It scored 1.06 points below V97 on Hard→Hard and 0.10 above it on Easy→Hard. |

The report retains v71/V97 as its reference configuration with discount 0.99, replay/batch 512/4, fixed teacher weight 0.50, learning rate `2e-4`, hard target sync every 150 steps, the original local network and live self-play. The results support using that configuration as a control for follow-up experiments.

## Technical post-mortem

[Report 2, §§1–2](Report2ExperimentalIssuesPostMortem.pdf) records a Kaggle initialization failure when `heuristic_policy.pt` was missing from the notebook inputs. The Papermill exception stopped training. The debugger and dependency warnings recorded alongside it did not stop the run.

| Value cohort | Easy/Hard budget | Reported elapsed time |
| --- | --- | --- |
| Historical milestones 01–03, IQL-NoH8 through VDN-H8 | 25/30 min | About 54.9 min |
| Matched milestones 04–10, V103 through V97 | 25/34 min | 3,536.6–3,536.9 s |
| v71, V95 and the v4–v27 ablation series | 25/35 min | About 59.9 min |

The four QPLEX-DuelingQ retrainings reported 95.18 (v71), 95.08 (V97), 93.72 (V95) and 92.31 (v26) on Hard→Hard, with 960/960 Subtask A wins across both opponents and all settings. The 2.87-point range and 94.07 ± 1.35 mean and sample standard deviation describe these four runs, which use the same seed pair and include two budgets. The post-mortem's source audit identifies 34 versus 35 Hard minutes as the difference between V97 and v71. The 0.10-point gap cannot isolate the effect of the extra minute. The v14/v20 logs first diverged around step 1,000. The report identifies FP16/CUDA numerical differences, live self-play feedback and wall-clock-dependent step counts as possible contributors.

[Report 2, §§3–4](Report2ExperimentalIssuesPostMortem.pdf) records 203.4k mixer parameters for the slot-indexed QMIX-Monotonic variant, 37.7k for QMIX-PE and 28.3k for QPLEX. The corresponding Hard→Hard death rates were 68.9%, 64.8% and 49.1–50.3% in the cited 25/34-minute runs. The audit also documents how QPLEX's mixer weights enter the Double-DQN target, the environment's default kill and attack rewards (5.0 and 0.2), and why exploratory rollout wins can remain low against a greedy self-play opponent even when the exported greedy actor wins evaluation games.

### Standalone H8 evaluation

| Opponent | Setting | H8 side | H8 wins/games | H8 deaths | Score (/100) |
| --- | --- | --- | ---: | ---: | ---: |
| Random | Easy | Red | 20/20 | 0.00% | 100.00 |
| Random | Hard | Red | 50/50 | 0.00% | 100.00 |
| Staff Base | Easy | Red | 20/20 | 58.15% | 94.19 |
| Staff Base | Hard | Red | 50/50 | 56.54% | 94.35 |
| Staff Base | Easy | Blue | 20/20 | 60.93% | 93.90 |
| Staff Base | Hard | Blue | 50/50 | 57.43% | 94.25 |

H8 won all 210 reported games. Against Staff Base, its death rate rose on Blue by 2.78 percentage points on Easy and 0.89 on Hard. The best QPLEX-DuelingQ runs exceeded the red H8 Hard score of 94.35, while the four-run QPLEX-DuelingQ mean was 94.07.

[Report 2, §§5–6](Report2ExperimentalIssuesPostMortem.pdf) records the paper review's six areas of correction: evaluation scope, agreement between tables and prose, citation metadata, causal claims, mathematical notation and layout. The report proposes checking the H8 attachment and its SHA-256 before training, recording actual elapsed time and environment steps, evaluating across multiple training seeds, measuring H8 from both sides, and reconciling paper tables with their source JSON.
