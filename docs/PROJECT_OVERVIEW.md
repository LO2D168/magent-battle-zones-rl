# Verified project requirements

## Course and scoring

In a PettingZoo Parallel environment, two 81-agent teams use simultaneous discrete decisions on a 45 by 45 grid. Easy uses one fixed symmetric layout. Hard samples a mirror-symmetric layout at reset. Per-agent observation is 13 × 13 × 7, global state is 45 × 45 × 7, and each action space is Discrete(21). After elimination or 500 steps, the team with more survivors wins.

| Deadline or date (ICT, UTC+7) | Course milestone |
|---|---|
| 18 Nov 2026 | Release |
| 25 Nov 2026, planned | Hard base for A; confirm release |
| 8 Dec 2026, 23:59 | A artifacts and code freeze |
| 9 Dec 2026 | B baselines released per PDF |
| 12 Dec 2026, 23:59 | Executed B evaluation, results and full analysis code |
| 16 Dec 2026, 23:59 | IEEE PDF report |
| After 16 Dec 2026 | Individual interview questions, schedule from course page |

A requires one self-contained Kaggle notebook per family, with executed outputs, two exported actors per family, one consolidated `results_A.json`, and one nomination for B. Use the following matrix and the starter evaluator with `EVAL_SEED = 20261216` and consecutive map seeds.

| Train | Evaluate | Opponents | Episodes each |
|---|---|---|---:|
| Easy | Easy | Random and course base | 20 |
| Hard | Hard | Random and course base | 50 |
| Easy | Hard | Random and course base | 50 |

B plays the frozen nominee as red against every released blue baseline on Hard for 50 episodes per baseline. Score each baseline as `0.8*(win + 0.5*draw) + 0.2*(kill_pct-death_pct+100)/200` and average. The PDF labels the formula provisional. Each of report, codebase, B score and interview is worth 25%.

## Authority and discrepancies

- The starter kit is a reference with 20 default episodes and an example `results.json` against Random. PDF §§4–5 governs counts, opponents and filenames.
- The PDF mentions a Hard base release but requires a base opponent for each row. Obtain the official Easy pairing before A. The overlapping opponent bullets are recorded in [open questions](OPEN_QUESTIONS.md).
- The starter labels pooled shared-parameter training as CTDE. Its value function uses local observations. Our MAPPO candidate explicitly conditions the critic on global training state.
- PDF Table 1 calls for executed notebooks and §5 specifies an executed evaluation notebook. Freeze both A notebooks and the executable evaluation with the approved delivery path.
- No authorization to redistribute the course assets was established from the provided files. The project keeps them in the workspace outside Git. Instructor updates were unavailable in supplied material.
