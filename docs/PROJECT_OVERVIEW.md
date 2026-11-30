# Course requirements

The instructor's GitHub lists the VDN and MAPPO starter notebooks, the Battle-Zones dataset and the Staff Base model. Per the instructor's confirmation, neither the supplied Staff Base (`base_policy_hard.pt`) nor any external pretrained weights may be used during training (neither for weight initialization nor as a training opponent); supplied baselines and future Subtask B baselines are strictly for evaluation. [Instructor README at the reviewed revision](https://github.com/kanh2002/magent-battle-zones-marl/blob/2f4a69e2e46cba7600c8602f05abebdcdbd81ef2/README.md) · [Assignment text](https://github.com/kanh2002/magent-battle-zones-marl/blob/2f4a69e2e46cba7600c8602f05abebdcdbd81ef2/description/main.tex)

Each A notebook trains Easy and Hard within **3,600 seconds combined** on a Kaggle GPU. Evaluation is timed separately. Export one TorchScript policy per setting. At execution each actor receives local float32 observations shaped `(N,13,13,7)` and returns `(N,21)` scores. Keep environment dynamics, official evaluation functions, metrics and seeds unchanged.

| Train → evaluate | Blue opponents | Episodes per opponent |
|---|---|---:|
| Easy → Easy | Random and Staff Base | 20 |
| Hard → Hard | Random and Staff Base | 50 |
| Easy → Hard, same Easy actor | Random and Staff Base | 50 |

Use the original map seed `20261216` and the notebook's opponent setup. This yields six rows and 240 episodes per family. Report W/D/L, kill %, death % and K/D. Retain mean length as emitted by the evaluator.

| Deadline (ICT, 23:59) | Deliverable |
|---|---|
| 8 Dec 2026, A | Two completed Save & Run All version links with outputs, four actors, consolidated `results_A.json`, exact B nominee and code freeze. |
| 12 Dec 2026, B | Frozen nominee as red, each released blue baseline for 50 Hard episodes. Submit executed evaluation, `results_B.json` and full analysis code. |
| 16 Dec 2026, report | IEEE PDF, maximum eight pages excluding references/appendix. First page includes names, IDs, contributions and Kaggle links. Cover methods, learning curves, comparisons/ablations, transfer, B, limitations, citations and AI use. |

The distributed PDF assigns 25% each to report, codebase, B performance and individual interview, and the instructor confirmed that grading is based on research quality, implementation quality and ranking results. Consult the instructor for subsequent changes to the B score or delivery format. [Grading checklist](GRADING_CHECKLIST.md)
