# Initialization verification

- Inspected all eight PDF pages, including figures and grading tables, and all 23 starter cells. The notebook's saved displays and metrics are prior reference runs.
- `PYTHONPATH=src python -m battle_rl.course ..` verified three SHA-256 values and 26 byte-identical extracted package files.
- The PDF is revision `b0373e903150abe652cc53229c4be1dfc66c2e9618a6bce223cc7b619e017fec`. ZIP is `578abf8d74dbf4fb100d21c827afec1bd47cbe509a011a7c920feaee229117b3`. Notebook is `b051bc1c0188dbca433033b506de6c4a61bda985ea9f7437c1c38407c49bb9c7`.
- UTF-8 source SHA-256 of starter cell 8 (policy interface) is `d48323eea81630a9d4eae6f9311c41556280ae5fb07db1f48c10b309827eb227`. Cell 10 (evaluation and sample calls) is `9a4e9a43d272dd59ab5ca21bcc16761dc11c9694e221800370fa5b10924c0a63`.
- Setup and smoke tests are described in [reproduce](REPRODUCE.md). Native Windows has a MinGW compiler, but the course loader builds a Linux ELF shared library using `-fPIC` and `-Bsymbolic`. WSL Ubuntu 22.04 has Python 3.10.12 and the GNU C++ toolchain. Host hardware reports NVIDIA GTX 1650 Ti, 4 GiB.
- Ubuntu 22.04 installed and built Battle-Zones 1.0.0 with MAgent2 0.3.4, PyTorch 2.7.1+cpu and the pinned dependencies. `pip check` passed. `python -m battle_rl.smoke --workspace . --ippo` ran both 500-step Random episodes, verified mirroring and observation/action/state contracts, performed short IPPO updates for Easy and Hard and passed TorchScript and official evaluation on CPU.
- The final smoke measured post-hit HP of 8.1, 8.0 and 8.2 on normal, red and green terrain. Random rollout throughput for that run was 218.7 steps/s on Easy and 240.7 on Hard. The short IPPO check executed three updates per setting and loaded actor batches of sizes 1, 7 and 81. These values describe a local smoke run.
- `python -m unittest discover -s tests -v` passed four foundation unit tests. `python -m compileall -q src scripts` and three notebook template syntax checks passed.
- Main branch and private remote are checked independently of checkpoint testing. See [continuation workflow](AI_WORKFLOW.md).
- No full Kaggle training, formal A/B scores or release baselines are represented by this foundation.
