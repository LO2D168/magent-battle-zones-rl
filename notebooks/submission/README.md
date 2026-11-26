# Notebook versions

| Team file | Starting code | Upstream |
|---|---|---|
| [A_value_based.ipynb](A_value_based.ipynb) | VDN, version 2 | [Instructor-linked Kaggle notebook](https://www.kaggle.com/code/kimanh2002/value-based-baseline) |
| [A_policy_based.ipynb](A_policy_based.ipynb) | MAPPO, version 2 | [Instructor-linked Kaggle notebook](https://www.kaggle.com/code/kimanh2002/policy-based-baseline) |
| [evaluation_B.ipynb](evaluation_B.ipynb) | Team B wrapper for the distributed starter kit's evaluator | [B protocol](../../docs/SUBMISSION_CHECKLIST.md) |

The A sources were retrieved from public Kaggle notebook version 2. Each file's `metadata.team_source` records the source identifier, version and SHA-256 of the UTF-8 notebook source returned by Kaggle. The team adds Easy/Hard wall-clock logs including export and a strict combined cap. The official evaluation cell is preserved. The distributed IPPO starter supplies the environment/evaluation reference used by the B wrapper.

Commit the edits to the family notebook. From the repo root run `python scripts/build_notebooks.py --revision HEAD`. Upload the generated file under `notebooks/generated/` to the team Kaggle notebook. The A build stamps the Git revision into a cell and notebook metadata. B embeds the shared Python source at that revision.

For A, enable GPU, attach the instructor's Battle-Zones dataset and Staff Base model, and check that the base loaded. Set `SMOKE_TEST=True` for a development run. For formal A use `False`, start a clean session, Save & Run All, then download the two TorchScript actors and the notebook's `results_A.json`. A row marked `pending_base_policy` is incomplete. The B wrapper requires a private authorized input folder containing the original ZIP and IPPO starter as described in the checklist.
