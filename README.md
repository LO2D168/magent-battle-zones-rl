# MAgent Battle-Zones RL

Three-person coursework repository. The value owner maintains VDN and integrates the submission, the policy owner maintains MAPPO, and the report owner turns verified runs into the IEEE paper. Start each algorithm from its instructor-linked Kaggle notebook. The repo contains source versions; measured results belong to completed runs.

| I want to… | Start here |
|---|---|
| Understand or work on a value version | [Version index and issues](notebooks/submission/versions/README.md) · [owner and Codex workflow](docs/VERSION_WORKFLOW.md) |
| Start or change a training run | Open the matching [VDN starter on Kaggle](https://www.kaggle.com/code/kimanh2002/value-based-baseline) or [MAPPO starter on Kaggle](https://www.kaggle.com/code/kimanh2002/policy-based-baseline). Use the [section map, edit rules and Kaggle run workflow](notebooks/submission/README.md). |
| Record today's work | Copy the [daily notebook](notebooks/daily/template.ipynb) to `notebooks/daily/YYYY-MM-DD-<role>.ipynb` |
| Hand a run to the report owner | [Run manifest](runs/README.md) · [download and evaluate actors](models/README.md) |
| Share an approved report | [Value](reports/value_based/) · [policy](reports/policy_based/) · [results](reports/results/) · [IEEE paper](report/) |
| Review the QPLEX experiments and technical post-mortem | [Results and source reports](reports/value_based/20261211-qplex-experiments-postmortem.md) |
| Prepare a submission | [Course requirements](docs/PROJECT_OVERVIEW.md) · [A/B freeze checklist](docs/SUBMISSION_CHECKLIST.md) |

Value, policy and report have separate owners, branches and schedules. Each algorithm owner runs their own Kaggle notebook from their chosen commit. The report owner uses evidence as runs become available. The lead brings the completed artifacts together at submission. [Daily workflow, evidence handoff and milestones](docs/ARCHITECTURE.md)

Personal plans and draft reports stay local. An AI needs the repo owner's explicit request for the particular report before it can include that report in a Git push or PR. [Publication rule](AGENTS.md#ai-publication-rule)

The instructor maintains the submission instructions, datasets, Staff Base and links to both starters. [Course GitHub](https://github.com/kanh2002/magent-battle-zones-marl)
