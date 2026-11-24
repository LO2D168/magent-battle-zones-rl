---
name: battle-experiment
description: Register Battle-Zones experiments, compare algorithm versions, make champion decisions and audit submission evidence from actual manifests.
---

1. Follow `docs/EXPERIMENT_PROTOCOL.md`. Register the prediction and the comparison group before running.
2. Log seed lists, budget, actual runtime, artifacts, metrics and failures in a run manifest. Compare only matched groups. Check uncertainty over complete episodes and training seeds.
3. Update the relevant version report and champion evidence. Generate a local research brief with `scripts/research_evidence.py`. For submission and freeze work, use `docs/SUBMISSION_CHECKLIST.md` and validate the result against the official protocol.

References: paired episode bootstrap with independent training-seed replicates, and [Henderson et al., Deep Reinforcement Learning That Matters](https://ojs.aaai.org/index.php/AAAI/article/view/11694).
