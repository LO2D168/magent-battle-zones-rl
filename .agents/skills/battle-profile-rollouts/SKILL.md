---
name: battle-profile-rollouts
description: Measure throughput or diagnose Battle-Zones simulator, PyTorch actor and learner bottlenecks under the Kaggle wall-clock limit.
---

1. Read `docs/COMPUTE_BUDGET.md` and pin configuration, device, seeds and number of CPU workers.
2. Measure unprofiled elapsed time and separately time environment step, tensor staging, actor, sampling, update and export. Record warm-up and synchronize CUDA only at measurement boundaries.
3. Use short local CPU/CUDA traces when a stage is ambiguous. Keep traces private and outside Git. Compare identical work, report end-to-end throughput, and add a manifest for the result.

Reference: [PyTorch profiler API](https://docs.pytorch.org/docs/stable/profiler.html).
