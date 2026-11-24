# Compute budget

A clean Kaggle notebook gets one 3,600-second training clock across Easy and Hard. Start the clock before seeding/initializing learners. Include rollout, learner updates, curriculum, selection of checkpoints, export within the training cell and CUDA completion. Evaluate only once the actor files are fixed and training time recorded.

Use `TrainingBudget.can_start` before bounded chunks with a conservative recent upper estimate and a 30-second initial reserve, then stop starting work and synchronize CUDA before `finish`. A slow outstanding operation can still overrun the estimate. The final guard rejects over-budget runs, so validate the margin on Kaggle. Measure elapsed time from outside the process as a cross-check. A wall-time stop can change the update count across runs, so cap learning steps to a Kaggle-verified count if strict repeatability is needed.

Pilot 30/30, 20/40 and 15/45 minute Easy/Hard allocations as schedule permits. Report actual phase times and avoid trying official evaluation seeds during selection. Compare after equal wall-clock allocations and hardware. Track environment steps/s, actual live agent transitions/s, updates/s, peak memory and end-to-end wall time separately from evaluation and reports.

Profile simulator stepping, observation stacking, NumPy to Torch, actor forward and device transfer, replay insertion and sampling, backward and optimizer step, logging, export and inter-process communication. First measure one versus two environment workers with controlled CPU threads. Once a bottleneck is measured, test batched inference, shared trunks, compact replay and map encoders. Treat Kaggle GPU timings as distinct from WSL smoke timings.
