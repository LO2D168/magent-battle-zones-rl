# Task board

Allowed statuses are BACKLOG, READY, IN_PROGRESS, REVIEW, TESTING, DONE and BLOCKED. Owners are roles pending team confirmation. Add branch/commit, version and run links as work starts. All dates are ICT.

| ID | Objective and owner | Priority / status / deadline | Dependencies and evidence | Acceptance and next action |
|---|---|---|---|---|
| RL-001 | Audit materials and verify simulator / Leader | P0 / DONE / 26 Nov | Course files; branch main; [CPU smoke](VERIFICATION.md) | Verify hashes, build and run both settings on WSL. |
| RL-002 | Reproduce starter IPPO / Leader | P0 / REVIEW / 26 Nov | RL-001; pinned starter; no full-budget run ID | Short train/export passed. Review reference settings before a bounded pilot. |
| RL-003 | Shared rollout and tensor contracts / Leader | P0 / READY / 27 Nov | RL-001; planned feat/RL-003-rollout | Fix slots by agent ID, return live masks, capture final state before reset. See [first milestone](FIRST_MILESTONE.md). |
| RL-004 | VDN and QMIX / Member 2 | P0 / BACKLOG / 29 Nov | RL-003; planned feat/RL-004-qmix; version and run IDs pending | Train one finite short run, export actor, test target and mixer masking. |
| RL-005 | MAPPO / Member 3 | P0 / BACKLOG / 29 Nov | RL-003; planned feat/RL-005-mappo; version and run IDs pending | Test GAE, centralized critic, PPO clipping and export. |
| RL-006 | Profile rollouts and updates / Leader | P1 / BACKLOG / 2 Dec | RL-004/005 | Measure single vs multiprocess end-to-end on Kaggle before optimization. |
| RL-007 | Reward and opponent comparison / Members 2 and 3 | P1 / BACKLOG / 5 Dec | RL-004/005; development pool | Register one hypothesis per family and evaluate matched opponents. |
| RL-008 | A bases and delivery confirmation / Leader | P0 / BLOCKED / 26 Nov | Course communications missing | Obtain official Easy/Hard assets, instructions and schema. |
| RL-009 | Kaggle A and freeze B / All | P0 / BACKLOG / 8 Dec | RL-004/005/008 | Clean Kaggle runs, both families, frozen B digest, four models and nomination. |
| RL-010 | Run Subtask B / Leader | P0 / BACKLOG / 12 Dec | Freeze and baseline release | Same digest, 50 Hard games each, save executed notebook and analysis. |
| RL-011 | IEEE report and viva / All | P0 / BACKLOG / 16 Dec | RL-009/010 | Reproducible figures, ≤8 main pages, real contributions and individual drills. |
