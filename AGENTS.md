# Battle-Zones project instructions

This private coursework repo studies the official Battle-Zones simulator under the Kaggle budget. Use English for tracked work and Vietnamese when communicating with the team lead.

## Ground rules

1. Course PDF and authorized updates govern submission. The original ZIP governs engine behavior and the original starter kit governs evaluation. See [verified requirements](docs/PROJECT_OVERVIEW.md) and [open questions](docs/OPEN_QUESTIONS.md).
2. Preserve simulator bytes, observation and evaluation semantics. Export an actor that consumes local observations only. Avoid instructor baselines in training, model selection or development tuning. Use no external pretrained weights.
3. Enforce and report a single 3,600-second training limit per notebook including both settings and learning-related selection. Ship executable source from one Git revision. Freeze both algorithm notebooks and the B evaluation before Subtask A closes.
4. Keep course assets, weights, credentials, raw replays and global agent state local. Share within the authorized team. Attribute every adapted source, disclose AI assistance and record actual individual contributions.
5. Keep changes surgical. Use explicit named manifests, preserve history and existing work, and avoid destructive Git commands. Use one writer per worktree and a separate branch/worktree per concurrent track.

## Workflow

- Resume the active task from [task board](docs/TASK_BOARD.md) and the matching handoff using [AI workflow](docs/AI_WORKFLOW.md). Validate Git state before trusting handoff notes.
- **Environment or policy interface** changes require [architecture](docs/ARCHITECTURE.md) and [reproduction](docs/REPRODUCE.md).
- **Experiment** work starts with a prediction in ideas, an immutable configuration and the [experiment protocol](docs/EXPERIMENT_PROTOCOL.md). Record run evidence before changing version/champion status.
- **Submission or freeze** work follows [submission checklist](docs/SUBMISSION_CHECKLIST.md). After freeze only authorized policy and baseline paths in the B configuration may change.
- Finish work with the narrowest relevant tests, exact outcomes, evidence references and a checkpoint for substantial milestones.
