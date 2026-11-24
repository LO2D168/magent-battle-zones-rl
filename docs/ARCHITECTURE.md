# Architecture

```mermaid
flowchart LR
    course["Official ZIP and starter kit"] --> gate["Hash gate"]
    gate --> sim["Immutable Battle-Zones engine"]
    gate --> evaluator["Official evaluation functions"]
    sim --> rollout["Rollouts and fixed alive slots"]
    rollout --> trainers["VDN / QMIX and MAPPO trainers"]
    trainers --> export["Local observation TorchScript actor"]
    export --> evaluator
    evaluator --> runs["Run records and results JSON"]
    trainers --> runs
    runs --> report["Version reports and IEEE report"]
```

```mermaid
sequenceDiagram
    participant E as Environment
    participant A as Shared actor or Q network
    participant L as Learner
    E->>A: Local observation batch for one team
    A->>E: One action per alive slot
    E->>L: Rewards, masks, terminations, truncations and optional state
    L->>A: Parameter update
    Note over A,L: Export includes the actor or Q network only
```

| Module | Responsibility and interface | Dependencies | Verification |
|---|---|---|---|
| `battle_rl.course` | `verify`, `extract`, `verify_tree`, `starter_namespace` | Standard library for integrity, installed course/PyTorch for evaluation | Hash and byte equality, safe paths, exact cell loading |
| `battle_rl.evaluation` | `evaluate_a`, `evaluate_b`, `score_b` | Official starter functions | Matrix roles, counts, seeds and formula |
| `battle_rl.budget` | `TrainingBudget.can_start` and `finish` | Monotonic clock | Clock injection, reserve and overrun |
| `battle_rl.smoke` | Runtime API checks and `validate_policy` | Installed immutable simulator and PyTorch | Reset, symmetry, random episode, traced starter actor |
| `battle_rl.freeze` | `notebook_digest` with two marked literal paths | Standard library | Cell hash and config-only changes |
| Shared rollout and buffers (planned) | Fixed numerical slots, live action dispatch, per-agent terminal and episode boundary, final pre-reset observations and state | PettingZoo, NumPy, PyTorch | Dead slots, termination, replay, GAE |
| Value-based trainer (planned) | `train(kit, budget, output_dir, seed, easy_deadline)`, target networks and a masked monotone mixer | Replay and shared local Q network | TD targets, masking, monotonicity, gradients, export |
| Policy-based trainer (planned) | Same train contract, centralized critic and shared actor | Rollouts and critic | Masked GAE, clipped PPO, critic and gradient checks |
| Notebook and evidence scripts | Build from one tracked revision, validate artifacts, group manifest metrics | Git and standard library, PyTorch for model QA | Notebook JSON, source SHA, freeze diff and CI |

Course files, simulator sources, heavyweight artifacts and the personal learning directory are siblings of the Git checkout. Docs and lightweight evidence carry the decisions. The ML-BTL reference contributed registered ideas, manifest-derived rows, source verification, champion tracking and independent worktree review patterns.
