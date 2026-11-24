# Codex and Antigravity continuation

Open the inner Git checkout as the workspace. The outer folder holds course assets and artifacts. The canonical project instructions are `AGENTS.md`. `GEMINI.md` is a pointer to the same file for surfaces that use Gemini-style instructions.

The existing global registry is `C:\Users\mayti\.agents\registry.json`. The entry `rl-btl` is registered as active, tier 1. Its root is the inner Git checkout. That path lies outside automatic onboarding roots, so the existing explicit command was used:

```powershell
python C:/Users/mayti/.agents/automation/workspace_lifecycle.py register C:/RL_BTL/magent-battle-zones-rl --id rl-btl
python C:/Users/mayti/.agents/automation/workspace_lifecycle.py list --tier 1
python C:/Users/mayti/.agents/automation/install_hooks.py --status
```

Existing configuration files are `C:\Users\mayti\.codex\config.toml`, `C:\Users\mayti\.codex\hooks.json` and `C:\Users\mayti\.gemini\config\hooks.json`. No hook configuration edits were required. The Codex hook maps SessionStart, UserPromptSubmit, PostToolUse, PreCompact, PostCompact, PostModelRequest, Stop, Interrupt and SessionEnd. The Antigravity adapter maps SessionStart, PreInvocation, PostToolUse, PostInvocation and Stop. Its installed hook file exposes those events. Semantic algorithm milestones, experiment interpretation and exact next actions require an agent-authored update. Event availability may vary by client.

The shared engine writes technical state under `C:\Users\mayti\.agents\state\rl-btl\technical\`. Use the existing `cross-harness-checkpoint` and `cross-harness-resume` skills. Semantic handoffs use ignored `docs/agent/HANDOFF.md` in a single checkout. If multiple worktrees become active, use shared `state/rl-btl/<task-id>.md`. Keep source and experiment data in Git and authorized artifacts. Separate branches and worktrees for concurrent writing. Verify exact root, branch, status, commit and active task before taking action. An uncommitted or ignored file must be inspected at its recorded worktree path.

## Demonstrated integration

- Explicit registration succeeded. The installed Codex and Antigravity adapters each resolved `rl-btl` via a synthetic SessionStart and returned a recovery pointer.
- The Codex adapter wrote an initial snapshot, updated it on two distinct task prompts (value and policy), and persisted an interrupted status. Fresh local adapter sessions recovered the project. The semantic files and uncommitted scaffold persisted.
- The ML-BTL registry entry and technical index hashes were unchanged by the probe. Git status was identical before and after the hooks.
- Antigravity CLI v1.3.0 read the actual project instructions and ignored handoff in plan mode and reported task RL-001 and branch main. Its 25 s timeout returned that response with the turn still in progress. Codex CLI v0.146.0 started in the correct checkout but its configured model was rejected for the CLI account. The Codex adapter recovery test passed.
- The global automation suite under the desktop sandbox reported 27 passes, a case-sensitive sandbox path mismatch in the relocation fixture and exit 128 in the independent-clone fixture's local Git push. The targeted RL-BTL adapter and isolation probes passed. No shared automation source changed.
- To check end-to-end delivery in a desktop client, open the inner path in a fresh Codex chat or Antigravity workspace. Ask it to locate the ignored handoff, report task and branch, read `AGENTS.md`, and stop before editing. Compare new entries in `technical/index.json`.

For each substantial change, update run and version evidence first, then save the semantic handoff with path, branch, revision, objective, tested commands, risks, worktree owner and one next action. Preserve active process details if a run remains live. Review significant algorithm decisions independently using the same task and evidence.
