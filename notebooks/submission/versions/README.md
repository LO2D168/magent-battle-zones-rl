# Value research versions

Start with [the owner–Codex workflow](../../../docs/VERSION_WORKFLOW.md). The [registry](registry.json) lists each canonical ID, type, historical aliases, parents, controls, change to test, evidence status, run IDs and ticket key. Use one [edge card](edge-card.md) for each comparison, including separate comparisons in a grouped ticket.

## Current evidence

| Version | Code and run | Evaluation and improvement |
|---|---|---|
| V0 · instructor VDN | [Run manifest](../../../runs/20261127-vdn-v0/manifest.json) with archived notebook path and SHA-256. The comparison commit identifies a reference template. The execution source commit and completed version link are still pending. | [Evaluation](../../../reports/results/20261127-vdn-v0.md) · local ticket `V-01`. The owner can start a private improvement card from the recorded observations. |
| IQL-0 and IQL-0-F | Original research names `roadmap:V0` and `roadmap:V0-F`. Both use individual TD. | Await their own experiments. The VDN run belongs exclusively to V0. |

Keep the two A source notebooks and B evaluator at their established paths. For a new run, use the source SHA and notebook path in its manifest to recover that version of the code. Add the run ID to its node. The manifest resolves the completed Kaggle version, outputs and model hashes. Link each private evaluation and improvement record by edge and run. A single executable version can have many runs.

## Local research tickets

The registry's two-digit ticket key identifies an editable file in the ignored local tracker. For example, key 01 resolves to `local/value-issues/V-01.md`. Open `local/value-issues/README.md` on the research checkout to browse titles and starting blockers. The final freeze ticket accepts whichever eligible candidate the owner chooses.
