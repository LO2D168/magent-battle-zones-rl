# Local value-track issues

Manage value research tickets in `local/value-issues/`, which Git ignores. Start at its README and use the registry's ticket key to find the file. Keep issue bodies, discussion, assignments and dependency links on this machine. Use GitHub for these research tickets only if the owner explicitly changes this decision.

1. Check the registry and local index before creating a ticket. Adapt the local `template.md`, choose the next unused numeric key, and write one file named `V-<key>.md`. Add the entry to the local index and associate its version IDs in the registry.
2. For planning several tickets, show the owner the deliverables and starting blockers. Link actual blockers by local filename. Record controls needed for training separately from blockers that prevent work from starting.
3. Work can start when the ticket is open, unassigned and its blockers are closed. Set Assignees when claiming it. Use `ready-for-agent` or `ready-for-human` to indicate who can progress it.
4. Update the checkboxes and discussion in that ticket. Record the run, evidence level, owner's decision and next edge or quota debt. Set Status to CLOSED when the ticket's disposition is documented. The original import is a recovery snapshot; edit the Markdown files for current state.
