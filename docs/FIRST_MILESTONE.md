# RL-003 implementation proposal

Deliver a shared fixed-slot rollout adapter before either trainer depends on it. Start with one environment and a feedforward actor. Preserve the official initializer and environment defaults. Use `possible_agents` as the stable slot order and `env.agents` as the valid-action set. Return final pre-reset observations for survivors, a slot-level death mask, and a separate episode boundary/time-limit flag. Make global state an optional training-only field and never pass it to an actor.

1. Write deterministic tests with a two-step mock episode including an early death and truncation. Assert mask transitions, red/blue action coverage, and final observation before reset.
2. Test terminal loss targets against direct arithmetic. At a time limit add the final bootstrap value for a continuing live agent and stop recursion at reset. At actual elimination/death use zero bootstrap.
3. Run the same adapter in two short official environments and compare actions/observations under a fixed seeded sequence. Profile observation stacking and stepping.
4. Write a tiny rollout manifest and hand off the interface to separate value and policy worktrees. Record tests and reset semantics in the architecture.
5. Then implement VDN and MAPPO, prove both train and export on Easy/Hard, and add the QMIX mixer as a measured value variant.

Completion includes the interface, source tests, official environment smoke, and a recorded run. Multiprocessing and recurrence are later decisions. See [algorithm selection](ALGORITHM_SELECTION.md).
