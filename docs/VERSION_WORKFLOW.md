# Working with research versions

Use this workflow to propose, implement, compare or retire a value-track research edge. The [registry](../notebooks/submission/versions/registry.json) preserves the design lineage. The [version index](../notebooks/submission/versions/README.md) explains how to locate each local ticket. Policy and paper owners keep the independent schedules in the [team workflow](ARCHITECTURE.md). The value owner makes predictions, approves scope, interprets results and chooses the next edge. Codex helps check reasoning, implement the approved change and rehearse the defense.

## Training version gate

1. Record the approved algorithm, training configuration and combined version name together. `H100` denotes 100% heuristic opponents in names such as `VDN-H8-H100`. Keep historical names for existing Kaggle evidence.
2. For a configuration-only version, compare the notebook source cells against its control and require exact matches outside §4 **Experiment Configuration**. Record the combined name in the version record or §4. If the configuration needs a new network or learner interface, get the owner's approval for a separate algorithm change.
3. Verify the seed is set before each learner is created and that each setting starts with fresh weights, optimizer and replay. Exclude weight imports, warm starts and resume from earlier runs. The configured opponent policy serves its approved role independently of learner initialization.

## Start an edge

1. Find the node by its canonical ID. Read its parent, direct control, single change and correctness gate. A parent identifies design ancestry. A control identifies the configuration actually compared. An issue dependency identifies work that must finish before that ticket can start. For an interaction, record all direct controls and their runs.
2. Copy the [edge card](../notebooks/submission/versions/edge-card.md) into `local/versions/<version-id>/<edge-id>/card.md` using a filesystem-safe slug. Link it from the local daily record. Reserve a run ID per execution. If an ID is new, add its row and ask about any design conflict before changing existing meanings. A design can enter the registry immediately.
3. **Owner predicts first**, in Vietnamese if preferred. Write 5–10 lines identifying the observed problem or theoretical motivation, the one component to change, expected metric and direction, mechanism, and a situation where the child could lose. Codex waits for the owner's words, then checks the formula, primary source, leakage, masks and terminal semantics, supplies a counterexample and asks what result would falsify the claim.
4. **Owner approves the exact comparison.** Pin parent and control run IDs, held-fixed inputs, seed streams, opponent suite, budget, primary metric and acceptance rule before observing results. For a root, record why a parent or control is inapplicable. A missing comparator on a non-root is a blocker for comparative claims. Each grouped issue may contain several edges. Approve, implement and review one edge at a time. A final package can change multiple factors if the card limits the claim to the package.

## Source attribution

1. In the edge card and development report, cite each paper that informed the change. Record the authors, title, publication year or preprint version, a DOI or primary-source link, and the section, equation or component used. Cite an inherited method where the report explains it and describe the source of a configuration-only comparison using its local evidence.
2. Describe how the project adapts the cited technique, including any assumptions and the scope tested here. Record the owner's stated motivation and design decision and disclose Codex's actual contribution. Leave unconfirmed human statements open.
3. Before marking the implementation documented, check that every paper-derived change has a citation beside its rationale and that the card and report agree on the cited mechanism. Link local run evidence separately when results become available.

## Test and measure

1. Start with a hand-worked example, scenario or unit test matching the registry gate. Use the [section map](../notebooks/submission/README.md) for notebook edits. Codex shows the scoped diff and explains how the owner can check the changed computation. Preserve the protected evaluator, seeds, metrics, local actor inputs and export path.
2. For trainable edges, smoke-train in the team Kaggle GPU copy. Check rollout, replay, finite updates and reload of both actors. A smoke pass supports an execution claim. Screen against the direct control on a development suite. Keep validation opponents and seeds held out, and reserve official evaluation for the course run.
3. Match seed schedules and split environment, model initialization, exploration and opponent RNG streams. Log Easy and Hard separately, GPU, replay samples, optimizer updates and elapsed time. For throughput-sensitive changes compare at the same wall time **and** at equal environment steps, reporting optimizer updates or matching them when the question requires it. Report AUC on the corresponding axis, final score and W/D/L. For guidance, record advice exposure and agreement separately on live exploratory decisions. Other relevant metrics include snapshot mix, idle/rejoin, latency and steps/minute.
4. Promote a screening result only after paired-seed confirmation. Record per-pair differences, uncertainty, held-out opponents, failure examples, and the budget available. A gain on just one seed stays preliminary. If time-matched improvement disappears at matched steps, attribute the observed gain to throughput where supported. If equal-step gains disappear under the time limit, record the cost when considering the formal A run.

## Experimental scoring

1. Keep the six [Subtask A](https://github.com/kanh2002/magent-battle-zones-marl/blob/main/description/main.tex#L249-L274) rows for each run. Record Easy→Easy (20 episodes), Hard→Hard (50) and Easy→Hard (50) against both Random and Staff Base. Use the official evaluator and seeds. Report win, draw and loss rates, kill and death percentages and K/D for each row. This is the A evidence table.
2. Score each opponent with [`score_b`](../src/battle_rl/evaluation.py#L54) using `0.8 * (win + 0.5 * draw) + 0.2 * (kill_pct - death_pct + 100) / 200`. Win and draw are fractions, and kill and death are percentages on 0–100. Use unrounded inputs. K/D and episode length are diagnostic metrics outside the formula. Retire any composite that weights episode length or survival separately from the assignment formula.
3. When screening with Subtask A results, label `100 * score_b` for the Staff Base rows on the Hard map as **Staff Hard proxy (/100)**. Report Hard→Hard and Easy→Hard separately. Use the intended actor's row for ranking. Record the source run, direct control, opponent and seeds. Describe a mean across algorithms as a comparison of the tested configurations and apply the pairing and confirmation rules above.
4. For the [official Subtask B score](https://github.com/kanh2002/magent-battle-zones-marl/blob/main/description/main.tex#L297-L320), use the nominated frozen actor as red and each released baseline as blue for 50 Hard episodes with official seeds. Average the per-baseline scores equally. Record `results_B.json`, the baseline list and the nominated actor. The published formula contributes `25 * S_B` points to the course grade, subject to the instructor's grading rules.

## Interpret and choose

The owner reads the logs first and records three observations: what matched the prediction, what contradicted it and what could confound the comparison. Inspect one failing replay or diagnostic scenario. The owner explains the problem, mechanism, evidence, limit and decision in their own words. Codex then challenges the strongest alternative explanation, asks one or two viva questions and follows up on the answer. Save both voices in the private card. Codex leaves unanswered human fields open.

Select **KEEP**, **MODIFY**, **DEFER** or **REJECT_FOR_MAINLINE**, give the reason and record a next edge or concrete blocker. For a modified hypothesis create a new card linked to the earlier attempt. Promote an anchor explicitly by its version, configuration, source SHA and run. Keep every ID and every prior run, including rejected and quota-deferred attempts. A closed issue records its disposition. Confirmation requires linked empirical evidence.

| Stage | Evidence needed |
|---|---|
| UNSPECIFIED → SPEC_READY | Exact change, comparator, hypothesis and a test that could refute it |
| UNIT_PASS → SMOKE_PASS | Actual passing correctness checks, then a successful Kaggle training smoke for trainable edges |
| SCREENED → CONFIRMING → CONFIRMED | Matched development comparison, paired follow-up underway, then completed confirmation with uncertainty |
| BLOCKED / DEFERRED_QUOTA | Missing dependency or estimated budget debt, plus the condition for resuming |
| MODIFY / REJECTED_BY_EVIDENCE | Referenced failed gate or measured evidence and owner decision |

Record design maturity separately from evidence. A new specified node starts at `SPEC_READY / UNTESTED`. A theory, scenario, profile or unmaterialized alias can finish its ticket at its applicable gate. The historical course V0 has an executed notebook and partial provenance. Keep its observed rows and identify missing artifacts individually.

## Choose experiments from the graph

- Start learner comparisons with the VDN starter and independent IQL control. Course `V0` owns the recorded instructor run. The source roadmap's `V0/V0-F` map to `IQL-0/IQL-0-F`. Audit target, normalization, reward and protocol before treating course V0 as a V1 control. V7-PE has two direct controls, V7 and V2-PE.
- Work on heuristic scenarios alongside learners. A checked H4, H5 or H8 candidate may enter early G/O trials under its actual ID, weights and SHA. Compare B0, +G, +O and +G+O with that candidate fixed. For G, evaluate its value as a tactical adviser during exploration. For O, it controls the opposing team. Select H10 from the measured effects for its intended role. H9 is optional.
- Test L separately where the question requires it. Choose reward, target, architecture, replay, exploration and systems changes on a named anchor. Open research begins with an exact specification. Advance only preregistered interactions and named assemblies supported by their constituent evidence. Coverage means giving every ID a question and a disposition.
- Freeze the chosen **value** candidate from its own reachable SHA using the [submission checklist](SUBMISSION_CHECKLIST.md). Rebuild, run from scratch with smoke off, and record the completed Kaggle version, both actors, six evaluated rows and family JSON. Formal A allows 3,600 seconds total training across Easy and Hard. Screening the entire graph is never a condition for freezing an eligible candidate.

## Tactical advice during exploration (G)

H scores available actions from a live agent's local observation. For example, a recovery tactic can favor several moves leading toward a safe zone. In ordinary exploitation the learner chooses its greedy Q action. On an epsilon exploration draw, the learner samples from a distribution. With advice off, use the control's uniform exploratory distribution on exactly the same action set (all 21 actions in the starter). With advice on, use this proposed rule:

```text
p_H      = softmax(H_scores / T) on the control's available actions
p_explore = (1 - w) * uniform + w * p_H
action    = sample(p_explore)
```

Pin the scorer's scale and a finite temperature T > 0. Choose 0 < w < 1 for an advised trial; w = 0 recovers the exploration control. Subtract the maximum available score before exponentiating. Every available action keeps probability at least (1 - w) / number_available. Flat scores or absent advice give uniform exploration. Skip dead or empty slots using the control's handling. H ranks tactics without changing which actions are available. For two available actions, an adviser distribution of 90% / 10% and w = 0.75 yields 80% / 20% on exploratory draws. These numbers illustrate the rule; preregister the actual strength for each experiment.

- **V3 / G-agent.** Offer advice per live exploratory decision. To compare the timing of advice, sample an on/off gate independently per decision in G-agent and once for the team per episode in G-episode. In either mode, each exploring agent samples its own action. Match epsilon, adviser, strength, temperature and measured exposure across the timing comparison. V3-G4 can schedule strength or exposure while retaining the uniform floor.
- **Learning and export.** Replay stores the executed action and resulting transition. Record whether advice was offered, its weight, and whether the action agreed with a top-ranked suggestion. Track ties or flat/no-advice cases separately. H supplies neither a target nor a loss in G. The exported G actor uses local Q alone. V5a (demonstration loss) and V5b (inference-time residual) remain separately named optional ablations; enabling either changes the experiment.
- **Gate before training.** Check w = 0 and flat scores against uniform, normalization, the probability floor, behavior with one available action and slots with no action. With a fixed two-action distribution, use controlled sampling draws to exercise both following and declining the same advice. At epsilon = 0, perturbing H must leave the behavior action unchanged. Hold the transition and networks fixed and check that changing H leaves the TD target and exported logits unchanged. During screening, compare learning AUC, held-out score, action coverage and runtime against B0 at matched epsilon. Agreement describes behavior; the matched run estimates learning benefit.

## Compare V4 and V5a against a pinned teacher

V4 is the G/O/L control. Save the frozen opponents used in each setting with their snapshot IDs, availability, and content hashes. V5a uses that V4 pool and the same episode-level sampling rule. Record the realized exposure, since different policies can change episode lengths under the time limit.

Score the learner's live, pre-action local observations with the same pinned teacher in both arms. Store its supported actions separately from the executed action, reward and terminal mask. V4 gives the teacher loss zero weight. V5a adds a fixed positive margin-loss weight throughout training. Accept any action supported by the teacher's tie rule and skip observations without a preference. Export the local learned actor. Compare it with standalone H8 on common held-out seeds. Report agreement on fixed H8 trajectories and on learner trajectories, formation and execution of multi-direction attacks, win/draw/loss, and survivor difference.

## Record the source and evidence

| Record | Location |
|---|---|
| Design, line of descent, direct controls, run IDs, disposition | [Version registry](../notebooks/submission/versions/registry.json) and the linked issue |
| Runnable source for an execution | Full reachable Git SHA and family notebook path. Use the existing packager at that revision to reconstruct it. Record the private Kaggle completed version URL separately. |
| Immutable execution-specific evidence | One [run manifest](../runs/README.md) per attempt. Add the version ID, edge ID, code SHA, parent and control run IDs. Each rerun gets a new ID. |
| Raw outputs, both actors and their hashes | `outputs/<run-id>/` for the executed notebook, JSON and logs; `models/value_based/<run-id>/` for downloaded actors. Hash the exact files and link them from the manifest. |
| Evaluation, improvement proposal and understanding | `local/versions/<version-id>/<edge-id>/evaluation.md` and `improvement.md`. Evaluation links actual runs. Improvement links the evaluation, decision and proposed child. Record signed-off report paths only when the owner identifies a report for publication. |

The [issue guide](VERSION_ISSUES.md) covers triage, dependencies and the next available ticket. Follow the [publication rule](../AGENTS.md#ai-publication-rule) for private material in any outgoing content.

A short evaluation record names the version and exact control runs, links the raw evidence, gives the paired result under each budget, and records the owner's observations and limitations. Its paired improvement record cites that evaluation, identifies one observed failure, proposes one child or modification and states the prediction, falsifier and next gate. A new card begins when the owner approves the edge. For the existing V0 intake the published evaluation already has a stable path and its local improvement record is `local/versions/V0/baseline-intake/improvement.md`.
