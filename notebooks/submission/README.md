# Notebook versions

| Team file | Starting code | Upstream |
|---|---|---|
| [A_value_based.ipynb](A_value_based.ipynb) | VDN, version 2 | [Instructor-linked Kaggle notebook](https://www.kaggle.com/code/kimanh2002/value-based-baseline) |
| [A_policy_based.ipynb](A_policy_based.ipynb) | MAPPO, version 2 | [Instructor-linked Kaggle notebook](https://www.kaggle.com/code/kimanh2002/policy-based-baseline) |
| [evaluation_B.ipynb](evaluation_B.ipynb) | Team B wrapper for the distributed starter kit's evaluator | [B protocol](../../docs/SUBMISSION_CHECKLIST.md) |

The A sources were retrieved from public Kaggle notebook version 2. Each file's `metadata.team_source` records the source identifier, version and SHA-256 of the UTF-8 notebook source returned by Kaggle. The team adds Easy/Hard wall-clock logs including export and a strict combined cap. The official evaluation cell is preserved. The distributed IPPO starter supplies the environment/evaluation reference used by the B wrapper.

## From the instructor's link to a submitted Kaggle version

1. The value owner opens the VDN link above and the policy owner opens the MAPPO link. Each uses **Copy & Edit** once to create a private team notebook for that family. Keep using that copy for successive versions. Enable a Kaggle GPU in **both** copies and check the attached inputs: `kimanh2002/battle-zones` and `kimanh2002/base-policy/PyTorch/state3/1`. Verify the setup prints the GPU and resolves `base_policy_hard.pt`.
2. Review the intended changes in the matching Git notebook. If edits start in Kaggle, bring the changed source cells back to the Git template before the formal run and keep draft outputs local. Commit the source. Run `python scripts/build_notebooks.py --revision HEAD` from the checkout. This packages files without training. Import the matching generated `A_*.ipynb` from `notebooks/generated/` into the **existing team copy** and recheck its inputs and accelerator. The first generated code cell prints the commit. B separately embeds the shared evaluation source.
3. Run smoke training and experiments **on Kaggle**. Use `SMOKE_TEST=True` for short training and check that both exported actors reload. The flag shortens training only; §9 still runs the full official matrix when executed. For the selected formal source set `SMOKE_TEST=False` in the reviewed configuration, rebuild and import that revision, then **Save Version → Save & Run All (Commit)** in a fresh Kaggle run. Verify the saved version finished and recorded Easy, Hard and total training time.
4. Record the **direct URL of that completed team version** and its Git SHA. Check all six rows have `status=evaluated`, download both inference actors and the family JSON from Output, then give the report owner the version URL and run record. Repeat for the other family. The lead combines the JSONs, verifies all four actors and names the exact B nominee. [Course submission instructions](https://github.com/kanh2002/magent-battle-zones-marl#subtask-a-submission--8-dec-2026) · [Team freeze checklist](../../docs/SUBMISSION_CHECKLIST.md)

## Cell map for A_value_based and A_policy_based

Section headings are the navigation keys in both Kaggle editors. The numbers in parentheses are zero-based **source** cell indices in instructor v2, counting Markdown; packaging inserts a revision cell. The course fixes the environment, execution observations, evaluation functions, seeds, metrics and export interface. The team also preserves the complete helper, validation and official-results cells so both families use the same measurement path. [Instructor's implementation boundaries](https://github.com/kanh2002/magent-battle-zones-marl#implementation-boundaries)

| Kaggle section (source code cell) | Owner and edit boundary |
|---|---|
| Title (0, Markdown) | Algorithm owner documents method, changes and attribution. Preserve the course requirements. |
| §1 Environment Setup (2) | Algorithm owner verifies the authorized dataset and dependencies. Adjust installation paths if needed. Preserve the distributed simulator and its dynamics. |
| §2 Imports and Utilities (4, 5) | Add training dependencies and logging as needed. Preserve the supplied policy wrappers, sampling, team slots and observation stacking in cell 5. Keep the local actor input and the official seed setup intact. |
| §3 Official Evaluation (7) | **Course-protected.** Keep the evaluator cell intact, including `run_episode`, `evaluate`, `EVAL_SEED=20261216` and metric definitions. Both owners review this boundary. |
| §4 Experiment Configuration (9) | **Family owner edits.** Configure smoke mode, fixed training seeds, opponent pool/curriculum and Easy/Hard allocation. Preserve the combined 3,600-second limit. The starter's 25/30 minutes leaves a buffer. The staff model is the sole external-weight exception for training opponent or initialization; disclose any use. |
| §5 Network Architecture (11) | **Value owner:** local Q-network, mixer and Q-to-logits export. **Policy owner:** actor, training-only centralized critic and actor export. Architectures may change within the assigned family. Every exported actor maps local float32 `(N,13,13,7)` to `(N,21)` logits. |
| §6 Learning / Policy Optimization (13) | **Value owner:** replay, exploration, targets, value decomposition and TD loss. **Policy owner:** rollouts, advantage estimation, policy/value losses and optimizer. Both may change training-only reward shaping and hyperparameters. Keep global training information out of actor inference. |
| §7 Train Easy and Hard (15) | Family owner may adapt learner calls and add training logs. Train two actors in this Kaggle run; retain separate phase timings, combined wall clock, cap enforcement and both exports. Keep evaluation outside training time. |
| §8 Policy Export and Validation (17) | Team retains the supplied TorchScript reload and shape/finite-output check for both actors. Put additional tests in a separate cell. Submit inference files `<algo>_easy.pt` and `<algo>_hard.pt`. |
| §9 Performance Evaluation (19) | Team retains the official call matrix and JSON writer. Play Random (seed 928 in v2) and Staff Base in each pairing: Easy→Easy 20, Hard→Hard 50, Easy→Hard 50 **per opponent**. Transfer uses the Easy actor as exported. A pending Staff Base row is incomplete. |
| §10 Training Diagnostics (21) | Family owner can add learning curves and logging. Report owner checks plot labels, run provenance and interpretation, and can propose figures. Label training metrics separately from the six official evaluation rows. |

The report owner works from saved Kaggle outputs and run records; changes to training or the official score path stay with the algorithm owners under review. For B, use the separate frozen evaluator with its authorized ZIP and original starter input. After the A freeze only `POLICY_PATH` and `BASELINE_DIR` in B's marked configuration cell may change.
