# Download and evaluate a trained actor

Use `models/value_based/<run-id>/` and `models/policy_based/<run-id>/` for team inference exports, for example `vdn_easy.pt` and `vdn_hard.pt`. Download them from the **specific completed Kaggle version** recorded by the algorithm owner. Keep training checkpoints (`*_state.pt`) and instructor baselines separate. Git preserves these directories in a fresh clone. Weights are ignored by default.

1. The owner records the family, run ID, training setting, Git SHA, Kaggle version URL, exact filenames and SHA-256 in the run manifest. Record the hashes from the original downloads. Give the other two members access to those saved outputs.
2. The family owner retrieves both actors into the matching directory and compares their hashes with the manifest. On PowerShell run `Get-FileHash -Algorithm SHA256 -LiteralPath <actor.pt>`. If the lead requests sharing a specific small trained actor in the private repo, stage that verified file by exact path. For larger actors keep the private Kaggle version as the download source.
3. In the [configured Linux environment](../docs/REPRODUCE.md), run the check below from the checkout. It loads the TorchScript actor and checks finite logits for batches of 1, 7 and 81. Replace the example path with the actual run.

   ```bash
   PYTHONPATH=src python -c "import sys, torch; from battle_rl.smoke import validate_policy; validate_policy(sys.argv[1], torch)" models/value_based/RUN-ID/vdn_hard.pt
   ```

4. For a local Hard evaluation, create `local/baselines.json` mapping each opponent label to its local file path. Run the command below. The official B run uses the frozen notebook and the nominated file's hash. A downloaded team actor is an evaluation input; formal A training starts in its own submitted notebook.

   ```bash
   PYTHONPATH=src python -m battle_rl.evaluation --starter ../starter_kit.ipynb --policy models/value_based/RUN-ID/vdn_hard.pt --baselines local/baselines.json --output local/results_B.json
   ```
