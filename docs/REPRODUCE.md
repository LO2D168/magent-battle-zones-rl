# Reproduce the foundation

Place the instructor's three original inputs in the parent workspace. From this checkout on Windows PowerShell:

```powershell
$env:PYTHONPATH = 'src'
python -m battle_rl.course ..
python -m unittest discover -s tests -v
python -m compileall -q src scripts
```

Use Linux with g++ for the official ELF shared engine. For an existing Ubuntu 22.04 WSL checkout, run the commands below from the outer workspace. Keeping the venv on the Linux filesystem speeds up package installation.

```bash
cd /mnt/c/RL_BTL
python3 -m venv ~/.venvs/rl-btl
V="$HOME/.venvs/rl-btl/bin/python"
"$V" -m pip install -r magent-battle-zones-rl/requirements.txt
"$V" -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
mkdir -p ~/.venvs/rl-btl-build
cp -a vendor/battle_zones ~/.venvs/rl-btl-build/
"$V" -m pip install ~/.venvs/rl-btl-build/battle_zones
"$V" -m pip check
PYTHONPATH=magent-battle-zones-rl/src "$V" -m battle_rl.smoke --workspace . --ippo
```

The IPPO smoke imports original notebook definitions from SHA-verified local input. It runs short episodes and produces temporary actors. A source-faithful full reference uses `train_ippo` with the original `CFG` and seed 0 in both settings, exporting through `export_actor`; save the real run evidence and record resolved dependencies. Use the packaged evaluator for formal results.

On Kaggle use the project-generated notebook, authorized attachment, GPU and the verified image. Recheck `pip check`, GPU type and resolved package versions before the final run. Record the package snapshot and use immutable artifacts for freezing. See [verification record](VERIFICATION.md).
