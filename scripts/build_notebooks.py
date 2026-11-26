"""Package the tracked project source from one Git revision into Kaggle notebooks."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import subprocess

TEMPLATES = ("A_value_based.ipynb", "A_policy_based.ipynb", "evaluation_B.ipynb")
ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def build(revision, out, templates=TEMPLATES):
    commit = git("rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip()
    archive = git("archive", "--format=zip", commit, "src", "requirements.txt")
    encoded = base64.b64encode(archive).decode("ascii")
    out.mkdir(parents=True, exist_ok=True)
    for name in templates:
        template = json.loads(git("show", f"{commit}:notebooks/submission/{name}"))
        bootstrap = f"""# Source tracked at Git commit {commit}
import base64
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import zipfile

source_revision = {commit!r}
source_archive = base64.b64decode({encoded!r})
if hashlib.sha256(source_archive).hexdigest() != {sha256(archive).hexdigest()!r}:
    raise ValueError("Embedded source archive integrity check failed")
source_dir = Path(tempfile.mkdtemp(prefix="battle-rl-source-"))
with zipfile.ZipFile(io.BytesIO(source_archive)) as bundle:
    bundle.extractall(source_dir)
sys.path.insert(0, str(source_dir / "src"))
"""
        if "team_source" in template["metadata"]:
            # The course A notebooks already contain their complete training source.
            template["cells"].insert(1, {
                "cell_type": "code", "id": "team-revision", "metadata": {},
                "execution_count": None, "outputs": [],
                "source": [f'print("Training source revision: {commit}")'],
            })
        else:
            template["cells"][1]["source"] = bootstrap.splitlines(keepends=True)
        template["metadata"]["battle_rl"] = {"source_revision": commit}
        (out / name).write_text(json.dumps(template, indent=1) + "\n", encoding="utf-8")
    return commit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--notebook", choices=TEMPLATES, help="Package only the specified notebook")
    parser.add_argument("--out", type=Path, default=ROOT / "notebooks/generated")
    args = parser.parse_args()
    templates = (args.notebook,) if args.notebook else TEMPLATES
    commit = build(args.revision, args.out, templates)
    print(f"Packaged {', '.join(templates)} from {commit}")


if __name__ == "__main__":
    main()
