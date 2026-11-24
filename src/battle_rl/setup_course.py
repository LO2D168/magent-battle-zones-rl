"""Install the verified course ZIP from an authorized attachment in a clean build directory."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from battle_rl.course import extract, verify


def install(course_dir, requirements):
    course_dir = Path(course_dir)
    verify(course_dir / "starter_kit.ipynb")
    with tempfile.TemporaryDirectory(prefix="battle-rl-build-") as directory:
        destination = Path(directory)
        extract(course_dir / "battle_zones.zip", destination / "verified")
        target = destination / "build"
        shutil.copytree(destination / "verified/battle_zones", target)
        pip = [sys.executable, "-m", "pip", "install"]
        subprocess.run([*pip, "-r", str(requirements), str(target)], check=True)
