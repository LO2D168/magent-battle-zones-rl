"""Integrity checks and local extraction for the original course inputs."""

import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import zipfile

HASHES = {
    "description.pdf": "b0373e903150abe652cc53229c4be1dfc66c2e9618a6bce223cc7b619e017fec",
    "battle_zones.zip": "578abf8d74dbf4fb100d21c827afec1bd47cbe509a011a7c920feaee229117b3",
    "starter_kit.ipynb": "b051bc1c0188dbca433033b506de6c4a61bda985ea9f7437c1c38407c49bb9c7",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, name=None):
    path = Path(path)
    actual = sha256(path)
    if actual != HASHES[name or path.name]:
        raise ValueError(f"Course input hash mismatch: {path} ({actual})")
    return actual


def package_files(archive):
    """Return the original package payload, omitting macOS metadata."""
    seen = set()
    for item in archive.infolist():
        parts = PurePosixPath(item.filename).parts
        if parts and (parts[0] == "__MACOSX" or parts[-1] == ".DS_Store"):
            continue
        if (
            not parts or parts[0] != "battle_zones"
            or ".." in parts or "\\" in item.filename or ":" in item.filename
            or stat.S_ISLNK(item.external_attr >> 16)
        ):
            raise ValueError(f"Unexpected archive entry: {item.filename!r}")
        if item.is_dir():
            continue
        key = tuple(x.casefold() for x in parts)
        if key in seen:
            raise ValueError(f"Duplicate archive entry: {item.filename!r}")
        seen.add(key)
        yield item, Path(*parts)


def verify_tree(archive_path, vendor):
    """Check every source member byte-for-byte, plus absence of extra source files."""
    verify(archive_path, "battle_zones.zip")
    vendor = Path(vendor)
    with zipfile.ZipFile(archive_path) as archive:
        members = list(package_files(archive))
        for item, relative in members:
            path = vendor / relative
            if path.is_symlink() or not path.is_file() or path.read_bytes() != archive.read(item):
                raise ValueError(f"Course package member differs: {path}")
        expected = {path for _, path in members}
        actual = {
            path.relative_to(vendor)
            for path in (vendor / "battle_zones").rglob("*")
            if (path.is_file() or path.is_symlink()) and "__pycache__" not in path.parts
        }
        if actual != expected:
            raise ValueError(f"Unexpected course files: {sorted(actual - expected)}")
    return len(members)


def extract(archive_path, vendor):
    verify(archive_path, "battle_zones.zip")
    vendor = Path(vendor)
    destination = vendor / "battle_zones"
    if destination.exists():
        return verify_tree(archive_path, vendor)
    vendor.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=vendor) as staging:
        with zipfile.ZipFile(archive_path) as archive:
            for item, relative in package_files(archive):
                target = Path(staging) / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
        (Path(staging) / "battle_zones").rename(destination)
    return verify_tree(archive_path, vendor)


def starter_namespace(path, *, ippo=False, device=None):
    """Load exact course policy/evaluation definitions from a verified local notebook."""
    import random
    import time

    import battle_zones as bz
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F

    verify(path, "starter_kit.ipynb")
    cells = json.loads(Path(path).read_text(encoding="utf-8"))["cells"]
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    namespace = dict(bz=bz, np=np, torch=torch, nn=nn, F=F, time=time, DEVICE=device)

    def seed_everything(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    namespace["seed_everything"] = seed_everything
    for index in (8, 10, 12, 13) if ippo else (8, 10):
        source = "".join(cells[index]["source"])
        if index == 10:
            statements = ast.parse(source).body
            demo = statements[-1]
            if not isinstance(demo, ast.For):
                raise ValueError("Official evaluation cell layout differs")
            source = "".join(source.splitlines(keepends=True)[:demo.lineno - 1])
        exec(compile(source, f"starter_kit.ipynb:cell-{index}", "exec"), namespace)
    return namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    for name in HASHES:
        print(f"{verify(args.workspace / name)}  {name}")
    count = extract(args.workspace / "battle_zones.zip", args.workspace / "vendor")
    print(f"Verified {count} unmodified Battle-Zones package files")


if __name__ == "__main__":
    main()
