"""Compare the executable contents of frozen and executed Subtask B notebooks."""

import ast
import hashlib
import json
from pathlib import Path

ALLOWED_PATHS = {"POLICY_PATH", "BASELINE_DIR"}


def _canonical_cell(cell):
    source = "".join(cell["source"])
    if cell["cell_type"] != "code" or "baseline-paths" not in cell.get("metadata", {}).get("tags", []):
        return cell["cell_type"], source
    tree = ast.parse(source)
    names = set()
    for assignment in tree.body:
        if not isinstance(assignment, ast.Assign) or len(assignment.targets) != 1:
            raise ValueError("B configuration accepts two literal path assignments")
        target, value = assignment.targets[0], assignment.value
        if (
            not isinstance(target, ast.Name) or target.id not in ALLOWED_PATHS or target.id in names
            or not isinstance(value, ast.Constant) or not isinstance(value.value, str)
        ):
            raise ValueError("B configuration accepts only POLICY_PATH and BASELINE_DIR strings")
        names.add(target.id)
    if names != ALLOWED_PATHS:
        raise ValueError("Both path assignments are required")
    return cell["cell_type"], sorted(names)


def notebook_digest(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cells = data["cells"]
    source = [_canonical_cell(cell) for cell in cells]
    if sum(isinstance(content, list) for _, content in source) != 1:
        raise ValueError("Expected exactly one marked B path configuration cell")
    revision = data["metadata"]["battle_rl"]["source_revision"]
    payload = json.dumps([revision, source], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()
