"""Check each outgoing commit for report content requiring owner approval."""

import argparse
from pathlib import PurePosixPath
import subprocess


def git(*args):
    return subprocess.check_output(["git", *args])


def protected(path):
    file = PurePosixPath(path)
    return (
        file.parts[0].casefold() in {"report", "reports", "algorithm_reports"}
        or file.suffix.casefold() in {".pdf", ".doc", ".docx", ".tex", ".bib"}
        or (file.name.lower().startswith(("results_a", "results_b")) and file.suffix.lower() == ".json")
    )


def check(base, head, allowed):
    base, head = (git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").decode().strip()
                  for ref in (base, head))
    violations = []
    for commit in git("rev-list", f"{base}..{head}").decode().splitlines():
        paths = git("diff-tree", "--root", "-m", "--no-commit-id", "-r", "--no-renames",
                    "--diff-filter=ACMT", "--name-only", "-z", commit)
        for raw in set(paths.rstrip(b"\0").split(b"\0")) - {b""}:
            path = raw.decode("utf-8", "surrogateescape")
            if not protected(path) or path in allowed:
                continue
            if PurePosixPath(path).name == ".gitkeep" and git("cat-file", "-s", f"{commit}:{path}").strip() == b"0":
                continue
            violations.append(f"{commit[:12]}  {path}")
    return sorted(violations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Fetched remote ref or target branch for a new PR")
    parser.add_argument("head")
    parser.add_argument("--allow-report", action="append", default=[], metavar="EXACT_PATH",
                        help="Report whose outgoing content the repository owner explicitly authorized")
    args = parser.parse_args()
    violations = check(args.base, args.head, set(args.allow_report))
    if violations:
        parser.exit(1, "Owner approval required for outgoing report content:\n" + "\n".join(violations) + "\n")
    print("Outgoing report path check passed.")


if __name__ == "__main__":
    main()
