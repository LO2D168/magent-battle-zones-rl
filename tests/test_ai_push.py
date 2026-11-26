import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ReportPublicationTests(unittest.TestCase):
    def test_approval_covers_exact_path_and_intermediate_commits(self):
        checker = Path(__file__).resolve().parents[1] / "scripts/check_ai_push.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def git(*args):
                return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

            def check(*allowed):
                return subprocess.run([sys.executable, str(checker), base, "HEAD", *allowed],
                                      cwd=root, capture_output=True, text=True)

            git("init", "-q")
            git("config", "user.name", "Fixture")
            git("config", "user.email", "fixture@example.invalid")
            git("commit", "-q", "--allow-empty", "-m", "base")
            base = git("rev-parse", "HEAD")
            report = root / "reports/results"
            report.mkdir(parents=True)
            (report / ".gitkeep").touch()
            git("add", "--", "reports/results/.gitkeep")
            git("commit", "-qm", "Add empty directory")
            self.assertEqual(check().returncode, 0)
            draft = report / "draft.md"
            draft.write_text("Test fixture", encoding="utf-8")
            git("add", "--", "reports/results/draft.md")
            git("commit", "-qm", "Add fixture report")
            draft.unlink()
            git("add", "-u")
            git("commit", "-qm", "Remove fixture report")
            self.assertEqual(check().returncode, 1)
            self.assertEqual(check("--allow-report", "reports/results/other.md").returncode, 1)
            self.assertEqual(check("--allow-report", "reports/results/draft.md").returncode, 0)
