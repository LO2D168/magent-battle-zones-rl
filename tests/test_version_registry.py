"""Check that version lineage, tracker links and evidence remain resolvable."""

import json
from graphlib import TopologicalSorter
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ROOT / "notebooks" / "submission" / "versions"


class VersionRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nodes = json.loads((VERSIONS / "registry.json").read_bytes())["nodes"]

    def test_lineage_and_components_form_a_dag(self):
        ids = {node["id"] for node in self.nodes}
        self.assertEqual(len(ids), len(self.nodes))
        graph = {}
        for node in self.nodes:
            parents = set(node["parents"]) | set(node.get("components", []))
            self.assertFalse(parents - ids, node["id"])
            graph[node["id"]] = parents
        self.assertEqual(set(TopologicalSorter(graph).static_order()), ids)

    def test_issue_index_covers_each_node(self):
        index = (VERSIONS / "README.md").read_text(encoding="utf-8")
        self.assertIn("local/value-issues", index)
        self.assertNotIn("magent-battle-zones-rl/issues/", index)
        for node in self.nodes:
            self.assertRegex(node["ticket"], r"^\d{2,}$")
            ticket = ROOT / "local" / "value-issues" / f"V-{node['ticket']}.md"
            if ticket.parent.is_dir():
                self.assertTrue(ticket.is_file(), node["ticket"])
                versions = re.search(r"^Versions: (.+)$", ticket.read_text(encoding="utf-8"), re.MULTILINE)
                self.assertIsNotNone(versions, node["ticket"])
                self.assertIn(node["id"], versions[1].split(", "))

    def test_evidence_and_historical_names(self):
        nodes = {node["id"]: node for node in self.nodes}
        baseline_run = "20261127-vdn-v0"
        self.assertIn("roadmap:V0", nodes["IQL-0"]["aliases"])
        self.assertIn("roadmap:V0-F", nodes["IQL-0-F"]["aliases"])
        owners = [node["id"] for node in self.nodes if baseline_run in node["run_ids"]]
        self.assertEqual(owners, ["V0"])
        for node in self.nodes:
            for run_id in node["run_ids"]:
                manifest = json.loads((ROOT / "runs" / run_id / "manifest.json").read_bytes())
                self.assertEqual(manifest["run_id"], run_id)
            if node.get("evaluation_report"):
                self.assertTrue((ROOT / node["evaluation_report"]).is_file(), node["id"])
