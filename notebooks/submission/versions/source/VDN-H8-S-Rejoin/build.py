import argparse
import json
from pathlib import Path
import runpy
from textwrap import indent


HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / "VDN-H8-S-N3/build.py"))
ROOT = BASE["ROOT"]
VERSION = "VDN-H8-S-Rejoin-H50Self"
OUTPUT = ROOT / "local/versions" / VERSION / "kaggle"
replace_once = BASE["replace_once"]
control_notebook = BASE["control_notebook"]


def network_cell(source):
    rejoin_features = indent((HERE / "rejoin_features.py").read_text(encoding="utf-8").rstrip(), "    ")
    for old, new in (
        ('ALG_NAME = "vdn_h8_s_ht50self"', 'ALG_NAME = "vdn_h8_s_rejoin_h50self"'),
        ('Q_ARCHITECTURE = "local_risk_q_v2"', 'Q_ARCHITECTURE = "local_risk_q_v2_rejoin"'),
        ('        self.register_buffer("landing_distance", distances)',
         '        self.register_buffer("landing_distance", distances)\n'
         '        self.register_buffer("recovery_neighborhood", (distances <= 0.25).T.float().contiguous() / 25)'),
        ('    def forward(self, obs):\n        grid = obs.flatten(1, 2)',
         rejoin_features + '\n\n    def forward(self, obs):\n        grid = obs.flatten(1, 2)'),
        ('        return torch.cat((cells, summary,',
         '        rejoin = self.rejoin_features(grid, own_hp[:, :1], exposure)\n'
         '        return torch.cat((cells, summary,'),
        ('                          tactical.index_select(1, self.landing)), dim=2)',
         '                          tactical.index_select(1, self.landing), rejoin), dim=2)'),
        ('        self.risk_head = nn.Linear(32, 1)',
         '        self.risk_head = nn.Linear(32, 1)\n'
         '        self.rejoin_weights = nn.Parameter(torch.zeros(1, 5))'),
        ('        hidden = self.action_encoder(torch.cat((context, action), dim=2))\n'
         '        return q + self.action_head(hidden).squeeze(-1), hidden, action',
         '        hidden = self.action_encoder(torch.cat((context, action[..., :23]), dim=2))\n'
         '        rejoin_q = F.linear(action[..., 23:], self.rejoin_weights).squeeze(-1)\n'
         '        return q + self.action_head(hidden).squeeze(-1) + rejoin_q, hidden, action'),
    ):
        source = replace_once(source, old, new)
    return source


def build(output):
    notebook = control_notebook()
    source = network_cell("".join(notebook["cells"][11]["source"]))
    filename = "cell_11_network.py"
    compile(source, filename, "exec")
    notebook["cells"][11]["source"] = source.splitlines(keepends=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / filename).write_text(source, encoding="utf-8", newline="\n")
    path = output / f"A_value_based_{VERSION}.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the VDN-H8-S-Rejoin-H50Self notebook and §5 paste cell.")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    build(parser.parse_args().out)
