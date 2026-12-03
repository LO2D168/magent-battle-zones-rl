import argparse
import ast
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path

import battle_zones as bz
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build_h8_only import ALGORITHMS, OUTPUT, PROTOCOLS


def source(notebook, index):
    return "".join(notebook["cells"][index]["source"])


def check_source(notebook, reference, network, learning, protocol, slug):
    assert len(notebook["cells"]) == len(reference["cells"])
    protected = set(range(len(reference["cells"]))) - {9, 11, 13}
    assert all(notebook["cells"][index] == reference["cells"][index] for index in protected)
    learner_protocol = "HT100" if protocol == "HT100" else "HT50Self"
    assert source(notebook, 11).replace(f'{slug}_{learner_protocol.lower()}"', f'{slug}"', 1) == network
    if protocol == "HT100":
        assert source(notebook, 13) == learning
    else:
        parsed = {node.name: ast.dump(node) for node in ast.parse(source(notebook, 13)).body
                  if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        original = {node.name: ast.dump(node) for node in ast.parse(learning).body
                    if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        assert set(parsed) - set(original) == {"self_play_actions"}
        assert {name for name in original if parsed[name] != original[name]} == {"train_one_setting"}
        assert "self_play_actions(online, blue_obs)" in source(notebook, 13)


def check_sampler(ns, protocol):
    sample = ns["make_opponent_sampler"]
    heuristic = ns["heuristic_policy"]
    assert heuristic is not None
    expected = {
        "HT100": {"heuristic": 1.0},
        "HT50Self": {"heuristic": 0.5, "self_play": 0.3, "random": 0.2},
        "H50Self50": {"heuristic": 0.5, "self_play": 0.5},
    }[protocol]
    for seed in (123, 456):
        rng = sample(seed)
        replay = sample(seed)
        counts = Counter()
        for _ in range(10_000):
            name, opponent = rng()
            assert name == replay()[0]
            counts[name] += 1
            if name == "heuristic":
                assert opponent is heuristic
            elif name == "self_play":
                assert opponent is None
            else:
                assert isinstance(opponent, ns["RandomPolicy"])
        assert set(counts) == set(expected)
        for name, ratio in expected.items():
            assert abs(counts[name] / 10_000 - ratio) < 0.015


def check_live_model(ns):
    class Learner(nn.Module):
        def __init__(self):
            super().__init__()
            self.preference = nn.Parameter(torch.tensor([0., 1., 0.]))

        def forward(self, obs):
            assert not torch.is_grad_enabled()
            assert self.training and obs.shape == (3, 13, 13, 7)
            assert obs.dtype == torch.float32
            return self.preference.expand(len(obs), -1)

    crop = np.zeros((3, 13, 13, 7), dtype=np.float32)
    act = ns["self_play_actions"]
    learner = Learner()
    assert act(learner, crop).tolist() == [1, 1, 1]
    with torch.no_grad():
        learner.preference[2] = 2.0
    assert act(learner, crop).tolist() == [2, 2, 2]
    assert learner.training and learner.preference.grad is None

    real = ns["TeamLearner"]()
    with torch.no_grad():
        expected = real(torch.from_numpy(crop)).argmax(-1).numpy()
    np.testing.assert_array_equal(act(real, crop), expected)
    assert real.training and all(p.grad is None for p in real.parameters())


def verify(reference_path, heuristic):
    os.environ["HEURISTIC_POLICY_PATH"] = str(heuristic)
    reference = json.loads(reference_path.read_bytes())
    for protocol in PROTOCOLS:
        for algorithm in ALGORITHMS:
            version = f"{algorithm}-{protocol}"
            slug = algorithm.lower().replace("-", "_")
            path = OUTPUT / protocol / version / f"A_value_based_{version}.ipynb"
            notebook = json.loads(path.read_bytes())
            if protocol == "H50Self50":
                control_name = f"{algorithm}-HT50Self"
                control_path = OUTPUT / "HT50Self" / control_name / f"A_value_based_{control_name}.ipynb"
                control = json.loads(control_path.read_bytes())
                assert len(notebook["cells"]) == len(control["cells"])
                assert [i for i, (a, b) in enumerate(zip(notebook["cells"], control["cells"])) if a != b] == [9]
                assert "RandomPolicy(" not in source(notebook, 9)
                train = source(notebook, 13)
                assert train.index("seed_everything(seed)") < train.index("online = TeamLearner()")
                assert "torch.load(" not in train
            base_dir = reference_path.parent / "versions" / "source" / algorithm
            net = (base_dir / "cell_11_network.py").read_text(encoding="utf-8")
            learning = (base_dir / "cell_13_learning.py").read_text(encoding="utf-8")
            check_source(notebook, reference, net, learning, protocol, slug)
            ns = dict(os=os, Path=Path, np=np, torch=torch, nn=nn, F=F, bz=bz,
                      deepcopy=deepcopy, DEVICE=torch.device("cpu"))
            for idx, filename in ((5, None), (9, "cell_09_config.py"), (11, "cell_11_network.py"),
                                  (13, "cell_13_learning.py")):
                content = source(notebook, idx)
                if filename:
                    assert (path.parent / filename).read_text(encoding="utf-8") == content
                exec(compile(content, f"cell_{idx}", "exec"), ns)
            learner_protocol = "HT100" if protocol == "HT100" else "HT50Self"
            assert ns["ALG_NAME"] == f"{slug}_{learner_protocol.lower()}"
            assert ns["SMOKE_TEST"] is False and ns["TRAINING_LIMIT_SECONDS"] == 3600
            check_sampler(ns, protocol)
            if learner_protocol == "HT50Self":
                check_live_model(ns)
            print(f"PASS: {version}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--heuristic", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify(args.reference, args.heuristic)
