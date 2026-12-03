import argparse
import ast
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import battle_zones as bz
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build import OUTPUT, VERSION


def load_cells(notebook, heuristic_path):
    os.environ["HEURISTIC_POLICY_PATH"] = str(heuristic_path)
    ns = dict(bz=bz, np=np, torch=torch, nn=nn, F=F, os=os, Path=Path,
              deepcopy=deepcopy, DEVICE=torch.device("cpu"))
    for index in (5, 9, 11, 13):
        source = "".join(notebook["cells"][index]["source"])
        exec(compile(source, f"cell_{index}", "exec"), ns)
    return ns


def local_cases():
    obs = torch.zeros((4, 13, 13, 7))
    obs[:, 6, 6, 1:3] = torch.tensor([1.0, 0.25])
    obs[:, 6, 7, 3:5] = 1
    obs[:, 7, 6, 3:5] = 1
    obs[1, 7, 6, 3:5] = 0
    obs[2, 5:7, 5:7, 1:3] = 1
    obs[3, :, :, 0] = 1
    return obs


def test_actions_and_export(ns, model, raw, obs, directory):
    available = model.available_actions(obs)
    attack_start = len(ns["MOVE_OFFSETS"])
    stay = ns["STAY_ACTION"]
    assert not available[0, attack_start:].any()
    assert available[0].sum() > 1
    assert available[1:3].all()
    assert available[3].sum() == 1 and available[3, stay]
    with torch.no_grad():
        q = model(obs)
        torch.testing.assert_close(q[1:3], raw(obs)[1:3], atol=0, rtol=0)
        assert (q[~available] == ns["MASKED_Q"]).all()
        torch.testing.assert_close(model.training_values(obs)[0], q, atol=0, rtol=0)

    scores, legal = ns["score_with_kaggle_heuristic"](obs.numpy())
    labels = ns["teacher_set"](obs.numpy(), scores, legal)
    assert scores.shape == (4, 21) and legal.dtype == np.bool_
    legal &= available.numpy()
    labels &= available.numpy()
    exploration = np.ones(4)
    zeros = np.zeros(4)
    retreat = np.zeros_like(legal)
    explore_rng, advice_rng = np.random.default_rng(1), np.random.default_rng(2)
    for _ in range(200):
        actions, explores, _ = ns["behavior_actions"](
            q.numpy(), scores, legal, labels, retreat, zeros, exploration,
            explore_rng, advice_rng, ns["CFG"], available.numpy(),
        )
        assert explores.all() and available[torch.arange(4), actions].all()
        assert actions[3] == stay

    model_path = directory / "actor.pt"
    ns["save_policy"](model, model_path)
    actor = torch.jit.load(str(model_path))
    for size in (1, 4, 81):
        samples = obs.repeat((size + 3) // 4, 1, 1, 1)[:size]
        with torch.no_grad():
            logits = actor(samples)
            allowed = model.available_actions(samples)
            assert logits.shape == (size, 21) and torch.isfinite(logits).all()
            assert (logits.softmax(-1)[~allowed] == 0).all()
            assert torch.equal(logits.argmax(-1), model(samples).argmax(-1))


def test_replay_and_loss(ns, model, obs):
    cfg = ns["CFG"]
    replay = ns["JointReplay"](2, "cpu")
    current = torch.zeros((81, 13, 13, 7))
    current[:4] = obs
    with torch.no_grad():
        actions = model(current).argmax(-1).numpy()
    alive = np.arange(81) < 4
    bootstrap = np.arange(81) < 3
    labels = np.zeros((81, 21), dtype=bool)
    trust = np.ones(81, dtype=np.float32)
    reward = ns["survival_reward"](0.1, 1, cfg)
    assert reward == 0.1 - 0.25 / 81
    replay.add(current.numpy(), current.numpy(), actions, alive, bootstrap, labels, trust, reward, True)
    batch = replay.sample(1, torch.Generator().manual_seed(9))
    target = deepcopy(model).requires_grad_(False)
    td, risk, teacher, q = ns["vdn_losses"](model, target, batch, cfg, "cpu")
    assert torch.isfinite(torch.stack((td, risk, teacher, q))).all()
    assert abs(ns["survival_margin"](0, cfg) - 0.5) < 1e-9
    assert abs(ns["survival_margin"](5000, cfg) - 0.3) < 1e-9
    assert abs(ns["survival_margin"](20000, cfg) - 0.1) < 1e-9


def verify(reference, heuristic_path):
    notebook = json.loads((OUTPUT / f"A_value_based_{VERSION}.ipynb").read_bytes())
    starter = json.loads(reference.read_bytes())
    assert len(starter["cells"]) == len(notebook["cells"])
    assert [i for i, (old, new) in enumerate(zip(starter["cells"], notebook["cells"])) if old != new] == [11, 13]
    for index, name in ((9, "config"), (11, "network"), (13, "learning")):
        source = "".join(notebook["cells"][index]["source"])
        assert (OUTPUT / f"cell_{index:02d}_{name}.py").read_text(encoding="utf-8") == source
        assert all(term not in source.lower() for term in (
            "snapshot", "bank", "checkpoint", ".zip", "parent_state", "parent_model", "vdn_v11_dir",
        ))
    learning = "".join(notebook["cells"][13]["source"])
    train = next(node for node in ast.parse(learning).body
                 if isinstance(node, ast.FunctionDef) and node.name == "train_one_setting")
    initialize = next(node for node in train.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "online" for target in node.targets))
    assert learning.index("seed_everything(seed)") < learning.index("online = SurvivalAgentQ()")
    assert "torch.load(" not in learning
    start_online = compile(ast.Module(body=[initialize], type_ignores=[]), "online_init", "exec")
    ns = load_cells(notebook, heuristic_path)
    assert ns["heuristic_policy"] is not None
    assert callable(ns["train_one_setting"])
    sampler = ns["make_opponent_sampler"](123)
    labels = [sampler()[0] for _ in range(600)]
    assert set(labels) == {"heuristic", "random"}
    assert abs(labels.count("heuristic") / 600 - 2 / 3) < 0.07
    obs = local_cases()
    with TemporaryDirectory() as scratch:
        directory = Path(scratch)
        initial_weights = []
        for seed in ns["TRAIN_SEEDS"].values():
            torch.manual_seed(seed)
            exec(start_online, ns)
            model = ns["online"].eval()
            torch.manual_seed(seed)
            raw = ns["AgentQ"]().eval()
            initial_weights.append(model.head.weight.detach().clone())
            torch.testing.assert_close(model.head.weight, raw.head.weight, atol=0, rtol=0)
            test_actions_and_export(ns, model, raw, obs, directory)
        assert not torch.equal(*initial_weights)
        test_replay_and_loss(ns, model, obs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--heuristic", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify(args.reference, args.heuristic)
    print("PASS: fresh Easy/Hard initialization, unchanged bot config, survival mask, replay/loss and TorchScript")
