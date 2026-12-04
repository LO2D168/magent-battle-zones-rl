import json
import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import battle_zones as bz
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build import NOTEBOOK_PATH, ROOT


def namespace(notebook):
    ns = dict(bz=bz, np=np, torch=torch, nn=nn, F=F, os=os, json=json,
              DEVICE=torch.device("cpu"))
    for i in (11, 13):
        exec(compile("".join(notebook["cells"][i]["source"]), f"cell_{i}", "exec"), ns)
    return ns


def fixture(ns):
    observations = np.zeros((81, 13, 13, 7), dtype=np.float32)
    observations[:2, 6, 6, 1:3] = (1, .4)
    observations[:2, 6, 7, 3:5] = (1, 1)
    following = observations.copy()
    following[1] = 0
    alive = np.arange(81) < 2
    bootstrap = np.arange(81) == 0
    actions = np.full(81, ns["STAY_ACTION"])
    labels = np.zeros((81, 21), dtype=bool)
    labels[:2, 17] = True
    trust = np.ones(81, dtype=np.float32)
    replay = ns["StateJointReplay"](2, "cpu")
    for step in (0, 1, 2):
        before = (np.full((45, 45, 7), step, dtype=np.float16), np.array([.6, .1], np.float32))
        after = (np.full((45, 45, 7), step + .5, dtype=np.float16), np.array([.59, 0], np.float32))
        replay.add(observations, following, actions, alive, bootstrap, labels, trust,
                   step, step == 1, before, after)
    batch = replay.sample(12, torch.Generator().manual_seed(32))
    _, _, _, team, states, context = batch
    assert replay.size == 2 and replay.cursor == 1
    assert set(team[:, 0].tolist()) == {1., 2.}
    torch.testing.assert_close(states[:, 0, 0, 0, 0], team[:, 0])
    torch.testing.assert_close(states[:, 1, 0, 0, 0], team[:, 0] + .5)
    torch.testing.assert_close(context[:, 1, 0], torch.full((len(team),), .59))
    return batch, torch.from_numpy(observations)


def test_losses_and_export(base, ns, batch, observations, directory):
    torch.manual_seed(17)
    old = base["AgentQ"]()
    torch.manual_seed(17)
    online = ns["StateLearner"]()
    old_target = deepcopy(old).eval().requires_grad_(False)
    target = deepcopy(online).eval().requires_grad_(False)
    cfg = ns["VDN_CFG"]
    original = base["vdn_losses"](old, old_target, batch[:4], cfg, "cpu")
    losses = ns["vdn_losses"](online, target, batch, cfg, "cpu")
    for a, b in zip(original, losses):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    losses[0].backward()
    assert online.state_baseline.value[-1].bias.grad.abs().item() > 0
    assert all(p.grad is None for p in target.parameters())

    obs, slots, _, team, states, contexts = batch
    actions = slots[..., 0].long()
    with torch.no_grad():
        online.state_baseline.value[-1].bias.fill_(2.)
        target.state_baseline.value[-1].bias.fill_(3.)
        q = old(obs[:, 0].reshape(-1,13,13,7)).reshape(-1,81,21)
        next_q = old_target(obs[:, 1].reshape(-1,13,13,7)).reshape(-1,81,21)
        now = ns["team_value"](q, actions, slots[...,1].bool()) + 2
        future = ns["team_value"](next_q, next_q.argmax(-1), slots[...,2].bool()) + 3
        expected = team[:,0] + cfg["gamma"] * future.masked_fill(team[:,1] == 0, 0.)
        assert (expected[team[:,1] == 0] == team[team[:,1] == 0,0]).all()
        actual = ns["vdn_losses"](online,target,batch,cfg,"cpu")
        torch.testing.assert_close(actual[0], F.smooth_l1_loss(now, expected))
        for a, b in zip(actual[1:], original[1:]):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        assert (online.state_baseline(states[:,0], contexts[:,0]) == 2).all()
        path = directory/"actor.pt"
        ns["save_policy"](online,path)
        actor = torch.jit.load(str(path))
        assert all("state_baseline" not in name for name in actor.state_dict())
        for n in (1,17,81):
            torch.testing.assert_close(actor(observations[:n]).argmax(1),old(observations[:n]).argmax(1))


def test_state_capture(ns):
    class Environment:
        def __init__(self):
            self.buffer = np.zeros((45,45,7), np.float32)

        def state(self):
            return self.buffer

    env = Environment()
    image, context = ns["state_sample"](env, {"red_0","red_1","blue_0"}, 25, False)
    env.buffer[:] = 1
    np.testing.assert_allclose(context, [.95,1/81])
    assert not image.any()
    terminal, context = ns["state_sample"](None,set(),500,True)
    assert not terminal.any() and not context.any()


def test_training_opponents(ns, source):
    excluded = ("snapshot", "bank", "checkpoint", ".pt", ".zip", "torch.save", "torch.load",
                "VDN_V11_DIR", "V4_BANK_DIR", "/kaggle/input")
    assert all(term not in source.lower() for term in map(str.lower, excluded))
    choose = ns["choose_training_opponent"]
    for seed in (123, 456):
        picks = [choose(seed, ep) for ep in range(64)]
        assert set(picks) == {"random", "h8"}
        assert picks == [choose(seed, ep) for ep in range(64)]


if __name__ == "__main__":
    torch.set_num_threads(1)
    parent = json.loads((ROOT/NOTEBOOK_PATH).read_bytes())
    generated = ROOT/"local/versions/VDN-H8-S/kaggle/A_value_based_VDN-H8-S.ipynb"
    notebook = json.loads(generated.read_bytes())
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        assert len(parent["cells"]) == len(notebook["cells"])
        assert [i for i,(a,b) in enumerate(zip(parent["cells"],notebook["cells"])) if a!=b] == [11,13]
        base, ns = namespace(parent), namespace(notebook)
        assert base["VDN_CFG"] == ns["VDN_CFG"] and base["TEACHER_SHA"] == ns["TEACHER_SHA"]
        learning = "".join(notebook["cells"][13]["source"])
        test_state_capture(ns)
        test_training_opponents(ns,learning)
        batch, obs = fixture(ns)
        test_losses_and_export(base,ns,batch,obs,directory)
    print("PASS: two paste cells, v11 loss parity, replay, terminal targets, state gradients, Random/H8, local TorchScript")
