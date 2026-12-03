from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import battle_zones as bz
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build import OUT, ROOT


def namespace(notebook):
    ns = dict(bz=bz, np=np, torch=torch, nn=nn, F=F, DEVICE=torch.device("cpu"))
    exec(compile("".join(notebook["cells"][5]["source"]), "course_utils", "exec"), ns)
    for i in (11, 13):
        exec(compile("".join(notebook["cells"][i]["source"]), f"cell_{i}", "exec"), ns)
    return ns


def test_personal_targets(ns):
    chosen = torch.zeros(3, 2, requires_grad=True)
    online = torch.tensor([[0., 1.], [0., 1.], [0., 1.]], requires_grad=True)
    target = torch.tensor([[7., 3.], [7., 3.], [7., 3.]], requires_grad=True)
    actions = torch.zeros((1, 3), dtype=torch.long)
    rewards = torch.tensor([[1., -1., 100.]])
    alive = torch.tensor([[True, True, False]])
    survives = torch.tensor([[True, False, False]])
    loss = ns["individual_td_loss"](chosen, online, target, actions, rewards, alive, survives, .99)
    torch.testing.assert_close(loss, torch.tensor(1.985))
    loss.backward()
    torch.testing.assert_close(chosen.grad, torch.tensor([[-.5, 0.], [.5, 0.], [0., 0.]]))
    assert online.grad is None and target.grad is None
    terminal = ns["individual_td_loss"](chosen, online, target, actions, rewards, alive, torch.zeros_like(survives), .99)
    torch.testing.assert_close(terminal, torch.tensor(.5))


def test_replay(ns):
    obs = np.zeros((81, 13, 13, 7), dtype=np.float32)
    obs[:2, 6, 6, 1:3] = (1, .4)
    obs[:2, 6, 7, 3:5] = (1, 1)
    names = [f"red_{index}" for index in range(81)]
    alive = np.arange(81) < 2
    actions = np.full(81, ns["STAY_ACTION"])
    labels = np.zeros((81, 21), dtype=bool)
    labels[:2, 17] = True
    trust = np.ones(81, dtype=np.float32)
    replay = ns["StateJointReplay"](2, "cpu")
    for step in range(3):
        finished = step == 2
        before = (np.full((45, 45, 7), step, dtype=np.float16), np.array([.6, .1], np.float32))
        after = (np.full((45, 45, 7), step + .5, dtype=np.float16), np.array([.59, 0], np.float32))
        following, bootstrap, team_reward, rewards = ns["vdn_transition"](
            names, {names[0]}, {names[0]: obs[0]}, {names[0]: step + 2., names[1]: -1.},
            {names[1]: True}, {}, finished,
        )
        replay.add(obs, following, actions, alive, bootstrap, labels, trust, team_reward,
                   not finished, before, after, rewards)
    batch = replay.sample(12, torch.Generator().manual_seed(32))
    _, slots, _, team, states, _ = batch
    steps = states[:, 0, 0, 0, 0]
    assert replay.size == 2 and replay.cursor == 1 and set(steps.tolist()) == {1., 2.}
    torch.testing.assert_close(slots[:, 0, 4], steps + 2)
    torch.testing.assert_close(slots[:, 1, 4], torch.full_like(steps, -1.))
    assert not slots[:, 2:, 4].any()
    torch.testing.assert_close(team[:, 0], (steps + 1) / 81)
    assert torch.equal(slots[:, 0, 2].bool(), steps == 1)
    assert not slots[:, 1:, 2].any()
    return batch, torch.from_numpy(obs)


def test_losses_and_export(base, ns, batch, obs):
    torch.manual_seed(17)
    old = base["StateLearner"]()
    torch.manual_seed(17)
    online = ns["TwinHeadLearner"]()
    old_target = deepcopy(old).eval().requires_grad_(False)
    target = deepcopy(online).eval().requires_grad_(False)
    with torch.no_grad():
        online.state_baseline.value[-1].bias.fill_(2.)
        old.state_baseline.value[-1].bias.fill_(2.)
        target.state_baseline.value[-1].bias.fill_(3.)
        old_target.state_baseline.value[-1].bias.fill_(3.)
    pair, slots, labels, team, states, contexts = batch
    cfg = ns["VDN_CFG"]
    baseline = base["vdn_losses"](old, old_target, (pair, slots[..., :4], labels, team, states, contexts), cfg, "cpu")
    losses = ns["vdn_losses"](online, target, batch, cfg, "cpu")
    for before, after in zip(baseline, losses[:3]):
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    losses[3].backward()
    assert online.individual_head.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in online.local_q.encoder.parameters())
    assert all(p.grad is None for p in online.state_baseline.parameters())
    assert all(p.grad is None for p in online.local_q.head.parameters())
    assert all(p.grad is None for p in target.parameters())
    with torch.no_grad():
        online.individual_head.bias[3] += 1000.
        assert not torch.equal(target.individual_head.bias, online.individual_head.bias)
        target.load_state_dict(online.state_dict())
        torch.testing.assert_close(target.individual_head.bias, online.individual_head.bias, rtol=0, atol=0)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"actor.pt"
            ns["save_policy"](online, path)
            actor = torch.jit.load(str(path))
            old_actor = base["PolicyLogits"](old.local_q).eval()
            assert all("individual_head" not in key and "state_baseline" not in key for key in actor.state_dict())
            for size in (1, 17, 81):
                logits = actor(obs[:size])
                assert logits.shape == (size, 21) and logits.isfinite().all()
                torch.testing.assert_close(logits, old_actor(obs[:size]), rtol=0, atol=0)
                torch.testing.assert_close(online(obs[:size]), old(obs[:size]), rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parent_path = ROOT/"local/versions/VDN-H8-S/kaggle/A_value_based_VDN-H8-S.ipynb"
    parent = json.loads(parent_path.read_bytes())
    child = json.loads((OUT/"A_value_based_VDN-H8-S-V7.ipynb").read_bytes())
    assert len(parent["cells"]) == len(child["cells"])
    assert [i for i, (a, b) in enumerate(zip(parent["cells"], child["cells"])) if a != b] == [11, 13]
    for index, name in ((11, "network"), (13, "learning")):
        assert "".join(child["cells"][index]["source"]) == (OUT/f"cell_{index}_{name}.py").read_text(encoding="utf-8")
    base, ns = namespace(parent), namespace(child)
    assert base["VDN_CFG"] == ns["VDN_CFG"] and base["TEACHER_SHA"] == ns["TEACHER_SHA"]
    assert ns["INDIVIDUAL_TD_WEIGHT"] == .5
    forbidden = ("snapshot", "bank", "checkpoint", ".pt", ".zip", "torch.save", "torch.load", "/kaggle/input")
    assert all(word not in "".join(child["cells"][13]["source"]).lower() for word in forbidden)
    for seed in (123, 456):
        for episode in range(64):
            assert base["choose_training_opponent"](seed, episode) == ns["choose_training_opponent"](seed, episode)
    test_personal_targets(ns)
    batch, obs = test_replay(ns)
    test_losses_and_export(base, ns, batch, obs)
    print("PASS: two cells, per-slot rewards, Double DQN and masks, VDN-H8-S loss parity, gradient paths and TorchScript")
