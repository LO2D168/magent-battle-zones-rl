import argparse
from collections import Counter, deque
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import battle_zones as bz
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build import H50, N3, OUTPUT, ROOT


ARCHIVE = ROOT / "local/versions/VDN-H8-S/kaggle-377393526/source/value-based-baseline-59ec68.ipynb"


def notebook_source(path, index):
    return "".join(json.loads(path.read_bytes())["cells"][index]["source"])


def check_sampler():
    from os import environ

    device = torch.device("cpu")
    h8 = ROOT / "opponents/heuristic/heuristic_policy.pt"
    reference_ns = dict(os=SimpleNamespace(environ={**environ, "HEURISTIC_POLICY_PATH": str(h8)}),
                        Path=Path, bz=bz, np=np, torch=torch, DEVICE=device)
    wrappers = notebook_source(ARCHIVE, 5)
    old, new = reference_ns.copy(), reference_ns.copy()
    for namespace, config in ((old, notebook_source(ARCHIVE, 9)),
                              (new, (OUTPUT / H50 / "kaggle/cell_09_config.py").read_text(encoding="utf-8"))):
        exec(wrappers, namespace)
        exec(config, namespace)
    for seed in (123, 456):
        control = old["make_opponent_sampler"](seed)
        candidate = new["make_opponent_sampler"](seed)
        counts = Counter()
        for _ in range(2000):
            was_h8 = control()[0] == "heuristic"
            kind, policy = candidate()
            assert (kind == "heuristic") == was_h8 and kind in {"heuristic", "random"}
            assert policy is new["heuristic_policy"] if was_h8 else isinstance(policy, new["RandomPolicy"])
            counts[kind] += 1
        assert abs(counts["heuristic"] / 2000 - 0.5) < 0.04


def transition(namespace, tick, *, finished=False, died=False):
    slots = namespace["TEAM_SLOTS"]
    obs = np.full((slots, 13, 13, 7), tick, dtype=np.float32)
    state = np.full(namespace["STATE_SHAPE"], tick, dtype=np.float32)
    actions = np.zeros(slots, dtype=np.int64)
    alive = np.ones(slots, dtype=bool)
    bootstrap = np.full(slots, not finished, dtype=bool)
    if died:
        bootstrap[0] = False
    labels = np.zeros((slots, bz.N_ACTIONS), dtype=bool)
    labels[:, 0] = True
    trust = np.ones(slots, dtype=np.float32)
    return namespace["TeamTransition"](obs, obs + 1, state, state + 1, actions, alive, bootstrap,
                                       labels, trust, float(tick), not finished, (tick, 0), (tick + 1, 0))


def check_windows(ns):
    gamma = ns["CFG"]["gamma"]
    emit = ns["n_step_records"]
    one, two, three = (transition(ns, tick, died=(tick == 3)) for tick in (1, 2, 3))
    queue = deque()
    assert not list(emit(queue, one, 3, gamma))
    assert not list(emit(queue, two, 3, gamma))
    record, = emit(queue, three, 3, gamma)
    first, endpoint, reward, discount = record
    assert first is one and endpoint is three and discount == gamma ** 3
    assert reward == 1 + gamma * 2 + gamma ** 2 * 3
    replay = ns["JointStateReplay"](1, torch.device("cpu"))
    replay.add(*record)
    crops, states, slots, labels, team = replay.sample(1, torch.Generator().manual_seed(17))
    assert crops[0, :, 0, 0, 0, 0].tolist() == [1, 2, 4]
    assert states[0, :, 0, 0, 0].tolist() == [1, 4]
    assert slots[0, 0].tolist() == [0, 1, 1, 0, 1]
    assert labels[0, 0, 0] and team[0, 2:].tolist() == [1, 0, 4, 0]

    terminal = transition(ns, 4, finished=True)
    records = list(emit(queue, terminal, 3, gamma))
    assert not queue
    assert [x[0].reward for x in records] == [2, 3, 4]
    assert all(x[1] is terminal and x[3] == 0 for x in records)
    assert [x[2] for x in records] == [2 + gamma * 3 + gamma ** 2 * 4, 3 + gamma * 4, 4]
    early = transition(ns, 2, finished=True)
    assert not list(emit(queue, one, 3, gamma))
    assert [x[2:] for x in emit(queue, early, 3, gamma)] == [(1 + gamma * 2, 0), (2, 0)]
    assert [x[2:] for x in emit(queue, terminal, 3, gamma)] == [(4, 0)]
    assert not queue

    class Online(nn.Module):
        def forward(self, obs):
            marker = obs[:, 0, 0, 0]
            return F.pad(torch.stack((torch.zeros_like(marker), marker), dim=1), (0, bz.N_ACTIONS - 2))

        def training_values(self, obs):
            q = self(obs)
            return q, torch.zeros_like(q), q[:, 1], None

        def mix(self, q, mask, state, context):
            return q.masked_fill(~mask, 0).sum(-1) + state[:, 0, 0, 0] + context[:, 0]

    class Target(Online):
        def forward(self, obs):
            marker = obs[:, 0, 0, 0]
            return F.pad(torch.stack((10 * marker, 2 * marker), dim=1), (0, bz.N_ACTIONS - 2))

    td, risk, _, value = ns["team_losses"](Online(), Target(), (crops, states, slots, labels, team),
                                          ns["CFG"], "cpu")
    future = 8 * (ns["TEAM_SLOTS"] - 1) + 4 + 4
    torch.testing.assert_close(td, F.smooth_l1_loss(torch.tensor([2.0]), torch.tensor([reward + discount * future])))
    torch.testing.assert_close(value, torch.tensor(2.0))
    torch.testing.assert_close(risk, torch.tensor(0.5))
    return crops, states, slots, labels, team


def check_one_step(control, candidate):
    cfg = {**candidate["CFG"], "n_step": 1}
    control_replay = control["JointStateReplay"](2, torch.device("cpu"))
    candidate_replay = candidate["JointStateReplay"](2, torch.device("cpu"))
    for tick, terminal in ((0, False), (1, True)):
        step = transition(candidate, tick, finished=terminal, died=True)
        control_replay.add(*step)
        for record in candidate["n_step_records"](deque(), step, 1, cfg["gamma"]):
            candidate_replay.add(*record)
    torch.manual_seed(17)
    learner = control["TeamLearner"]()
    target = deepcopy(learner).requires_grad_(False)
    seed = 91
    old = control_replay.sample(4, torch.Generator().manual_seed(seed))
    new = candidate_replay.sample(4, torch.Generator().manual_seed(seed))
    parent_losses = control["team_losses"](learner, target, old, control["CFG"], "cpu")
    child_losses = candidate["team_losses"](learner, target, new, cfg, "cpu")
    torch.testing.assert_close(child_losses, parent_losses, rtol=0, atol=0)
    sum(child_losses[:3]).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in learner.parameters())
    assert all(p.grad is None for p in target.parameters())
    return learner, target


def check_n3_model(namespace, learner, target, batch):
    learner.zero_grad(set_to_none=True)
    losses = namespace["team_losses"](learner, target, batch, namespace["CFG"], "cpu")
    assert all(torch.isfinite(loss) for loss in losses)
    sum(losses[:3]).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in learner.parameters())
    assert all(p.grad is None for p in target.parameters())
    obs = torch.zeros(81, 13, 13, 7)
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "actor.pt"
        namespace["save_policy"](learner, path)
        with torch.no_grad():
            exported = torch.jit.load(str(path), map_location="cpu")(obs)
            assert exported.shape == (81, bz.N_ACTIONS) and torch.isfinite(exported).all()
            torch.testing.assert_close(exported.argmax(-1), learner(obs).argmax(-1))


def verify():
    torch.set_num_threads(1)
    check_sampler()
    print("PASS H50 preserves the H8 draw for both seeds and samples only H8/Random")
    shared = dict(bz=bz, np=np, torch=torch, nn=nn, F=F, deepcopy=deepcopy)
    exec(notebook_source(ARCHIVE, 11), shared)
    control, candidate = shared.copy(), shared.copy()
    exec(notebook_source(ARCHIVE, 13), control)
    exec((OUTPUT / N3 / "kaggle/cell_13_learning.py").read_text(encoding="utf-8"), candidate)
    batch = check_windows(candidate)
    print("PASS N3 discounted windows, terminal tails, online action selection and independent risk mask")
    learner, target = check_one_step(control, candidate)
    print("PASS N3 n=1 exact v31 loss parity and finite learner gradients")
    check_n3_model(candidate, learner, target, batch)
    print("PASS N3 learner backpropagation and TorchScript actor reload on synthetic data")


if __name__ == "__main__":
    argparse.ArgumentParser(description="Verify the H50 sampler and N3 targets on synthetic data.").parse_args()
    verify()
