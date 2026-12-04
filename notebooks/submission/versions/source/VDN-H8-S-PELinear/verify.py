import json
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import battle_zones as bz
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


BUILD = runpy.run_path(str(Path(__file__).with_name("build.py")))
READ = BUILD["read_base"]
SOURCE = BUILD["SOURCE"]
VERSION = BUILD["ALGORITHM"]


def test_notebooks():
    original = json.loads(READ("notebooks/submission/A_value_based.ipynb"))["cells"]
    reference = None
    for protocol in BUILD["PROTOCOLS"]:
        name = f"{VERSION}-{protocol}"
        path = BUILD["OUTPUT"] / name / f"A_value_based_{name}.ipynb"
        cells = json.loads(path.read_bytes())["cells"]
        assert len(cells) == len(original)
        assert [i for i, (a, b) in enumerate(zip(cells, original)) if a != b] == [9, 11, 13]
        if reference is not None:
            assert [i for i, (a, b) in enumerate(zip(cells, reference)) if a != b] == [9]
        reference = cells
        code = "".join(cells[9]["source"])
        sampler_source = code[code.index("def make_opponent_sampler("):code.index("# WALL-CLOCK BUDGET:")]
        mode, h8_ratio, self_ratio, _ = BUILD["PROTOCOLS"][protocol]
        h8_ratio = float(h8_ratio) if protocol != "H2R1" else 2 / 3
        h8, random = object(), object()
        ns = dict(TRAIN_OPPONENT_MODE=mode, HEURISTIC_RATIO=h8_ratio, SELF_PLAY_RATIO=self_ratio,
                  heuristic_policy=h8, RandomPolicy=lambda seed: random, np=np)
        exec(sampler_source, ns)
        for seed in (123, 456):
            pick = ns["make_opponent_sampler"](seed)
            rng = np.random.default_rng(seed + 900)
            for value in rng.random(2000):
                expected = ('random', random)
                if value < h8_ratio:
                    expected = ('heuristic', h8)
                elif value < h8_ratio + self_ratio:
                    expected = ('self_play', None)
                assert pick() == expected


def namespace(network, learning):
    ns = dict(torch=torch, nn=nn, F=F, np=np, bz=bz, TRAINING_VERSION=VERSION)
    exec(network, ns)
    exec(learning, ns)
    return ns


def test_learning_and_export():
    original = namespace(READ(f"{SOURCE}/VDN-H8-S/cell_11_network.py"),
                         READ(f"{SOURCE}/VDN-H8-S/cell_13_learning.py"))
    candidate = namespace(*BUILD["algorithm_cells"]())
    torch.manual_seed(123)
    control = original["TeamLearner"]()
    torch.manual_seed(123)
    model = candidate["TeamLearner"]()
    for name, param in control.state_dict().items():
        torch.testing.assert_close(param, model.state_dict()[name], rtol=0, atol=0)

    observations = torch.rand(2, 2, 4, 13, 13, 7).half()
    states = torch.rand(2, 2, 45, 45, 7).half()
    slots = torch.zeros(2, 4, 4)
    slots[:, :, 0] = torch.arange(4)
    slots[:, :, 1] = torch.tensor([1, 1, 1, 0])
    slots[:, :, 2] = torch.tensor([1, 0, 1, 0])
    slots[:, :, 3] = 1
    teacher = torch.zeros(2, 4, 21, dtype=torch.bool)
    teacher[:, :, 0] = True
    team = torch.tensor([[.3, 1, 1, .1, .8, -.2], [.5, 0, .8, .2, 0, 0]])
    batch = observations.float(), states.float(), slots, teacher, team
    td = []
    for module, ns in ((control, original), (model, candidate)):
        target = deepcopy(module).requires_grad_(False)
        loss = ns["team_losses"](module, target, batch, ns["CFG"], "cpu")
        td.append(loss)
        sum(loss[:3]).backward()
    torch.testing.assert_close(td[0], td[1], rtol=0, atol=0)
    for param, custom in zip(control.agent.parameters(), model.agent.parameters()):
        torch.testing.assert_close(param.grad, custom.grad, rtol=0, atol=0)
    assert model.credit_projection.grad is not None
    assert model.credit_projection.grad.isfinite().all() and model.credit_projection.grad.count_nonzero() > 0

    with torch.no_grad():
        model.credit_projection.fill_(.25)
        q = torch.rand(2, 4)
        live = slots[:, :, 1].bool()
        obs = observations[:, 0].float()
        state, context = states[:, 0], team[:, 2:4]
        value = model.mix(q, live, state, context, obs.flatten(0, 1))
        perm = torch.tensor([2, 0, 3, 1])
        other = model.mix(q[:, perm], live[:, perm], state, context, obs[:, perm].flatten(0, 1))
        torch.testing.assert_close(value, other)
        change = torch.ones_like(q)
        assert (model.mix(q + change, live, state, context, obs.flatten(0, 1)) > value).all()
        torch.testing.assert_close(model.mix(q + change.masked_fill(live, 0), live, state, context, obs.flatten(0, 1)), value)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "actor.pt"
            candidate["save_policy"](model, path)
            actor = torch.jit.load(str(path))
            assert all("credit_" not in key and "state_baseline" not in key for key in actor.state_dict())
            test_obs = obs.flatten(0, 1)[0].unsqueeze(0).expand(81, -1, -1, -1).contiguous()
            logits = actor(test_obs)
            assert logits.shape == (81, 21) and logits.isfinite().all()
            torch.testing.assert_close(logits.argmax(-1), control(test_obs).argmax(-1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_notebooks()
    test_learning_and_export()
    print("PASS: six configurations, protected cells, unit-weight loss/gradient parity, positive shared weights, masks and local export")
