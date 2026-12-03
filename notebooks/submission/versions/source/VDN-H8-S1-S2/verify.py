import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import battle_zones as bz
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build import OUTPUT, PARENTS


def crops():
    obs = torch.zeros(3, 13, 13, 7)
    obs[:, 6, 6, 1:3] = torch.tensor([1.0, 0.25])
    obs[:, 6, 7, 3:5] = 1
    obs[1:, 7, 6, 3:5] = 1
    obs[2, :, :, 0] = 1
    return obs


def check_actor(ns, model, obs, attack, stay, local):
    allowed = local.available_actions(obs)
    assert allowed[0].all() and not allowed[1:, attack].any()
    assert allowed[2].sum() == 1 and allowed[2, stay]
    with torch.no_grad():
        values = model(obs)
    assert values.argmax(-1).tolist() == [attack, stay, stay]
    np.testing.assert_array_equal(ns["self_play_actions"](model, obs.numpy()), [attack, stay, stay])

    scores = np.zeros((3, 21))
    scores[:, attack] = 1.0
    legal = allowed.numpy()
    labels = (scores > 0) & legal
    explore = np.random.default_rng(1)
    advice = np.random.default_rng(2)
    for _ in range(100):
        actions, _, _ = ns["behavior_actions"](
            values.numpy(), scores, legal, labels, np.zeros_like(legal), np.zeros(3), np.ones(3),
            explore, advice, ns["CFG"], legal,
        )
        assert legal[np.arange(3), actions].all()

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "actor.pt"
        ns["save_policy"](model, path)
        actor = torch.jit.load(str(path))
        assert all("state_baseline" not in x and "individual_head" not in x for x in actor.state_dict())
        with torch.no_grad():
            logits = actor(obs)
            assert logits.shape == (3, 21) and torch.isfinite(logits).all()
            assert (logits.softmax(-1)[~allowed] == 0).all()
            torch.testing.assert_close(logits.argmax(-1), values.argmax(-1))

    teacher = torch.zeros_like(allowed)
    teacher[:, attack] = True
    teacher[2, stay] = True
    loss = ns["survival_imitation"](torch.zeros_like(values), teacher, allowed, 0.2, torch.ones(3))
    torch.testing.assert_close(loss, torch.tensor(0.2))


def check_loss(ns, online, obs, attack, stay, personal):
    target = deepcopy(online).requires_grad_(False)
    target_actor = target.local_q if personal else target.agent
    with torch.no_grad():
        target_actor.head.bias[attack] = 20.0
        target_actor.head.bias[stay] = 3.0
        target.state_baseline.value[-1].bias.fill_(0.4)
        if personal:
            target.individual_head.bias[attack] = 40.0
            target.individual_head.bias[stay] = 4.0

    pair = torch.zeros(2, 2, 81, 13, 13, 7)
    pair[:, 0, 0] = obs[0]
    pair[:, 1, 0] = obs[1]
    states = torch.zeros(2, 2, 45, 45, 7)
    slots = torch.zeros(2, 81, 5 if personal else 4)
    slots[:, 0, 0] = stay
    slots[:, 0, 1:4] = 1
    labels = torch.zeros(2, 81, 21, dtype=torch.bool)
    team = torch.zeros(2, 6)
    unshaped = 0.04
    reward = ns["survival_reward"](unshaped, 2, ns["CFG"])
    assert reward == unshaped - 2 * 0.25 / 81
    team[:, 0] = reward
    team[0, 1] = 1
    if personal:
        slots[:, 0, 4] = -1.0
    losses = ns["team_losses"](online, target, (pair, states, slots, labels, team), ns["CFG"], "cpu")
    gamma = ns["CFG"]["gamma"]
    expected = torch.tensor([reward + gamma * (3.0 / 81.0 + 0.4), reward])
    torch.testing.assert_close(losses[0], F.smooth_l1_loss(torch.full((2,), 2.0 / 81.0), expected))
    if personal:
        targets = torch.tensor([-1.0 + gamma * 4.0, -1.0])
        torch.testing.assert_close(losses[3], F.smooth_l1_loss(torch.full((2,), 2.0), targets))
        (losses[0] + losses[3]).backward()
        assert online.individual_head.bias.grad.abs().sum() > 0
    else:
        losses[0].backward()
    assert all(p.grad is None for p in target.parameters())


def verify(template, output, configuration):
    reference = json.loads(template.read_bytes())
    for name in PARENTS:
        directory = output / name / "kaggle"
        notebook = json.loads((directory / f"A_value_based_{name}-{configuration}.ipynb").read_bytes())
        assert len(reference["cells"]) == len(notebook["cells"])
        assert [i for i, (a, b) in enumerate(zip(reference["cells"], notebook["cells"]))
                if a["source"] != b["source"]] == [11, 13]
        ns = dict(bz=bz, np=np, torch=torch, nn=nn, F=F, deepcopy=deepcopy, DEVICE=torch.device("cpu"))
        for index, section in ((11, "network"), (13, "learning")):
            code = (directory / f"cell_{index:02d}_{section}.py").read_text(encoding="utf-8")
            assert code == "".join(notebook["cells"][index]["source"])
            exec(compile(code, section, "exec"), ns)
        assert "torch.load(" not in code
        assert code.index("seed_everything(seed)") < code.index("\n    online =")
        attack, stay = len(ns["MOVE_OFFSETS"]), ns["STAY_ACTION"]
        torch.manual_seed(123)
        model = ns["TeamLearner"]()
        personal = name.endswith("S2")
        local = model.local_q if personal else model.agent
        with torch.no_grad():
            local.head.weight.zero_()
            local.head.bias.zero_()
            local.head.bias[attack] = 8.0
            local.head.bias[stay] = 2.0
            if personal:
                model.individual_head.weight.zero_()
                model.individual_head.bias.copy_(local.head.bias)
        obs = crops()
        check_actor(ns, model, obs, attack, stay, local)
        check_loss(ns, model, obs, attack, stay, personal)
        print(f"PASS: {name} uses fresh initialization and the existing §4, with guarded actions, TD and export")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify(args.template, args.out, args.configuration)
