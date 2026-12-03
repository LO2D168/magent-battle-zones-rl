import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import battle_zones as bz
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build import OUTPUT, ROOT, VERSION


def cells(path):
    return json.loads(path.read_bytes())["cells"]


def source(notebook, index):
    return "".join(notebook[index]["source"])


def load(network, learning):
    ns = dict(bz=bz, np=np, torch=torch, nn=nn, F=F, TRAINING_VERSION=VERSION)
    exec(compile(network, "network", "exec"), ns)
    exec(compile(learning, "learning", "exec"), ns)
    return ns


def check_sources(control_path):
    control = cells(control_path)
    template = cells(ROOT / "notebooks/submission/A_value_based.ipynb")
    candidate = cells(OUTPUT / f"A_value_based_{VERSION}.ipynb")
    assert len(candidate) == len(control) == len(template)
    assert [i for i, (a, b) in enumerate(zip(candidate, template)) if a != b] == [9, 11, 13]
    assert all(not cell.get("outputs") for cell in candidate)
    for i in (5, 7, 17, 19):
        assert source(candidate, i).strip() == source(control, i).strip()
    manifest = json.loads((ROOT / "runs/20261203-qmix-h8-h100-v32/manifest.json").read_bytes())
    hashes = manifest["source_provenance"]["source_cell_sha256_without_final_lf"]
    for index, name in ((9, "config"), (11, "network"), (13, "learning")):
        digest = hashlib.sha256(source(control, index).rstrip("\n").encode()).hexdigest()
        assert digest == hashes[str(index)]
        assert (OUTPUT / f"cell_{index:02d}_{name}.py").read_text(encoding="utf-8") == source(candidate, index)
    config = source(candidate, 9).replace(f"\nTRAINING_VERSION = {VERSION!r}\n", "")
    assert config.strip() == source(control, 9).strip()

    base, variant = (load(source(nb, 11), source(nb, 13)) for nb in (control, candidate))
    cfg = variant["CFG"].copy()
    assert cfg.pop("ow_alpha") == 0.1
    assert cfg.pop("central_td_weight") == 1.0
    assert cfg == base["CFG"]
    return base, variant


def check_loss_rule(ns):
    values = torch.tensor([0., 1., 2.], requires_grad=True)
    center = torch.tensor([0., 2., 3.], requires_grad=True)
    target = torch.ones(3, requires_grad=True)
    td, central_td, mean_weight = ns["ow_td_losses"](values, center, target, 0.1)
    torch.testing.assert_close(td, torch.tensor(1.1 / 3))
    torch.testing.assert_close(central_td, torch.tensor(2.0))
    torch.testing.assert_close(mean_weight, torch.tensor(1.2 / 3))
    (td + central_td).backward()
    torch.testing.assert_close(values.grad, torch.tensor([-2.0, 0., 0.2]) / 3)
    assert target.grad is None and not mean_weight.requires_grad


def check_backup_and_gradients(ns, online, obs):
    batch, slots = obs.shape[:2]
    next_obs = obs.flip((-2,))
    state = torch.rand(batch, 45, 45, 7)
    next_state = state * 0.25
    context = torch.rand(batch, 2)
    actions = torch.randint(0, bz.N_ACTIONS, (batch, slots))
    alive = torch.arange(slots).expand(batch, -1) < slots - 1
    bootstrap = alive.clone()
    bootstrap[0] = False
    bootstrap[1, 0] = False
    team = torch.cat((torch.tensor([[0.3, 0.0], [0.2, 1.0]]), context, context * 0.5), dim=-1)
    slot_data = torch.stack((actions, alive, bootstrap, alive), dim=-1).float()
    labels = torch.zeros(batch, slots, bz.N_ACTIONS, dtype=torch.bool)
    labels[..., 17] = True
    samples = (torch.stack((obs, next_obs), 1), torch.stack((state, next_state), 1), slot_data, labels, team)

    target = deepcopy(online).eval().requires_grad_(False)
    with torch.no_grad():
        for param in target.agent.parameters():
            param.zero_()
        target.agent.head.bias[20] = 1.0
        greedy = online(next_obs.flatten(0, 1)).reshape(batch, slots, -1).argmax(-1)
        assert (greedy[bootstrap] != 20).any()

    outputs = {}

    def capture_next(_, inputs, output):
        expected_inputs = (next_obs.flatten(0, 1), greedy, bootstrap, next_state, context * 0.5)
        for actual, expected in zip(inputs, expected_inputs):
            torch.testing.assert_close(actual, expected)
        assert not output.requires_grad
        outputs["future"] = output

    def capture_current(_, inputs, output):
        expected_inputs = (obs.flatten(0, 1), actions, alive, state, context)
        for actual, expected in zip(inputs, expected_inputs):
            torch.testing.assert_close(actual, expected)
        outputs["central"] = output

    hooks = (target.critic.register_forward_hook(capture_next), online.critic.register_forward_hook(capture_current),
             online.mixer.register_forward_hook(lambda _, args, out: outputs.update(value=out)))
    td, central_td, risk, teacher, value, mean_weight = ns["team_losses"](online, target, samples, ns["CFG"], "cpu")
    for hook in hooks:
        hook.remove()
    assert torch.stack((td, central_td, risk, teacher, value, mean_weight)).isfinite().all()
    future = outputs["future"].clone()
    future[0] = 0.0
    expected = team[:, 0] + ns["CFG"]["gamma"] * future
    compare_td = ns["ow_td_losses"](outputs["value"], outputs["central"], expected, ns["CFG"]["ow_alpha"])
    for actual, reference in zip((td, central_td, mean_weight), compare_td):
        torch.testing.assert_close(actual, reference)

    assert torch.autograd.grad(td, online.critic.agent.head.weight, allow_unused=True, retain_graph=True)[0] is None
    assert torch.autograd.grad(central_td, online.agent.head.weight, allow_unused=True, retain_graph=True)[0] is None
    optimizer = torch.optim.Adam(online.parameters(), lr=ns["CFG"]["lr"])
    (td + central_td + 0.2 * risk + 0.5 * teacher).backward()
    assert online.mixer.hyper_w1[-1].weight.grad.abs().sum() > 0
    assert online.agent.head.weight.grad.abs().sum() > 0
    assert online.critic.agent.head.weight.grad.abs().sum() > 0
    assert all(param.grad is None for param in target.parameters())
    optimizer.step()
    assert all(param.isfinite().all() for param in online.parameters())

    changed = obs.clone()
    changed[~alive] = 1.0
    changed_actions = actions.clone()
    changed_actions[~alive] = (changed_actions[~alive] + 1) % bz.N_ACTIONS
    with torch.no_grad():
        critic = online.critic
        torch.testing.assert_close(critic(obs.flatten(0, 1), actions, alive, state, context),
                                   critic(changed.flatten(0, 1), changed_actions, alive, state, context))


def verify(control_path):
    base, ns = check_sources(control_path)
    check_loss_rule(ns)
    torch.manual_seed(123)
    control = base["TeamLearner"]()
    torch.manual_seed(123)
    model = ns["TeamLearner"]()
    for key, tensor in control.state_dict().items():
        torch.testing.assert_close(tensor, model.state_dict()[key], atol=0, rtol=0)
    assert {id(p) for p in model.critic.parameters()}.isdisjoint({id(p) for p in model.agent.parameters()})
    obs = torch.rand(2, ns["TEAM_SLOTS"], 13, 13, 7)
    with TemporaryDirectory() as tmp, torch.no_grad():
        path = ns["save_policy"](model, Path(tmp) / "actor.pt")
        actor = torch.jit.load(str(path))
        assert tuple(actor.state_dict()) == tuple(base["PolicyLogits"](control.agent).state_dict())
        for count in (1, 17, ns["TEAM_SLOTS"]):
            crop = obs[0, :count]
            assert actor(crop).shape == (count, bz.N_ACTIONS)
            torch.testing.assert_close(actor(crop), base["PolicyLogits"](control.agent)(crop), atol=0, rtol=0)
    check_backup_and_gradients(ns, model, obs)
    print(f"Added central critic: {sum(p.numel() for p in model.critic.parameters()):,} parameters")
    print("PASS: v32 control, protected cells, OW loss, greedy bootstrap, masks, independent gradients and local export")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify(args.control)
