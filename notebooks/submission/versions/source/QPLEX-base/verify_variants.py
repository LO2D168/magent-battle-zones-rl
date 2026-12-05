from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import battle_zones as bz
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import build as base
import build_variants as variants
from verify import check_update_and_export, load_cells


def load_learner(cells, name):
    namespace = dict(bz=bz, np=np, torch=torch, nn=nn, F=F, TRAINING_VERSION=name)
    for index in (11, 13):
        exec("".join(cells[index]["source"]), namespace)
    return namespace


def check_bundles(out):
    controls = {
        protocol: load_cells(base.build(out, protocol))
        for protocol in base.PROTOCOLS
    }
    learners = {}
    for name, (section, _) in variants.VARIANTS.items():
        reference = None
        for protocol, control in controls.items():
            path = variants.build(out, name, protocol)
            cells = load_cells(path)
            assert len(cells) == len(control)
            assert [i for i, pair in enumerate(zip(cells, control)) if pair[0] != pair[1]] == [9, section]
            for i, paste_file in base.CELL_FILES.items():
                assert "".join(cells[i]["source"]) == (path.parent / paste_file).read_text(encoding="utf-8")
            control_config = "".join(control[9]["source"])
            expected_config = control_config.replace(
                f"TRAINING_VERSION = 'QPLEX-base-{protocol}'",
                f"TRAINING_VERSION = '{name}-{protocol}'",
            )
            assert "".join(cells[9]["source"]) == expected_config
            if name == "QPLEX-EMA":
                shorter = variants.build(out / "25-30", name, protocol, hard_minutes=30)
                shorter_cells = load_cells(shorter)
                assert len(shorter_cells) == len(cells)
                assert [i for i, pair in enumerate(zip(shorter_cells, cells)) if pair[0] != pair[1]] == [9]
                assert "".join(shorter_cells[9]["source"]) == expected_config.replace(
                    "HARD_MINUTES = 35.0\n", "HARD_MINUTES = 30.0\n", 1,
                )

            learner_sources = (cells[11], cells[13])
            if reference is None:
                reference = learner_sources
                learners[name] = load_learner(cells, f"{name}-{protocol}")
            else:
                assert learner_sources == reference
        print(f"PASS: {name} bundles change only the intended source section and §4 label")
    return load_learner(controls["H50Self"], "QPLEX-base-H50Self"), learners


def check_ema(namespace):
    torch.manual_seed(123)
    online = namespace["TeamLearner"]()
    target = deepcopy(online).eval().requires_grad_(False)
    buffers = {name: b.clone() for name, b in target.named_buffers()}
    assert buffers
    initial = {name: p.clone() for name, p in target.named_parameters()}
    with torch.no_grad():
        online.agent.head.bias.add_(1.0)
        online.mixer.weight_head[-1].bias.sub_(2.0)
    tau = 2.0 / (namespace["CFG"]["target_every"] + 1)
    assert namespace["CFG"]["target_every"] == 150
    online_params = dict(online.named_parameters())
    for step in range(1, 5):
        namespace["update_ema_target"](online, target, tau)
        for name, param in target.named_parameters():
            expected = torch.lerp(initial[name], online_params[name], 1.0 - (1.0 - tau) ** step)
            torch.testing.assert_close(param, expected, atol=2e-7, rtol=2e-6)
            assert not param.requires_grad and param.grad is None
    for name, buffer in target.named_buffers():
        torch.testing.assert_close(buffer, buffers[name], atol=0, rtol=0)
    print("PASS: EMA recurrence for actor and mixer, static buffers, frozen target")


def check_dueling(control, child):
    torch.manual_seed(123)
    parent = control["TeamLearner"]()
    reference_draw = torch.rand(8)
    torch.manual_seed(123)
    model = child["TeamLearner"]()
    torch.testing.assert_close(torch.rand(8), reference_draw, atol=0, rtol=0)
    common = model.state_dict()
    for name, tensor in parent.state_dict().items():
        torch.testing.assert_close(tensor, common[name], atol=0, rtol=0)
    q_input = torch.rand(81, 13, 13, 7)
    with torch.no_grad():
        expected = parent(q_input)
        actual = model(q_input)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        best_two = expected.topk(2).values
        separated = best_two[:, 0] - best_two[:, 1] > 1e-5
        assert separated.any()
        torch.testing.assert_close(actual[separated].argmax(-1), expected[separated].argmax(-1))
        model.agent.value_bias.add_(0.25)
        torch.testing.assert_close(model(q_input) - actual, torch.full_like(actual, 0.25))
    model(q_input)[:, 0].mean().backward()
    assert model.agent.value_weight.grad.abs().sum() > 0
    assert model.agent.head.weight.grad.abs().sum() > 0
    print("PASS: DuelingQ seeded Base parity, rankings, shared RNG, both head gradients")


def check_action_heads(control, namespace):
    torch.manual_seed(123)
    parent = control["QPLEXMixer"](n_agents=2)
    torch.manual_seed(123)
    mixer = namespace["QPLEXMixer"](n_agents=2)
    assert sum(p.numel() for p in mixer.parameters()) - sum(p.numel() for p in parent.parameters()) == 359
    actions = torch.tensor(list(product(range(3), repeat=2)))
    count = len(actions)
    alive = torch.ones(count, 2, dtype=torch.bool)
    features = torch.rand(count, 2, 32)
    state_features = torch.rand(count, 64)
    weights = mixer.advantage_weights(features, actions, alive, state_features)
    torch.testing.assert_close(weights, torch.ones_like(weights))
    weights.square().mean().backward()
    gate_gradient = mixer.state_gate.weight.grad
    head_gradient = mixer.weight_head[-1].weight.grad
    assert gate_gradient.isfinite().all() and gate_gradient.abs().sum() > 0
    assert head_gradient.isfinite().all() and not torch.equal(head_gradient[0], head_gradient[-1])

    q = torch.full((count, 2, bz.N_ACTIONS), -10.0)
    q[:, :, :3] = torch.tensor([[1.0, 1.0, 0.1], [1.0, 0.8, 0.0]])
    embeddings = torch.rand(1, 2, bz.N_ACTIONS, 32).expand(count, -1, -1, -1)
    state = torch.rand(1, 45, 45, 7).expand(count, -1, -1, -1)
    context = torch.rand(1, 2).expand(count, -1)
    with torch.no_grad():
        expected = parent(q, embeddings, actions, alive, state, context)
        torch.testing.assert_close(mixer(q, embeddings, actions, alive, state, context), expected)
        # Introduce action-conditioned differences while retaining positive weights.
        mixer.weight_head[-1].weight.normal_(std=0.6)
        mixer.state_gate.weight.normal_(std=0.2)
        weights = mixer.advantage_weights(features, actions, alive, state_features)
        assert weights.isfinite().all() and (weights > 0).all() and (weights.max() > weights.min())
        values = mixer(q, embeddings, actions, alive, state, context)
        assert actions[values == values.max()].tolist() == [[0, 0], [1, 0]]
        torch.testing.assert_close(
            values, mixer(q.flip(1), embeddings.flip(1), actions.flip(1), alive, state, context),
        )

        alive[:, 1] = False
        masked = mixer(q, embeddings, actions, alive, state, context)
        q[:, 1] = float("nan")
        corrupted = embeddings.clone()
        corrupted[:, 1] = float("nan")
        torch.testing.assert_close(masked, mixer(q, corrupted, actions, alive, state, context))
        assert actions[masked == masked.max()].tolist() == actions[actions[:, 0] != 2].tolist()
        alive.zero_()
        torch.testing.assert_close(
            mixer(q, corrupted, actions, alive, state, context), torch.zeros_like(masked),
        )
    print("PASS: ActionHeads unit initial scale, differentiated gradients, IGM, ties, masks and permutation")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        control, learners = check_bundles(out)
        check_ema(learners["QPLEX-EMA"])
        check_dueling(control, learners["QPLEX-DuelingQ"])
        check_action_heads(control, learners["QPLEX-ActionHeads"])
        for name, namespace in learners.items():
            check_update_and_export(namespace, out)
            print(f"PASS: {name} 81-slot Double Q update, terminal target, and TorchScript actor")
