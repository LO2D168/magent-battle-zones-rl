from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import battle_zones as bz
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build import ALGORITHM, CELL_FILES, PROTOCOLS, ROOT, build


def load_cells(path):
    return json.loads(path.read_bytes())["cells"]


def check_configuration(code, protocol):
    heuristic = object()
    draws = iter((0.25, 0.6, 0.9))
    rng = SimpleNamespace(random=lambda: next(draws))
    namespace = dict(
        heuristic_policy=heuristic,
        RandomPolicy=lambda **kwargs: object(),
        np=SimpleNamespace(random=SimpleNamespace(default_rng=lambda seed: rng)),
    )
    exec(code.split("# Staff Base policy:")[0], namespace)
    start = code.index("def make_opponent_sampler(")
    end = code.index("# WALL-CLOCK BUDGET:", start)
    exec(code[start:end], namespace)
    assert namespace["TRAINING_VERSION"] == f"{ALGORITHM}-{protocol}"
    assert namespace["TRAIN_SEEDS"] == {"easy": 123, "hard": 456}
    assert (namespace["EASY_MINUTES"], namespace["HARD_MINUTES"], namespace["TRAINING_LIMIT_SECONDS"]) == (25, 35, 3600)
    sample = namespace["make_opponent_sampler"](123)
    kinds = tuple(sample()[0] for _ in range(3))
    assert kinds == {
        "H50Self": ("heuristic", "self_play", "random"),
        "H50Self50": ("heuristic", "self_play", "self_play"),
        "H100": ("heuristic", "heuristic", "heuristic"),
    }[protocol]


def check_bundles(out):
    template = load_cells(ROOT / "notebooks/submission/A_value_based.ipynb")
    shared = None
    for protocol in PROTOCOLS:
        path = build(out, protocol)
        cells = load_cells(path)
        assert len(cells) == len(template)
        assert [i for i, (a, b) in enumerate(zip(cells, template)) if a != b] == list(CELL_FILES)
        sources = {i: "".join(cells[i]["source"]) for i in CELL_FILES}
        for i, name in CELL_FILES.items():
            assert (path.parent / name).read_text(encoding="utf-8") == sources[i]
        check_configuration(sources[9], protocol)
        sections = (sources[11], sources[13])
        if shared is None:
            shared = sections
        else:
            assert sections == shared

    namespace = dict(bz=bz, np=np, torch=torch, nn=nn, F=F, TRAINING_VERSION=f"{ALGORITHM}-H50Self")
    for code in shared:
        exec(code, namespace)
    return namespace


def check_mixer(namespace):
    actions = torch.tensor(list(product(range(3), repeat=2)))
    count = len(actions)
    q = torch.full((count, 2, bz.N_ACTIONS), -10.0)
    q[:, :, :3] = torch.tensor([[1.0, 0.9, 0.1], [1.0, 0.8, 0.0]])
    q.requires_grad_()
    embeddings = torch.zeros(count, 2, bz.N_ACTIONS, 32, requires_grad=True)
    state = torch.zeros(count, 45, 45, 7)
    context = torch.zeros(count, 2)
    alive = torch.ones(count, 2, dtype=torch.bool)
    mixer = namespace["QPLEXMixer"](n_agents=2)
    with torch.no_grad():
        initial = mixer(q, embeddings, actions, alive, state, context)
        torch.testing.assert_close(initial, q.gather(-1, actions[..., None]).squeeze(-1).mean(1))

        # Only action 0 contributes to pooled context. A teammate's action therefore
        # changes a slot's weight even when that slot's own action remains fixed.
        mixer.action_embedding[0].weight.zero_()
        mixer.action_embedding[0].bias.zero_()
        mixer.action_embedding[0].weight[0, 32] = 8.0
        mixer.weight_head[0].weight.zero_()
        mixer.weight_head[0].bias.zero_()
        mixer.weight_head[0].weight[0, 32 + 64] = 1.0
        mixer.weight_head[-1].weight[0, 0] = 1.0
        encoded = mixer.state_encoder(state, context)
        weights = mixer.advantage_weights(embeddings[:, :, 0], actions, alive, encoded)
        assert (weights > 0).all() and weights[2, 1] > weights[5, 1]

    values = mixer(q, embeddings, actions, alive, state, context)
    assert actions[values.argmax()].tolist() == [0, 0]
    assert values[5] > values[2]  # Q_0(1) < Q_0(0), with agent 1 fixed at action 2.
    values.sum().backward()
    assert torch.isfinite(q.grad).all() and torch.isfinite(embeddings.grad).all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in mixer.parameters())

    with torch.no_grad():
        tied = q.clone()
        tied[:, 0, 1] = tied[:, 0, 0]
        values = mixer(tied, embeddings, actions, alive, state, context)
        assert actions[values == values.max()].tolist() == [[0, 0], [1, 0]]
        torch.testing.assert_close(
            values, mixer(tied.flip(1), embeddings.flip(1), actions.flip(1), alive, state, context),
        )
        alive[:, 1] = False
        single = mixer(tied, embeddings, actions, alive, state, context)
        assert actions[single == single.max()].tolist() == actions[actions[:, 0] != 2].tolist()
        tied[:, 1] = float("nan")
        corrupted = embeddings.clone()
        corrupted[:, 1] = float("nan")
        torch.testing.assert_close(single, mixer(tied, corrupted, actions, alive, state, context))
        torch.testing.assert_close(
            mixer(tied, corrupted, actions, torch.zeros_like(alive), state, context), torch.zeros_like(single),
        )


def check_update_and_export(namespace, out):
    torch.manual_seed(123)
    batch, slots = 2, namespace["TEAM_SLOTS"]
    online = namespace["TeamLearner"]()
    target = deepcopy(online).eval()
    with torch.no_grad():
        online.agent.head.bias[0] = 5.0
        target.agent.head.bias[1] = 5.0
    observations = torch.rand(batch, 2, slots, 13, 13, 7)
    states = torch.rand(batch, 2, 45, 45, 7)
    current_context = torch.rand(batch, 2)
    next_context = torch.rand(batch, 2)
    actions = torch.randint(0, bz.N_ACTIONS, (batch, slots))
    alive = torch.arange(slots).expand(batch, -1) < slots - 1
    bootstrap = alive.clone()
    bootstrap[1, 0] = False
    labels = torch.zeros(batch, slots, bz.N_ACTIONS, dtype=torch.bool)
    labels[..., 2] = alive
    team = torch.cat((torch.tensor([[0.3, 0.0], [0.2, 1.0]]), current_context, next_context), dim=-1)
    slot_data = torch.stack((actions, alive, bootstrap, alive), dim=-1).float()

    captured = {}

    def capture_target(_, inputs, output):
        q, _, selected, mask, state, context = inputs
        assert (selected == 0).all() and (q.argmax(-1) == 1).all()
        torch.testing.assert_close(mask, bootstrap)
        torch.testing.assert_close(state, states[:, 1])
        torch.testing.assert_close(context, next_context)
        assert not output.requires_grad and output[0].abs() > 0
        captured["future"] = output

    target.mixer.register_forward_hook(capture_target)
    online.mixer.register_forward_hook(lambda _, args, output: captured.update(current=output))
    cfg = namespace["CFG"]
    td, risk, teacher, value = namespace["team_losses"](
        online, target, (observations, states, slot_data, labels, team), cfg, "cpu",
    )
    expected = team[:, 0] + cfg["gamma"] * captured["future"].masked_fill(team[:, 1] == 0, 0.0)
    torch.testing.assert_close(td, F.smooth_l1_loss(captured["current"], expected))
    assert torch.stack((td, risk, teacher, value)).isfinite().all()
    (td + cfg["risk_loss_weight"] * risk + cfg["teacher_weight"] * teacher).backward()
    assert online.agent.head.weight.grad.abs().sum() > 0
    assert online.mixer.weight_head[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in target.parameters())
    assert all(p.grad is not None and p.grad.isfinite().all() for p in online.parameters())

    optimizer = torch.optim.Adam(online.parameters(), lr=cfg["lr"])
    optimizer.step()
    assert all(p.isfinite().all() for p in online.parameters())
    actor_path = namespace["save_policy"](online, out / "actor.pt")
    actor = torch.jit.load(str(actor_path))
    assert not any("mixer" in key for key in actor.state_dict())
    for count in (1, 17, slots):
        crop = observations[0, 0, :count]
        logits = actor(crop)
        assert logits.shape == (count, bz.N_ACTIONS) and logits.isfinite().all()
        torch.testing.assert_close(logits.argmax(-1), online(crop).argmax(-1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        namespace = check_bundles(out)
        check_mixer(namespace)
        check_update_and_export(namespace, out)
    print("PASS: protocols, protected cells, IGM, masks, Double Q, finite update, and local export")
