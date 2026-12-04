import argparse
import ast
import json
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import battle_zones as bz
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from build import OUTPUT, PROTOCOL_OUTPUT, VERSION


def load_cells(network, learning, version=VERSION):
    ns = dict(bz=bz, np=np, torch=torch, nn=nn, F=F, TRAINING_VERSION=version)
    exec(compile(network, "network", "exec"), ns)
    exec(compile(learning, "learning", "exec"), ns)
    return ns


def fixture():
    torch.manual_seed(71)
    crops = torch.zeros((4, 81, 13, 13, 7))
    crops[..., 6, 6, 1] = 1
    crops[..., 6, 6, 2] = torch.rand((4, 81))
    crops[..., 6, 7, 3] = torch.randint(2, (4, 81))
    crops[..., 6, 7, 4] = 0.8
    alive = torch.rand((4, 81)) > 0.2
    q = torch.randn((4, 81))
    states = torch.rand((4, 45, 45, 7))
    context = torch.rand((4, 2))
    return q, alive, states, context, crops


def check_mixer(mixer, q, alive, states, context, crops):
    with torch.no_grad():
        mixer.hyper_b1.bias.fill_(0.17)
        mixer.hyper_v[-1].bias.fill_(0.9)
        encoded = mixer.state_encoder(states, context)
        permutation = torch.randperm(81)
        rows = mixer.context_weights(encoded, context, crops, alive)
        permuted = mixer.context_weights(encoded, context, crops[:, permutation], alive[:, permutation])
        assert (rows > 0).all()
        assert rows[0, alive[0]].std(dim=0).max() > 0
        torch.testing.assert_close(rows[:, permutation], permuted)
        a = mixer(q, alive, states, context, crops)
        b = mixer(q[:, permutation], alive[:, permutation], states, context, crops[:, permutation])
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
        q_dead = q.masked_fill(~alive, torch.nan)
        crops_dead = crops.masked_fill(~alive[..., None, None, None], torch.nan)
        torch.testing.assert_close(mixer(q_dead, alive, states, context, crops_dead), a)
        no_live = torch.zeros_like(alive)
        w2 = F.softplus(mixer.hyper_w2(encoded)) / mixer.mix_dim
        state_only = (F.elu(mixer.hyper_b1(encoded)) * w2).sum(-1) + mixer.hyper_v(encoded).squeeze(-1)
        torch.testing.assert_close(mixer(torch.full_like(q, torch.nan), no_live, states, context,
                                         torch.full_like(crops, torch.nan)), state_only)

    q_live = q.clone().requires_grad_(True)
    result = mixer(q_live, alive, states, context, crops)
    gradient = torch.autograd.grad(result.sum(), q_live)[0]
    assert torch.isfinite(gradient).all()
    assert (gradient[alive] > 0).all() and not gradient[~alive].any()
    perm_q = q[:, permutation].clone().requires_grad_(True)
    perm_result = mixer(perm_q, alive[:, permutation], states, context, crops[:, permutation])
    perm_gradient = torch.autograd.grad(perm_result.sum(), perm_q)[0]
    torch.testing.assert_close(perm_gradient, gradient[:, permutation], atol=1e-7, rtol=1e-5)

    options = torch.tensor([[-1., 0.2, 0.7], [0.6, -0.1, -0.3]])
    candidates = torch.zeros((9, 81))
    candidates[:, :2] = torch.tensor([[options[0, i], options[1, j]] for i, j in product(range(3), repeat=2)])
    live_two = (torch.arange(81) < 2).expand(9, -1)
    with torch.no_grad():
        scores = mixer(candidates, live_two, states[:1].expand(9, -1, -1, -1),
                       context[:1].expand(9, -1), crops[:1].expand(9, -1, -1, -1, -1))
    assert scores.argmax().item() == 6


def check_learning(ns, online, fixture_data):
    _, alive, states, context, obs = fixture_data
    following = obs.clone()
    following[..., 6, 6, 2] *= 0.5
    pair = torch.stack((obs, following), dim=1)
    state_pair = torch.stack((states, states * 0.25), dim=1)
    bootstrap = alive.clone()
    bootstrap[0] = False
    slots = torch.stack((torch.zeros_like(alive), alive, bootstrap, alive), dim=-1).float()
    labels = torch.zeros((4, 81, 21), dtype=torch.bool)
    labels[:, :, 17] = True
    team = torch.cat((torch.rand((4, 1)), torch.tensor([[0.], [1.], [1.], [1.]]),
                      context, context * 0.5), dim=-1)
    target = deepcopy(online).eval().requires_grad_(False)
    calls = []

    def record_mix(_, inputs, output):
        calls.append((inputs[4], output))

    online.mixer.register_forward_hook(record_mix)
    target.mixer.register_forward_hook(record_mix)
    td, risk, margin, value = ns["team_losses"](
        online, target, (pair, state_pair, slots, labels, team), ns["CFG"], "cpu",
    )
    assert torch.isfinite(torch.stack((td, risk, margin, value))).all()
    (current_crops, current_value), (next_crops, future_value) = calls
    torch.testing.assert_close(current_crops, obs.reshape(-1, 13, 13, 7), atol=0, rtol=0)
    torch.testing.assert_close(next_crops, following.reshape(-1, 13, 13, 7), atol=0, rtol=0)
    assert future_value[0] != 0.0 and not future_value.requires_grad
    expected = team[:, 0] + ns["CFG"]["gamma"] * future_value.masked_fill(team[:, 1] == 0, 0.0)
    torch.testing.assert_close(td, F.smooth_l1_loss(current_value, expected))
    td.backward()
    assert online.mixer.weight_projection.weight.grad.abs().sum() > 0
    assert online.agent.head.weight.grad.abs().sum() > 0
    assert all(param.grad is None for param in target.parameters())


def verify(template_path, control_path):
    path = OUTPUT / f"A_value_based_{VERSION}.ipynb"
    made = json.loads(path.read_bytes())
    template = json.loads(template_path.read_bytes())
    control = json.loads(control_path.read_bytes())

    def source(notebook, index):
        return "".join(notebook["cells"][index]["source"])

    assert len(made["cells"]) == len(template["cells"]) == len(control["cells"])
    assert [i for i, (a, b) in enumerate(zip(made["cells"], template["cells"])) if a != b] == [11, 13]
    for index, name in ((9, "config"), (11, "network"), (13, "learning")):
        assert source(made, index) == (OUTPUT / f"cell_{index:02d}_{name}.py").read_text(encoding="utf-8")
    for i in (5, 7, 17, 19):
        assert source(made, i).strip() == source(control, i).strip()
    config = source(made, 9).replace("        Path('opponents/heuristic'),\n", "")
    assert config.strip() == source(control, 9).strip()

    old_net, old_learning = source(control, 11), source(control, 13)
    new_net, new_learning = source(made, 11), source(made, 13)
    old_functions = {n.name: ast.dump(n) for n in ast.parse(old_learning).body if isinstance(n, ast.FunctionDef)}
    new_functions = {n.name: ast.dump(n) for n in ast.parse(new_learning).body if isinstance(n, ast.FunctionDef)}
    assert {n for n in new_functions if old_functions[n] != new_functions[n]} == {"team_losses", "train_one_setting"}
    base = load_cells(old_net, old_learning)
    ns = load_cells(new_net, new_learning)
    assert base["CFG"] == ns["CFG"]
    features = fixture()
    torch.manual_seed(123)
    baseline = base["TeamLearner"]()
    torch.manual_seed(123)
    model = ns["TeamLearner"]()
    for key, tensor in baseline.agent.state_dict().items():
        torch.testing.assert_close(tensor, model.agent.state_dict()[key], atol=0, rtol=0)

    base_count = sum(param.numel() for param in baseline.mixer.parameters())
    context_count = sum(param.numel() for param in model.mixer.parameters())
    print(f"Mixer parameters {base_count:,} -> {context_count:,}")
    check_mixer(model.mixer, *features)
    check_learning(ns, model, features)
    with TemporaryDirectory() as tmp:
        actor_path = Path(tmp) / "actor.pt"
        ns["save_policy"](model, actor_path)
        actor = torch.jit.load(str(actor_path))
        assert all("mixer" not in name for name in actor.state_dict())
        expected = base["PolicyLogits"](baseline.agent).eval()
        with torch.no_grad():
            for count in (1, 17, 81):
                obs = features[-1][0, :count]
                logits = actor(obs)
                assert logits.shape == (count, 21) and logits.isfinite().all()
                torch.testing.assert_close(logits, expected(obs), atol=0, rtol=0)


def verify_protocols(template_path, protocol_root):
    template = json.loads(template_path.read_bytes())["cells"]
    protocols = {
        "H100": (377409055, 1.0, 0.0, 0.0),
        "HT50Self": (377409821, 0.5, 0.3, 0.2),
        "H50Self50": (377431938, 0.5, 0.5, 0.0),
    }
    shared_learning = None
    for protocol, (control_id, h8_ratio, self_ratio, random_ratio) in protocols.items():
        version = f"{VERSION}-{protocol}"
        directory = protocol_root / version
        cells = json.loads((directory / f"A_value_based_{version}.ipynb").read_bytes())["cells"]
        assert len(cells) == len(template)
        assert [i for i, (a, b) in enumerate(zip(cells, template)) if a != b] == [9, 11, 13]
        assert all(not cell.get("outputs") for cell in cells)
        config, network, learning = ("".join(cells[i]["source"]) for i in (9, 11, 13))
        for filename, source in (("09_config", config), ("11_network", network), ("13_learning", learning)):
            assert (directory / f"cell_{filename}.py").read_text(encoding="utf-8") == source
        if shared_learning is None:
            shared_learning = cells[11], cells[13]
        assert (cells[11], cells[13]) == shared_learning

        config_ast = ast.parse(config)
        assignments = {node.targets[0].id: node.value for node in config_ast.body
                       if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
        assert ast.literal_eval(assignments["TRAINING_VERSION"]) == version
        assert ast.literal_eval(assignments["V2_PE_CONTROL_ID"]) == control_id
        assert tuple(ast.literal_eval(assignments[k]) for k in ("HEURISTIC_RATIO", "SELF_PLAY_RATIO", "RANDOM_RATIO")) == (
            h8_ratio, self_ratio, random_ratio,
        )
        assert ast.literal_eval(assignments["TRAIN_SEEDS"]) == {"easy": 123, "hard": 456}
        assert [ast.literal_eval(assignments[key]) for key in ("EASY_MINUTES", "HARD_MINUTES")] == [25.0, 30.0]
        sampler = next(node for node in config_ast.body if isinstance(node, ast.FunctionDef)
                       and node.name == "make_opponent_sampler")
        sampler_code = compile(ast.Module(body=[sampler], type_ignores=[]), "sampler", "exec")
        for seed in (123, 456):
            rng = np.random.default_rng(seed + 900)
            h8 = object()
            ns = dict(np=np, heuristic_policy=h8, RandomPolicy=lambda seed: seed, HEURISTIC_RATIO=h8_ratio,
                      SELF_PLAY_RATIO=self_ratio, TRAIN_OPPONENT_MODE=ast.literal_eval(assignments["TRAIN_OPPONENT_MODE"]))
            exec(sampler_code, ns)
            sample = ns["make_opponent_sampler"](seed)
            for draw in rng.random(2_000):
                expected = ("heuristic", h8) if draw < h8_ratio else ("self_play", None)
                if draw >= h8_ratio + self_ratio:
                    expected = ("random", seed + 901)
                assert sample() == expected

    ns = load_cells(network, learning, version)
    ns["DEVICE"] = torch.device("cpu")
    actor = ns["TeamLearner"]().eval()
    obs = fixture()[-1][0, :17]
    with torch.inference_mode():
        expected = actor(obs).argmax(-1).numpy()
    np.testing.assert_array_equal(ns["self_play_actions"](actor, obs.numpy()), expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--verify-protocols", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify(args.template, args.control)
    print("PASS: protected cells, aligned replay, monotonicity, permutation, masks, gradients and TorchScript")
    if args.verify_protocols:
        verify_protocols(args.template, PROTOCOL_OUTPUT)
        print("PASS: named variants differ only in configuration, with seeded sampling and live self-play")
