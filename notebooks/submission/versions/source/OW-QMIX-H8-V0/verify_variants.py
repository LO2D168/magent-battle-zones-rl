from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import battle_zones as bz
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import build as base
import build_variants as variants


V52_CELL11_SHA256 = "3880dac937cbce0d2ebc81aad31480b0a4a72935786faf722f0f5aa09e31b526"


def load_cells(path):
    return json.loads(path.read_bytes())["cells"]


def cell_source(cells, index):
    return "".join(cells[index]["source"])


def load_learner(cells, name):
    namespace = dict(bz=bz, np=np, torch=torch, nn=nn, F=F, TRAINING_VERSION=name)
    for index in (11, 13):
        exec(compile(cell_source(cells, index), f"cell_{index}", "exec"), namespace)
    return namespace


def check_bundles(out):
    template = json.loads(base.read_base(f"{base.SUBMISSION}/A_value_based.ipynb"))["cells"]
    controls = {}
    control_paths = {}
    for protocol in variants.PROTOCOLS:
        path = variants.build(out, variants.CONTROL, protocol)
        cells = load_cells(path)
        assert len(cells) == len(template)
        assert [i for i, pair in enumerate(zip(cells, template)) if pair[0] != pair[1]] == [9, 11, 13]
        assert all(not cell.get("outputs") for cell in cells)
        for index, paste_file in variants.CELL_FILES.items():
            assert cell_source(cells, index) == (path.parent / paste_file).read_text(encoding="utf-8")
        digest = hashlib.sha256(cell_source(cells, 11).rstrip("\n").encode("utf-8")).hexdigest()
        assert digest == V52_CELL11_SHA256
        controls[protocol] = cells
        control_paths[protocol] = path

    # Controls share identical §§5-6 across all protocols and differ only in §4.
    ref_control = (controls["HT50Self"][11], controls["HT50Self"][13])
    for protocol in variants.PROTOCOLS[1:]:
        assert (controls[protocol][11], controls[protocol][13]) == ref_control

    # Verify configurable Hard budget on control.
    shorter_ctrl = variants.build(out / "25-30", variants.CONTROL, "HT50Self", hard_minutes=30)
    shorter_ctrl_cells = load_cells(shorter_ctrl)
    assert [i for i, pair in enumerate(zip(shorter_ctrl_cells, controls["HT50Self"])) if pair[0] != pair[1]] == [9]
    assert cell_source(shorter_ctrl_cells, 9) == cell_source(controls["HT50Self"], 9).replace(
        "HARD_MINUTES = 35.0\n", "HARD_MINUTES = 30.0\n", 1,
    )

    learners = {variants.CONTROL: load_learner(controls["HT50Self"], f"{variants.CONTROL}-HT50Self")}
    for name, edits in variants.VARIANTS.items():
        expected_changed = sorted({9, *edits.keys()})
        reference = None
        for protocol, control in controls.items():
            path = variants.build(out, name, protocol)
            cells = load_cells(path)
            assert len(cells) == len(template) == len(control)
            assert [i for i, pair in enumerate(zip(cells, template)) if pair[0] != pair[1]] == [9, 11, 13]
            assert [i for i, pair in enumerate(zip(cells, control)) if pair[0] != pair[1]] == expected_changed
            assert all(not cell.get("outputs") for cell in cells)
            for index, paste_file in variants.CELL_FILES.items():
                assert cell_source(cells, index) == (path.parent / paste_file).read_text(encoding="utf-8")
            control_config = cell_source(control, 9)
            expected_config = control_config.replace(
                f"TRAINING_VERSION = '{variants.CONTROL}-{protocol}'",
                f"TRAINING_VERSION = '{name}-{protocol}'",
            )
            assert cell_source(cells, 9) == expected_config
            if name == "OW-QMIX-H8-ContextMixer":
                expected_learning = cell_source(control, 13).replace(
                    "value = online.mix(chosen_q, alive, state_now, ctx_now)",
                    "value = online.mix(chosen_q, alive, state_now, ctx_now, obs)",
                    1,
                )
                assert cell_source(cells, 13) == expected_learning
            if name == "OW-QMIX-H8-EMA":
                shorter = variants.build(out / "25-30", name, protocol, hard_minutes=30)
                shorter_cells = load_cells(shorter)
                assert len(shorter_cells) == len(cells)
                assert [i for i, pair in enumerate(zip(shorter_cells, cells)) if pair[0] != pair[1]] == [9]
                assert cell_source(shorter_cells, 9) == expected_config.replace(
                    "HARD_MINUTES = 35.0\n", "HARD_MINUTES = 30.0\n", 1,
                )
            learner_sources = (cells[11], cells[13])
            if reference is None:
                reference = learner_sources
                learners[name] = load_learner(cells, f"{name}-{protocol}")
            else:
                assert learner_sources == reference
        print(f"PASS: {name} bundles match protected cells, paste files, and minimal diffs across {variants.PROTOCOLS}")
    return learners


def check_ema(namespace):
    # Known-tensor check for exact one-step value and geometric contraction.
    toy_online = nn.Linear(2, 1, bias=False)
    toy_target = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        toy_online.weight.copy_(torch.tensor([[10.0, -4.0]]))
        toy_target.weight.copy_(torch.tensor([[2.0, 6.0]]))
    toy_target.requires_grad_(False)
    tau = 2.0 / (namespace["CFG"]["target_every"] + 1)
    assert namespace["CFG"]["target_every"] == 150
    namespace["update_ema_target"](toy_online, toy_target, tau)
    expected_toy = (1.0 - tau) * torch.tensor([[2.0, 6.0]]) + tau * torch.tensor([[10.0, -4.0]])
    torch.testing.assert_close(toy_target.weight, expected_toy, atol=1e-6, rtol=1e-6)

    # Full OWQMixNet check covering actor, mixer, and centralized critic.
    torch.manual_seed(123)
    online = namespace["TeamLearner"]()
    target = deepcopy(online).eval().requires_grad_(False)
    buffers = {name: b.clone() for name, b in target.named_buffers()}
    assert buffers
    initial = {name: p.clone() for name, p in target.named_parameters()}
    with torch.no_grad():
        online.agent.head.bias.add_(1.0)
        online.mixer.hyper_w1[-1].bias.sub_(2.0)
        online.critic.agent.head.bias.add_(0.75)
        online.critic.mixer[-1].bias.sub_(1.5)
    online_params = dict(online.named_parameters())
    init_err = {name: (initial[name] - online_params[name]).norm() for name in initial}
    for step in range(1, 6):
        namespace["update_ema_target"](online, target, tau)
        for name, param in target.named_parameters():
            expected = torch.lerp(initial[name], online_params[name], 1.0 - (1.0 - tau) ** step)
            torch.testing.assert_close(param, expected, atol=2e-7, rtol=2e-6)
            err = (param - online_params[name]).norm()
            torch.testing.assert_close(err, init_err[name] * ((1.0 - tau) ** step), atol=2e-6, rtol=2e-5)
            assert not param.requires_grad and param.grad is None
            assert param.dtype == torch.float32
    for name, buffer in target.named_buffers():
        torch.testing.assert_close(buffer, buffers[name], atol=0, rtol=0)
    print("PASS: OW-QMIX-H8-EMA exact recurrence across agent/mixer/critic, contraction, static buffers, frozen FP32 target")


def check_dueling(control, child):
    assert child["Q_ARCHITECTURE"] == "local_dueling_risk_q"
    assert child["MIXER_ARCHITECTURE"] == control["MIXER_ARCHITECTURE"]
    torch.manual_seed(123)
    parent = control["TeamLearner"]()
    reference_draw = torch.rand(8)
    torch.manual_seed(123)
    model = child["TeamLearner"]()
    torch.testing.assert_close(torch.rand(8), reference_draw, atol=0, rtol=0)

    # Shared parameters match Base bit-for-bit; critic remains completely unchanged.
    common = model.state_dict()
    for name, tensor in parent.state_dict().items():
        torch.testing.assert_close(tensor, common[name], atol=0, rtol=0)
    assert tuple(model.critic.state_dict()) == tuple(parent.critic.state_dict())
    for name, tensor in parent.critic.state_dict().items():
        torch.testing.assert_close(tensor, model.critic.state_dict()[name], atol=0, rtol=0)
    assert sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in parent.parameters()) == 129

    q_input = torch.rand(81, 13, 13, 7)
    with torch.no_grad():
        expected = parent(q_input)
        actual = model(q_input)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        best_two = expected.topk(2).values
        separated = best_two[:, 0] - best_two[:, 1] > 1e-5
        assert separated.any()
        torch.testing.assert_close(actual[separated].argmax(-1), expected[separated].argmax(-1))

        # Constant value shift preserves all rankings and shifts every action uniformly.
        model.agent.value_bias.add_(0.25)
        shifted = model(q_input)
        torch.testing.assert_close(shifted - actual, torch.full_like(actual, 0.25))
        torch.testing.assert_close(shifted[separated].argmax(-1), expected[separated].argmax(-1))
        model.agent.value_bias.sub_(0.25)

        # Permuting u(o, a) rows permutes Q_i(o, a) identically.
        perm = torch.arange(bz.N_ACTIONS - 1, -1, -1)
        permuted = deepcopy(model)
        permuted.agent.head.weight.copy_(model.agent.head.weight[perm])
        permuted.agent.head.bias.copy_(model.agent.head.bias[perm])
        torch.testing.assert_close(permuted(q_input), actual[:, perm], atol=1e-6, rtol=1e-6)

    model(q_input)[:, 0].mean().backward()
    assert model.agent.value_weight.grad.abs().sum() > 0
    assert model.agent.head.weight.grad.abs().sum() > 0
    print("PASS: OW-QMIX-H8-DuelingQ init parity, RNG, unchanged critic, permutation ranking, both head gradients")


def check_context_mixer(control, child):
    assert child["MIXER_ARCHITECTURE"] == "ow_qmix_context_mixer_v0"
    assert child["Q_ARCHITECTURE"] == control["Q_ARCHITECTURE"]

    n_agents = 4
    torch.manual_seed(123)
    parent_mixer = control["QMixMixer"](n_agents=n_agents)
    torch.manual_seed(123)
    ctx_mixer = child["ContextQMixMixer"](n_agents=n_agents)
    for name, tensor in parent_mixer.state_dict().items():
        torch.testing.assert_close(tensor, ctx_mixer.state_dict()[name], atol=0, rtol=0)
    assert sum(p.numel() for p in ctx_mixer.parameters()) - sum(p.numel() for p in parent_mixer.parameters()) == 2433

    # Build batch with mixed live/dead slots AND one all-dead row.
    torch.manual_seed(7)
    bsz = 3
    obs = torch.rand(bsz, n_agents, 13, 13, 7)
    obs[:, :, 6, 6, 1] = 1.0  # mark center ally present so LocalFeatures is non-zero
    state = torch.rand(bsz, 45, 45, 7)
    context = torch.rand(bsz, 2)
    alive = torch.tensor([
        [True, True, True, False],
        [True, False, True, False],
        [False, False, False, False],
    ])
    chosen_q = torch.tensor([
        [0.4, -0.3, 1.2, 5.0],
        [-0.7, 3.0, 0.9, -2.0],
        [1.0, 2.0, 3.0, 4.0],
    ], requires_grad=True)

    # Exact parity at initialization when all g_i == 1.
    enc = ctx_mixer.state_encoder(state, context)
    init_gates = ctx_mixer.credit_gates(enc, alive, obs)
    torch.testing.assert_close(init_gates, torch.ones_like(init_gates), atol=0, rtol=0)
    init_out = ctx_mixer(chosen_q, alive, state, context, obs)
    ref_out = parent_mixer(chosen_q, alive, state, context)
    torch.testing.assert_close(init_out, ref_out, atol=0, rtol=0)

    # Even at zero-initialized gate projection, context_gate receives finite non-zero gradients.
    init_out.sum().backward()
    assert ctx_mixer.context_gate[-1].weight.grad.isfinite().all()
    assert ctx_mixer.context_gate[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None or p.grad.isfinite().all() for p in ctx_mixer.parameters())
    ctx_mixer.zero_grad(set_to_none=True)
    chosen_q.grad = None

    # Perturb context_gate so gates vary across live agents while staying positive with live mean 1.
    with torch.no_grad():
        ctx_mixer.context_gate[-1].weight.normal_(std=0.8)
        ctx_mixer.context_gate[-1].bias.fill_(0.2)

    enc = ctx_mixer.state_encoder(state, context)
    gates = ctx_mixer.credit_gates(enc, alive, obs)
    assert gates.isfinite().all() and (gates > 0).all()
    assert gates[0, :3].max() > gates[0, :3].min()
    torch.testing.assert_close(gates[0, :3].mean(), torch.tensor(1.0), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(gates[1, [0, 2]].mean(), torch.tensor(1.0), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(gates[2], torch.ones(n_agents), atol=0, rtol=0)
    torch.testing.assert_close(gates[~alive], torch.ones_like(gates[~alive]), atol=0, rtol=0)

    # Monotonicity on live slots, exact zero derivative on dead slots.
    q_tot = ctx_mixer(chosen_q, alive, state, context, obs)
    q_tot.sum().backward()
    assert chosen_q.grad.isfinite().all()
    assert (chosen_q.grad[alive] > 0).all()
    assert (chosen_q.grad[~alive] == 0).all()
    assert all(p.grad is None or p.grad.isfinite().all() for p in ctx_mixer.parameters())

    with torch.no_grad():
        bumped = chosen_q.detach().clone()
        bumped[0, 1] += 0.5
        assert ctx_mixer(bumped, alive, state, context, obs)[0] > q_tot.detach()[0]

    # Corrupted / NaN dead slots must not affect forward output or backward gradients.
    ctx_mixer.zero_grad(set_to_none=True)
    corrupted_obs = obs.clone()
    corrupted_obs[~alive] = float("nan")
    corrupted_q = chosen_q.detach().clone()
    corrupted_q[~alive] = float("nan")
    corrupted_q.requires_grad_(True)
    corrupted_out = ctx_mixer(corrupted_q, alive, state, context, corrupted_obs)
    torch.testing.assert_close(corrupted_out, q_tot.detach(), atol=0, rtol=0)
    corrupted_out.sum().backward()
    assert corrupted_q.grad[alive].isfinite().all()
    torch.testing.assert_close(corrupted_q.grad[alive], chosen_q.grad[alive], atol=0, rtol=0)
    assert (corrupted_q.grad[~alive] == 0).all()
    assert all(p.grad is None or p.grad.isfinite().all() for p in ctx_mixer.parameters())

    # Next-step crops and bootstrap mask work cleanly on target.mix as well.
    torch.manual_seed(123)
    target = deepcopy(child["TeamLearner"](n_agents=n_agents)).eval().requires_grad_(False)
    with torch.no_grad():
        target.mixer.context_gate[-1].weight.normal_(std=0.8)
    next_obs = obs.flip((-2,)).clone()
    bootstrap = torch.tensor([[True, False, True, False], [False, False, False, False], [True, True, False, False]])
    next_q = torch.randn(bsz, n_agents)
    clean_next = target.mix(next_q, bootstrap, state * 0.5, context * 0.5, next_obs)
    dead_next_obs = next_obs.clone()
    dead_next_obs[~bootstrap] = float("nan")
    torch.testing.assert_close(
        clean_next, target.mix(next_q, bootstrap, state * 0.5, context * 0.5, dead_next_obs), atol=0, rtol=0,
    )
    live_next_obs = next_obs.clone()
    live_next_obs[0, 0] = 1.0 - live_next_obs[0, 0]
    live_next_obs[0, 0, 6, 6, 1] = 1.0
    changed_next = target.mix(next_q, bootstrap, state * 0.5, context * 0.5, live_next_obs)
    assert not torch.allclose(clean_next[0], changed_next[0])
    torch.testing.assert_close(clean_next[1:], changed_next[1:], atol=0, rtol=0)
    print("PASS: OW-QMIX-H8-ContextMixer g_i=1 parity, positivity, live-mean=1, monotonicity, NaN-safe dead/all-dead masks, next-step crops")


def check_loss_rule(ns):
    values = torch.tensor([0.0, 1.0, 2.0], requires_grad=True)
    center = torch.tensor([0.0, 2.0, 3.0], requires_grad=True)
    target = torch.ones(3, requires_grad=True)
    td, central_td, mean_weight = ns["ow_td_losses"](values, center, target, 0.1)
    torch.testing.assert_close(td, torch.tensor(1.1 / 3))
    torch.testing.assert_close(central_td, torch.tensor(2.0))
    torch.testing.assert_close(mean_weight, torch.tensor(1.2 / 3))
    (td + central_td).backward()
    torch.testing.assert_close(values.grad, torch.tensor([-2.0, 0.0, 0.2]) / 3)
    assert target.grad is None and not mean_weight.requires_grad


def check_ow_update_and_export(name, ns, out):
    check_loss_rule(ns)
    torch.manual_seed(123)
    online = ns["TeamLearner"]().to(memory_format=torch.channels_last)
    assert {id(p) for p in online.critic.parameters()}.isdisjoint({id(p) for p in online.agent.parameters()})
    slots = ns["TEAM_SLOTS"]
    obs = torch.rand(2, slots, 13, 13, 7)
    obs[:, :, 6, 6, 1] = 1.0
    next_obs = obs.flip((-2,))
    state = torch.rand(2, 45, 45, 7)
    next_state = state * 0.25
    context = torch.rand(2, 2)
    actions = torch.randint(0, bz.N_ACTIONS, (2, slots))
    alive = torch.arange(slots).expand(2, -1) < slots - 1
    bootstrap = alive.clone()
    bootstrap[0] = False
    bootstrap[1, 0] = False
    team = torch.cat((torch.tensor([[0.3, 0.0], [0.2, 1.0]]), context, context * 0.5), dim=-1)
    slot_data = torch.stack((actions, alive, bootstrap, alive), dim=-1).float()
    labels = torch.zeros(2, slots, bz.N_ACTIONS, dtype=torch.bool)
    labels[..., 17] = True
    batch = (torch.stack((obs, next_obs), 1), torch.stack((state, next_state), 1), slot_data, labels, team)

    target = deepcopy(online).eval().requires_grad_(False)
    with torch.no_grad():
        for param in target.agent.parameters():
            param.zero_()
        target.agent.head.bias[20] = 1.0
        greedy = online(next_obs.flatten(0, 1)).reshape(2, slots, -1).argmax(-1)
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

    def capture_mixer(_, inputs, output):
        torch.testing.assert_close(inputs[1], alive)
        if name == "OW-QMIX-H8-ContextMixer":
            assert len(inputs) == 5
            torch.testing.assert_close(inputs[4], obs.flatten(0, 1))
        else:
            assert len(inputs) == 4
        outputs["value"] = output

    hooks = (
        target.critic.register_forward_hook(capture_next),
        online.critic.register_forward_hook(capture_current),
        online.mixer.register_forward_hook(capture_mixer),
    )
    td, central_td, risk, teacher, value, mean_weight = ns["team_losses"](online, target, batch, ns["CFG"], "cpu")
    for hook in hooks:
        hook.remove()

    assert torch.stack((td, central_td, risk, teacher, value, mean_weight)).isfinite().all()
    future = outputs["future"].clone()
    future[0] = 0.0
    expected = team[:, 0] + ns["CFG"]["gamma"] * future
    compare_td = ns["ow_td_losses"](outputs["value"], outputs["central"], expected, ns["CFG"]["ow_alpha"])
    for actual, reference in zip((td, central_td, mean_weight), compare_td):
        torch.testing.assert_close(actual, reference)

    # Independent gradient routing between monotonic and central branches.
    assert torch.autograd.grad(td, online.critic.agent.head.weight, allow_unused=True, retain_graph=True)[0] is None
    assert torch.autograd.grad(central_td, online.agent.head.weight, allow_unused=True, retain_graph=True)[0] is None

    optimizer = torch.optim.Adam(online.parameters(), lr=ns["CFG"]["lr"])
    loss = td + ns["CFG"]["central_td_weight"] * central_td + ns["CFG"]["risk_loss_weight"] * risk + ns["CFG"]["teacher_weight"] * teacher
    loss.backward()
    assert online.mixer.hyper_w1[-1].weight.grad.abs().sum() > 0
    assert online.agent.head.weight.grad.abs().sum() > 0
    assert online.critic.agent.head.weight.grad.abs().sum() > 0
    if name == "OW-QMIX-H8-DuelingQ":
        assert online.agent.value_weight.grad.abs().sum() > 0
    if name == "OW-QMIX-H8-ContextMixer":
        assert online.mixer.context_gate[-1].weight.grad.abs().sum() > 0
    assert all(param.grad is None for param in target.parameters())
    optimizer.step()
    assert all(param.isfinite().all() for param in online.parameters())

    # Critic ignores dead slots completely.
    changed = obs.clone()
    changed[~alive] = 1.0
    changed_actions = actions.clone()
    changed_actions[~alive] = (changed_actions[~alive] + 1) % bz.N_ACTIONS
    with torch.no_grad():
        torch.testing.assert_close(
            online.critic(obs.flatten(0, 1), actions, alive, state, context),
            online.critic(changed.flatten(0, 1), changed_actions, alive, state, context),
        )

    # Export TorchScript actor (local crop only, no mixer or critic weights).
    actor_path = out / f"{name}_actor.pt"
    ns["save_policy"](online, actor_path)
    actor = torch.jit.load(str(actor_path))
    exported_keys = tuple(actor.state_dict())
    assert exported_keys == tuple(ns["PolicyLogits"](online.agent).state_dict())
    assert not any("mixer" in key or "critic" in key for key in exported_keys)
    reference_actor = ns["PolicyLogits"](deepcopy(online.agent).cpu().eval()).eval()
    with torch.no_grad():
        for count in (1, 17, slots):
            crop = obs[0, :count]
            out_logits = actor(crop)
            assert out_logits.shape == (count, bz.N_ACTIONS)
            torch.testing.assert_close(out_logits, reference_actor(crop), atol=0, rtol=0)
    print(f"PASS: {name} 81-slot OW Double-Q update, terminal mask, branch gradients, and TorchScript actor")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        learners = check_bundles(out)
        check_ema(learners["OW-QMIX-H8-EMA"])
        check_dueling(learners[variants.CONTROL], learners["OW-QMIX-H8-DuelingQ"])
        check_context_mixer(learners[variants.CONTROL], learners["OW-QMIX-H8-ContextMixer"])
        for name, namespace in learners.items():
            check_ow_update_and_export(name, namespace, out)
