"""Synthetic CPU parity and timing for two exact v31 network refactors."""

import argparse
import json
from pathlib import Path

import battle_zones as bz
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.benchmark import Timer


def change_once(source, old, new):
    assert source.count(old) == 1
    return source.replace(old, new, 1)


def build_variants(notebook, actor):
    source = "".join(json.loads(notebook.read_bytes())["cells"][11]["source"])
    gather = change_once(source,
        "        neighbors = grid.index_select(1, self.neighbor_index).reshape(-1, 21, 8, 7)\n"
        "        allies = (neighbors[..., 1] > 0) & self.other_ally\n"
        "        ally_count = allies.sum(2)\n"
        "        ally_hp = (neighbors[..., 2] * allies).sum(2) / ally_count.clamp_min(1)\n"
        "        enemies_near = (neighbors[..., 3] > 0).sum(2)",
        "        neighbors = grid[..., 1:4].index_select(1, self.neighbor_index).reshape(-1, 21, 8, 3)\n"
        "        allies = (neighbors[..., 0] > 0) & self.other_ally\n"
        "        ally_count = allies.sum(2)\n"
        "        ally_hp = (neighbors[..., 1] * allies).sum(2) / ally_count.clamp_min(1)\n"
        "        enemies_near = (neighbors[..., 2] > 0).sum(2)")
    split = change_once(source,
        "        context = self.action_context(spatial).unsqueeze(1).expand(-1, bz.N_ACTIONS, -1)\n"
        "        hidden = self.action_encoder(torch.cat((context, action), dim=2))",
        "        context = self.action_context(spatial)\n"
        "        weight, bias = self.action_encoder[0].weight, self.action_encoder[0].bias\n"
        "        shared = F.linear(context, weight[:, :32], bias).unsqueeze(1)\n"
        "        hidden = self.action_encoder[1](shared + F.linear(action, weight[:, 32:]))")
    weights = torch.jit.load(str(actor), map_location="cpu").network.state_dict()
    models = {}
    for name, code in (("v31", source), ("gather_3", gather), ("split_context", split)):
        ns = dict(torch=torch, nn=nn, F=F, bz=bz, np=np)
        exec(compile(code, str(notebook), "exec"), ns)
        model = ns["AgentQ"]().eval()
        model.load_state_dict(weights)
        models[name] = model
    return models


def fixture():
    env = bz.parallel_env("hard", max_cycles=500)
    try:
        crops = []
        for seed in (917630, 917631, 917632, 917633):
            obs, _ = env.reset(seed=seed)
            crops.extend(crop for tag, crop in obs.items() if tag.startswith("red_"))
    finally:
        env.close()
    x = torch.from_numpy(np.stack(crops))
    x[::4, 6, 6, 2] = 0.5
    x[::4, 5, 6, 3:5] = 1
    return x


def forward_backward(model, x):
    model.zero_grad(set_to_none=True)
    q, risk, _, _ = model.training_values(x)
    (q.square().mean() + risk.square().mean()).backward()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook', type=Path, required=True)
    parser.add_argument('--actor', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models = build_variants(args.notebook, args.actor)
    x = fixture()

    @torch.inference_mode()
    def inference(model):
        return model(x[:81])

    ref = inference(models["v31"])
    forward_backward(models["v31"], x)
    reference_grad = {name: p.grad.clone() for name, p in models["v31"].named_parameters() if p.grad is not None}
    results = {}
    for label, model in models.items():
        output = inference(model)
        torch.testing.assert_close(output, ref, rtol=1e-5, atol=1e-5)
        assert torch.equal(output.argmax(1), ref.argmax(1))
        forward_backward(model, x)
        for name, p in model.named_parameters():
            if name in reference_grad:
                torch.testing.assert_close(p.grad, reference_grad[name], rtol=2e-4, atol=1e-5)
        values = {"max_q_delta": (output - ref).abs().max().item()}
        for label_time, statement in (("inference_ms", "inference(model)"),
                                      ("forward_backward_ms", "forward_backward(model, x)")):
            bench = Timer(statement, globals={"inference": inference, "forward_backward": forward_backward,
                                             "model": model, "x": x}, num_threads=1)
            values[label_time] = 1000 * bench.blocked_autorange(min_run_time=0.7).median
        results[label] = values
    print(json.dumps(results, indent=2))
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
