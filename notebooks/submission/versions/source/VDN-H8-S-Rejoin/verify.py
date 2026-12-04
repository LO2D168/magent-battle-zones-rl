import json
from pathlib import Path
from tempfile import TemporaryDirectory

import battle_zones as bz
from battle_zones.env import MIRROR_ACTION, MOVE_OFFSETS
import torch
from torch import nn
from torch.nn import functional as F

from build import OUTPUT, ROOT


ARCHIVE = ROOT / "local/versions/VDN-H8-S/kaggle-377393526/source/value-based-baseline-59ec68.ipynb"
STAY = MOVE_OFFSETS.index((0, 0))
EAST, WEST = MOVE_OFFSETS.index((1, 0)), MOVE_OFFSETS.index((-1, 0))
FEATURE_COUNT = 5


def fixtures():
    obs = torch.zeros(11, 13, 13, 7)
    obs[:, 6, 6, 1:3] = torch.tensor((1.0, 0.4))
    obs[:, 6, 7, 6] = 1
    obs[:, 6, 11, 1:3] = torch.tensor((1.0, 0.8))
    obs[1, 6, 7, 5] = 1
    obs[2, 6, 7, 1] = 1
    obs[3, 6, 7, 3] = 1
    obs[4, 6, 7, 0] = 1
    obs[5, 6, 6, 2] = 0.8
    obs[5, 6, 6, 6] = 1
    obs[6, 6, 11, 1:3] = 0
    obs[6, 11, 11, 1:3] = 1
    obs[7, 6, 11, 2] = 0.79
    obs[8, 6, 6, 1:3] = 0
    obs[9, 6, 8, 3] = 1
    obs[10, 6, 6, 6] = 1
    obs[10, 6, 11, 6] = 1
    return obs


def namespace(code):
    ns = dict(bz=bz, torch=torch, nn=nn, F=F)
    exec(compile(code, "network", "exec"), ns)
    return ns


def check_features(agent, obs):
    features = agent.action_features(obs)[..., -FEATURE_COUNT:]
    assert features.shape == (len(obs), 21, 5) and torch.isfinite(features).all()
    assert features[0, EAST, 0] > 0 and features[0, EAST, 1] > 0
    assert features[0, EAST, 2] == 1 and features[0, EAST, 3] > features[0, WEST, 3]
    assert features[0, EAST, 4] > 0 > features[0, WEST, 4]
    assert (features[1:5, EAST, :2] == 0).all()
    assert (features[5, :, :2] == 0).all() and features[5, EAST, 4] > 0
    assert not features[6:8, :, 2:].any()
    assert not features[8].any()
    assert 0 < features[9, EAST, 0] < features[0, EAST, 0]
    assert features[10, STAY, 0] > 0 and not features[10, :, 2:].any()
    torch.testing.assert_close(features[:, len(MOVE_OFFSETS):],
                               features[:, STAY:STAY + 1].expand(-1, 8, -1))
    mirror = agent.action_features(obs.flip(2))[..., -FEATURE_COUNT:]
    torch.testing.assert_close(mirror, features[:, MIRROR_ACTION])
    stored = agent.action_features(obs.half().float())[..., -FEATURE_COUNT:]
    assert stored[5, EAST, 2] == 1 and stored[5, EAST, 0] == 0


def check_learned_q(base, candidate, ns, obs):
    torch.testing.assert_close(candidate.training_values(obs), base.training_values(obs), rtol=0, atol=0)
    candidate(obs).sum().backward()
    gradient = candidate.rejoin_weights.grad
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0

    with torch.no_grad():
        candidate.rejoin_weights[0, 0] = 1.0
        before = base.training_values(obs)
        after = candidate.training_values(obs)
        assert after[0][0, EAST] > before[0][0, EAST]
        torch.testing.assert_close(after[1:], before[1:], rtol=0, atol=0)
        candidate.head.weight.zero_()
        candidate.head.bias.zero_()
        assert candidate(obs[:1]).argmax(-1).item() == EAST

    with TemporaryDirectory() as tmp, torch.no_grad():
        path = ns["save_policy"](candidate, Path(tmp) / "actor.pt")
        actor = torch.jit.load(str(path), map_location="cpu")
        for batch in (obs[:1], obs.repeat(8, 1, 1, 1)[:81]):
            logits = actor(batch)
            assert logits.shape == (len(batch), bz.N_ACTIONS) and torch.isfinite(logits).all()
            torch.testing.assert_close(logits.argmax(-1), candidate(batch).argmax(-1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    control_cell = json.loads(ARCHIVE.read_bytes())["cells"][11]["source"]
    base = namespace("".join(control_cell))
    candidate = namespace((OUTPUT / "cell_11_network.py").read_text(encoding="utf-8"))
    torch.manual_seed(456)
    old_model = base["AgentQ"]()
    torch.manual_seed(456)
    new_model = candidate["AgentQ"]()
    obs = fixtures()
    check_features(new_model, obs)
    print("PASS recovery features: blocked cells, exposure, return, mirror and FP16 replay")
    check_learned_q(old_model, new_model, candidate, obs)
    print("PASS v31 parity at initialization, learnable Q residual and TorchScript reload")
