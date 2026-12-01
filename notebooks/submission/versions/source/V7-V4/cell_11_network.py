ALG_NAME = "thvd_v7_v4"
USE_STATE_BIAS = True
USE_INDIVIDUAL = True
MU_START = 0.5
MU_END = 0.05

from copy import deepcopy

ALG_FAMILY = "value-based"
TEAM_SLOTS = 81


class AgentQ(nn.Module):
    def __init__(self, state_bias=USE_STATE_BIAS, individual=USE_INDIVIDUAL):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(7, 32, 3), nn.ReLU(),
            nn.Conv2d(32, 32, 3), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 9 * 9, 256), nn.ReLU(),
        )
        self.team_head = nn.Linear(256, 21)
        self.state_bias = StateBaseline() if state_bias else None
        self.individual_head = nn.Linear(256, 21) if individual else None

    def encode(self, obs):
        return self.encoder(obs.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last))

    def forward(self, obs):
        return self.team_head(self.encode(obs))

    def both_heads(self, obs):
        features = self.encode(obs)
        personal = self.individual_head(features) if self.individual_head is not None else None
        return self.team_head(features), personal

    def mix(self, chosen, alive, state, context):

        joint = chosen.float().masked_fill(~alive, 0).sum(-1) / TEAM_SLOTS
        if self.state_bias is not None:
            joint = joint + self.state_bias(state, context).squeeze(-1).float()
        return joint


class StateBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(7, 16, 5, stride=3), nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
        )
        self.value = nn.Sequential(nn.Linear(24 * 3 * 3 + 2, 64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)

    def forward(self, state, context):
        image = state.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        return self.value(torch.cat((self.encoder(image), context), dim=1))


class LocalTeamActor(nn.Module):
    def __init__(self, model):
        super().__init__()

        self.encoder = deepcopy(model.encoder).cpu().eval()
        self.team_head = deepcopy(model.team_head).cpu().eval()

    def forward(self, obs):
        image = obs.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        action = self.team_head(self.encoder(image)).argmax(-1)
        return F.one_hot(action, num_classes=21).float() * 25.0


def save_policy(model, path):
    actor = LocalTeamActor(model).eval()
    with torch.no_grad():
        actor = torch.jit.trace(actor, torch.zeros(2, 13, 13, 7, dtype=torch.float32))
    actor.save(str(path))
    return path
