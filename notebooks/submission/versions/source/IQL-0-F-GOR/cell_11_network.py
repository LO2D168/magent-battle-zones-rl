from copy import deepcopy
from battle_zones.env import ATTACK_OFFSETS

ALG_NAME = "iql_0_f_gor"
ALG_FAMILY = "value-based"


class LocalFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        offsets = torch.arange(13) - 6

        distance = torch.maximum(offsets.abs().view(1, -1), offsets.abs().view(-1, 1))
        self.register_buffer("distance", distance.float() / 6)
        exclude_self = torch.ones(13, 13)
        exclude_self[6, 6] = 0
        self.register_buffer("exclude_self", exclude_self)
        self.register_buffer("threat_y", torch.tensor([6 + dy for dy, _ in ATTACK_OFFSETS]))
        self.register_buffer("threat_x", torch.tensor([6 + dx for _, dx in ATTACK_OFFSETS]))

    def forward(self, obs):
        ally = (obs[..., 1] > 0).to(obs.dtype) * self.exclude_self
        enemy = (obs[..., 3] > 0).to(obs.dtype)
        allies = ally.sum((1, 2))
        enemies = enemy.sum((1, 2))
        own_hp = obs[:, 6, 6, 2].clamp(0, 1)
        ally_hp = (obs[..., 2].clamp(0, 1) * ally).sum((1, 2)) / allies.clamp_min(1)
        enemy_hp = (obs[..., 4].clamp(0, 1) * enemy).sum((1, 2)) / enemies.clamp_min(1)
        balance = (allies + 1 - enemies) / (allies + 1 + enemies)
        red, green = obs[..., 5] > 0, obs[..., 6] > 0
        safe_green = green & ~red & (obs[..., 0] == 0)
        visible_green = safe_green.flatten(1).any(1).to(obs.dtype)
        green_distance = torch.where(safe_green, self.distance, 1.0).flatten(1).amin(1)
        recovery = 0.5 * (1.0 + green[:, 6, 6].to(obs.dtype)) * (~red[:, 6, 6])
        threats = enemy[:, self.threat_y, self.threat_x].mean(1)
        features = torch.stack((own_hp, allies / 81, enemies / 81, ally_hp, enemy_hp,
                                balance, recovery, visible_green, green_distance, threats), dim=1)
        return features * (obs[:, 6, 6, 1] > 0).to(obs.dtype).unsqueeze(1)


class AgentQ(nn.Module):
    def __init__(self, use_features=True):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(7, 16, 3), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 5 * 5, 128), nn.ReLU(),
        )
        self.head = nn.Linear(128, bz.N_ACTIONS)
        if use_features:
            contribution = nn.Linear(16, bz.N_ACTIONS, bias=False)
            nn.init.zeros_(contribution.weight)
            self.feature_head = nn.Sequential(LocalFeatures(), nn.Linear(10, 16), nn.ReLU(),
                                              contribution)
        else:
            self.feature_head = None

    def forward(self, obs):
        image = obs.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        spatial = self.encoder(image)
        q = self.head(spatial)
        if self.feature_head is not None:
            q = q + self.feature_head(obs)
        return q


class PolicyLogits(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, obs):
        greedy = self.network(obs).argmax(-1)
        return F.one_hot(greedy, num_classes=bz.N_ACTIONS).float() * 25.0


def save_policy(model, path):
    actor = PolicyLogits(deepcopy(model).cpu().eval()).eval()
    with torch.no_grad():
        example = torch.zeros((2, 13, 13, 7), dtype=torch.float32)
        torch.jit.trace(actor, example).save(str(path))
    return path
