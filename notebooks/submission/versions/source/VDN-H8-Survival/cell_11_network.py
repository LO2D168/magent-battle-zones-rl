from copy import deepcopy
from battle_zones.env import ATTACK_OFFSETS, MOVE_OFFSETS

ALG_NAME = "vdn_h8_survival"
ALG_FAMILY = "value-based"
Q_ARCHITECTURE = "local_risk_q_v2"
STAY_ACTION = MOVE_OFFSETS.index((0, 0))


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


class LocalActionFeatures(nn.Module):
    """One row of features per candidate action on an agent's local crop."""

    def __init__(self):
        super().__init__()
        moves = torch.tensor(MOVE_OFFSETS)
        attacks = torch.tensor(ATTACK_OFFSETS)
        offsets = torch.cat((moves, attacks))
        stay = MOVE_OFFSETS.index((0, 0))
        is_attack = torch.arange(len(offsets)) >= len(moves)
        self.register_buffer("geometry", torch.cat((offsets.float() / 2, is_attack[:, None].float()), dim=1))
        targets = offsets + 6
        self.register_buffer("target_index", targets[:, 1] * 13 + targets[:, 0])
        neighbors = targets[:, None, :] + attacks[None, :, :]
        self.register_buffer("neighbor_index", (neighbors[..., 1] * 13 + neighbors[..., 0]).flatten())
        self.register_buffer("other_ally", (neighbors != 6).any(dim=-1))

        flank = (offsets @ attacks.T >= 0) & is_attack[:, None]
        self.register_buffer("flank", flank)
        row, col = torch.meshgrid(torch.arange(13), torch.arange(13), indexing="ij")
        cells = torch.stack((col, row), -1).reshape(-1, 2) - 6
        self.register_buffer("visible", cells.square().sum(1) <= 36)
        distances = (moves[:, None, :] - cells[None, :, :]).abs().amax(dim=-1).float() / 8
        self.register_buffer("landing_distance", distances)

        kernel = (1 - 2 * distances).clamp_min(0) * self.visible
        self.register_buffer("power_kernel", kernel.T.contiguous())
        self.register_buffer("contact_kernel", ((distances <= 1/8) & self.visible).float().T.contiguous())
        self.register_buffer("nonself", (cells != 0).any(1))
        self.register_buffer("landing", torch.cat((torch.arange(len(moves)),
                                                   torch.full((len(attacks),), stay))))

    def forward(self, obs):
        grid = obs.flatten(1, 2)
        cells = grid.index_select(1, self.target_index)
        neighbors = grid.index_select(1, self.neighbor_index).reshape(-1, 21, 8, 7)
        allies = (neighbors[..., 1] > 0) & self.other_ally
        ally_count = allies.sum(2)
        ally_hp = (neighbors[..., 2] * allies).sum(2) / ally_count.clamp_min(1)
        enemies_near = (neighbors[..., 3] > 0).sum(2)
        flank_support = (allies & self.flank).sum(2)

        enemy = (grid[..., 3] > 0) & self.visible
        safe_green = (grid[..., 6] > 0) & (grid[..., 5] == 0) & (grid[..., 0] == 0) & self.visible
        enemy_dist = torch.where(enemy[:, None, :], self.landing_distance, 1.0).amin(2)
        green_dist = torch.where(safe_green[:, None, :], self.landing_distance, 1.0).amin(2)
        own_hp = obs[:, 6, 6, 2:3].expand(-1, 21)
        summary = torch.stack((ally_count / 8, ally_hp, enemies_near / 8, flank_support / 8,
                               enemy_dist.index_select(1, self.landing),
                               green_dist.index_select(1, self.landing), own_hp), dim=2)
        friend_hp = grid[..., 2].clamp(0, 1) * (grid[..., 1] > 0) * self.nonself
        enemy_hp = grid[..., 4].clamp(0, 1) * enemy
        friends = friend_hp @ self.power_kernel + own_hp[:, :1]
        foes = enemy_hp @ self.power_kernel
        weakness = (foes - friends).clamp_min(0) / (.1 + foes + friends)
        count = enemy.to(obs.dtype) @ self.contact_kernel
        exposure = count / (1 + count)
        baseline = slice(STAY_ACTION, STAY_ACTION + 1)
        tactical = torch.stack((weakness, weakness[:, baseline] - weakness,
                                exposure, exposure[:, baseline] - exposure,
                                enemy_dist - enemy_dist[:, baseline], friends / (1 + friends)), dim=2)
        return torch.cat((cells, summary, self.geometry.expand(obs.size(0), -1, -1),
                          tactical.index_select(1, self.landing)), dim=2)


def local_tactics(features):

    weakness = features[:, STAY_ACTION, 17]
    relief = .55 * features[..., 18] + .30 * features[..., 20] + .15 * features[..., 21]
    return weakness, relief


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
        self.action_features = LocalActionFeatures()
        self.action_context = nn.Sequential(nn.Linear(128, 32), nn.ReLU())
        self.action_encoder = nn.Sequential(nn.Linear(32 + 23, 32), nn.ReLU())
        self.action_head = nn.Linear(32, 1)
        self.risk_head = nn.Linear(32, 1)
        nn.init.zeros_(self.action_head.weight)
        nn.init.zeros_(self.action_head.bias)

    def _encode(self, obs):
        image = obs.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        spatial = self.encoder(image)
        q = self.head(spatial)
        if self.feature_head is not None:
            q = q + self.feature_head(obs)
        action = self.action_features(obs)
        context = self.action_context(spatial).unsqueeze(1).expand(-1, bz.N_ACTIONS, -1)
        hidden = self.action_encoder(torch.cat((context, action), dim=2))
        return q + self.action_head(hidden).squeeze(-1), hidden, action

    def forward(self, obs):
        return self._encode(obs)[0]

    def training_values(self, obs):
        q, hidden, features = self._encode(obs)
        weakness, relief = local_tactics(features)
        return q, self.risk_head(hidden).squeeze(-1), weakness, relief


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



MASKED_Q = -1.e4


class SurvivalAgentQ(AgentQ):
    def available_actions(self, obs):
        grid = obs.flatten(1, 2)

        weights = self.action_features.power_kernel[:, STAY_ACTION]
        foe = grid[..., 3] > 0
        friend = (grid[..., 1] > 0) & self.action_features.nonself
        enemies = (foe & (weights > 0)).sum(1)
        foe_hp = (grid[..., 4].clamp(0, 1) * foe * weights).sum(1)
        friend_hp = (grid[..., 2].clamp(0, 1) * friend * weights).sum(1) + obs[:, 6, 6, 2]
        live = (obs[:, 6, 6, 1] > 0) | (obs[:, 6, 6, 2] > 0)
        guarded = live & (enemies >= 2) & (foe_hp > friend_hp)

        destination = grid.index_select(1, self.action_features.target_index)
        stay = self.action_features.geometry[:, :2].abs().sum(1) == 0
        attack = self.action_features.geometry[:, 2] > 0
        open_cell = (destination[..., 0] == 0) & (destination[..., 1] == 0) & (destination[..., 3] == 0)
        avoids_red = (destination[..., 5] == 0) | (obs[:, 6, 6, 5:6] > 0)
        exits = ~attack & open_cell & avoids_red
        return ~guarded[:, None] | exits | stay

    def forward(self, obs):
        return super().forward(obs).masked_fill(~self.available_actions(obs), MASKED_Q)

    def training_values(self, obs):
        q, risk_prediction, weakness, relief = super().training_values(obs)
        return q.masked_fill(~self.available_actions(obs), MASKED_Q), risk_prediction, weakness, relief
