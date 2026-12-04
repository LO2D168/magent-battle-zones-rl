class CentralQMixCritic(nn.Module):
    def __init__(self, n_agents):
        super().__init__()
        self.n_agents = n_agents
        self.agent = AgentQ()
        self.agent.risk_head = nn.Identity()
        self.state_encoder = StateEncoder(64)
        self.mixer = nn.Sequential(
            nn.Linear(n_agents + 64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    def forward(self, observations, actions, alive, state, context):
        batch, slots = actions.shape
        device_type = observations.device.type
        with torch.autocast(device_type, dtype=torch.float16, enabled=device_type == "cuda"):
            utilities = self.agent(observations).reshape(batch, slots, -1)
        chosen = utilities.gather(-1, actions.unsqueeze(-1)).squeeze(-1).float()
        chosen = chosen.masked_fill(~alive, 0.0) / self.n_agents
        state_features = self.state_encoder(state, context)
        return self.mixer(torch.cat((state_features, chosen), dim=1)).squeeze(-1)


class OWQMixNet(QMixNet):
    def __init__(self, n_agents=TEAM_SLOTS):
        super().__init__(n_agents)
        self.critic = CentralQMixCritic(n_agents)


TeamLearner = OWQMixNet
