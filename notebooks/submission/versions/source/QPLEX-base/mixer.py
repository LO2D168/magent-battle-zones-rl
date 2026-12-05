class QPLEXMixer(nn.Module):
    """Action-independent team value plus positive weights on local advantages."""

    def __init__(self, n_agents=TEAM_SLOTS, state_dim=64, action_dim=32):
        super().__init__()
        self.n_agents = n_agents
        self.state_encoder = StateEncoder(state_dim)
        self.value_residual = nn.Sequential(nn.Linear(state_dim, 32), nn.ReLU(), nn.Linear(32, 1))
        self.action_embedding = nn.Sequential(
            nn.Linear(action_dim + bz.N_ACTIONS, action_dim), nn.ReLU(),
        )
        self.weight_head = nn.Sequential(
            nn.Linear(state_dim + 2 * action_dim, action_dim), nn.ReLU(), nn.Linear(action_dim, 1),
        )
        nn.init.zeros_(self.value_residual[-1].weight)
        nn.init.zeros_(self.value_residual[-1].bias)
        nn.init.zeros_(self.weight_head[-1].weight)
        nn.init.constant_(self.weight_head[-1].bias, math.log(math.expm1(1.0 - 1e-4)))

    def advantage_weights(self, action_features, actions, alive, state_features):
        action_ids = F.one_hot(actions, num_classes=bz.N_ACTIONS).to(action_features.dtype)
        embeddings = self.action_embedding(torch.cat((action_features, action_ids), dim=-1))
        embeddings = embeddings.masked_fill(~alive.unsqueeze(-1), 0.0)
        count = alive.sum(dim=1, keepdim=True).clamp_min(1)
        joint = embeddings.sum(dim=1) / count
        context = torch.cat((state_features, joint), dim=-1)
        combined = torch.cat((embeddings, context.unsqueeze(1).expand(-1, self.n_agents, -1)), dim=-1)
        return F.softplus(self.weight_head(combined).squeeze(-1)) + 1e-4

    def forward(self, q, embeddings, actions, alive, state, context):
        if q.shape[1] != self.n_agents:
            raise ValueError(f"Expected {self.n_agents} agent slots, got {q.shape[1]}.")
        action_index = actions.unsqueeze(-1)
        chosen = q.gather(-1, action_index).squeeze(-1)
        best = q.amax(dim=-1)
        advantage = (chosen - best).masked_fill(~alive, 0.0)
        chosen_features = embeddings.gather(
            dim=2, index=action_index.unsqueeze(-1).expand(-1, -1, 1, embeddings.shape[-1]),
        ).squeeze(2)

        state_features = self.state_encoder(state, context)
        weights = self.advantage_weights(chosen_features, actions, alive, state_features)
        team_value = best.masked_fill(~alive, 0.0).sum(dim=1) / self.n_agents
        team_value = team_value + self.value_residual(state_features).squeeze(-1)
        mixed = team_value + (weights * advantage).sum(dim=1) / self.n_agents
        return mixed.masked_fill(~alive.any(dim=1), 0.0)


class QPLEXNet(nn.Module):
    def __init__(self, n_agents=TEAM_SLOTS):
        super().__init__()
        self.agent = AgentQ()
        self.mixer = QPLEXMixer(n_agents=n_agents)

    def forward(self, obs):
        return self.agent(obs)

    def training_values(self, obs):
        return self.agent.training_values(obs)

    def training_values_with_embeddings(self, obs):
        return self.agent.training_values_with_embeddings(obs)

    def target_values(self, obs):
        q, embeddings, _ = self.agent._encode(obs)
        return q, embeddings

    def mix(self, q, embeddings, actions, alive, state, context):
        batch, slots = actions.shape
        return self.mixer(
            q.float().reshape(batch, slots, bz.N_ACTIONS),
            embeddings.float().reshape(batch, slots, bz.N_ACTIONS, -1),
            actions, alive, state, context,
        )


TeamLearner = QPLEXNet
