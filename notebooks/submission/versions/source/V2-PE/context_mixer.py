class ContextWeightsMixer(nn.Module):
    def __init__(self, n_agents=TEAM_SLOTS, state_dim=64, mix_dim=32, hyper_hidden=64):
        super().__init__()
        self.n_agents, self.mix_dim = n_agents, mix_dim
        self.state_encoder = StateEncoder(state_dim)
        self.local_features = LocalFeatures()
        self.global_projection = nn.Linear(state_dim, hyper_hidden)
        self.local_projection = nn.Linear(11, hyper_hidden, bias=False)
        self.weight_projection = nn.Linear(hyper_hidden, mix_dim)
        self.hyper_b1 = nn.Linear(state_dim, mix_dim)
        self.hyper_w2 = nn.Sequential(nn.Linear(state_dim, hyper_hidden), nn.ReLU(),
                                      nn.Linear(hyper_hidden, mix_dim))
        self.hyper_v = nn.Sequential(nn.Linear(state_dim, mix_dim), nn.ReLU(), nn.Linear(mix_dim, 1))
        unit_softplus = math.log(math.e - 1.0)
        for layer in (self.weight_projection, self.hyper_w2[-1]):
            nn.init.normal_(layer.weight, mean=0.0, std=0.02)
            nn.init.constant_(layer.bias, unit_softplus)
        nn.init.zeros_(self.hyper_b1.weight)
        nn.init.zeros_(self.hyper_b1.bias)
        nn.init.zeros_(self.hyper_v[-1].weight)
        nn.init.zeros_(self.hyper_v[-1].bias)

    def context_weights(self, encoded_state, context, observations, alive):
        batch_size, slots = alive.shape
        local = self.local_features(observations.reshape(-1, 13, 13, 7).float())
        local = local.reshape(batch_size, slots, 10).masked_fill(~alive.unsqueeze(-1), 0.0)
        remaining = context[:, :1].float().unsqueeze(1).expand(-1, slots, -1)
        agent_input = torch.cat((local, remaining), dim=-1)
        hidden = self.global_projection(encoded_state).unsqueeze(1) + self.local_projection(agent_input)
        return F.softplus(self.weight_projection(F.relu(hidden)))

    def forward(self, chosen_q, alive, state, context, observations):
        slots = chosen_q.shape[-1]
        if slots != self.n_agents:
            raise ValueError(f"Expected {self.n_agents} agent slots, got {slots}.")
        encoded = self.state_encoder(state, context)
        w1 = self.context_weights(encoded, context, observations, alive)
        scaled_q = chosen_q.float().masked_fill(~alive, 0.0) / self.n_agents
        preactivation = torch.bmm(scaled_q.unsqueeze(1), w1) + self.hyper_b1(encoded).unsqueeze(1)
        w2 = F.softplus(self.hyper_w2(encoded)).unsqueeze(-1) / self.mix_dim
        value = torch.bmm(F.elu(preactivation), w2).reshape(-1)
        return value + self.hyper_v(encoded).squeeze(-1)
