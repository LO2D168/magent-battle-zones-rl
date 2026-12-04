class StateLearner(nn.Module):
    def __init__(self):
        super().__init__()
        self.local_q = AgentQ()
        self.state_baseline = StateBaseline()

    def forward(self, obs):
        return self.local_q(obs)

    def training_values(self, obs):
        return self.local_q.training_values(obs)
