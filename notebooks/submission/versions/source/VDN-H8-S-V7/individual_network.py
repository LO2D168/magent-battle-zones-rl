class TwinHeadLearner(StateLearner):
    def __init__(self):
        super().__init__()
        self.individual_head = nn.Linear(self.local_q.head.in_features, bz.N_ACTIONS)

    def both_heads(self, obs):
        team, hidden, features, spatial = self.local_q._encode(obs)
        return team, self.individual_head(spatial), hidden, features
