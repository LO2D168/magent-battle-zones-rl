# Value algorithm versions · 1 December 2026

I developed the value branch around two questions. I wanted H8 to suggest tactics while the agent learns to choose for itself, and I wanted training to reward the team's result. I used Codex to turn those directions into notebook code and to help check the experiments. The version table and run manifests record which source was executed. [Evidence and comparisons](../results/20261201-value-versions.md) · [Code and run index](../../notebooks/submission/versions/README.md)

## Shared observations and networks

Every actor receives its own 13×13×7 crop and returns scores for 21 actions. Four channels indicate friend/enemy occupancy and HP. The remaining channels give obstacles and red/green zones. A shared actor can process a batch of local crops, with no aggregation between agent rows during inference.

| Network | Construction |
|---|---|
| IQL-0-F backbone | 3×3 convolution 7→16, then 3×3 stride-2 convolution 16→32 with ReLU. Flatten 32×5×5, project to 128 and map to 21 Q. A 10→16→21 branch adds local signals such as HP, ally/enemy counts and mean HP, balance, threats and recovery. |
| V1 team backbone | Two 3×3 convolutions 7→32→32 with ReLU, flatten 32×9×9, then 256 hidden units and a 21-value team-utility head. |
| Action-aware Q, 17 features | Extend IQL-0-F with a 32-value projection from the CNN. For each action, append 17 values describing the target cell, nearby support and flanking, observable enemy/green-zone distances, ego HP and action geometry. A 49→32→1 MLP adds an action-specific contribution. Its last layer starts at zero. |
| Action-aware Q, 23 features | Add remaining HP-weighted disadvantage at the destination, change in disadvantage, enemy contact and its change, enemy-distance change and normalized friendly support. Concatenate 32 CNN values with these 23 action features. A shared 55→32 layer feeds a scalar Q adjustment and an auxiliary risk prediction for each action. Export uses the learned Q branch. |

## Individual Double DQN to H8 guidance

| Version | Algorithm detail and network | Current problem and reason for next version |
|---|---|---|
| **IQL-0-F** | Agents share the IQL-0-F backbone. Each sample carries one agent's action, personal reward, next crop and individual terminal flag. The online network selects the next action and the target network evaluates it. Huber TD loss keeps the learning target tied to environment reward. | The actor wins against Random but takes heavy losses against Staff. I wanted tactical guidance during exploration. |
| **IQL-0-F-G** | Keep the network and individual DDQN. Score H8 on the current crop. On exploratory draws, blend uniform exploration and a soft H8 distribution. The greedy actor uses Q. | Guidance improves contact outcomes in some settings while survival remains poor. I wanted to test training encounters with H8 and adjust how strongly advice is sampled. |
| **IQL-0-F-GOR** | Keep the individual Q backbone and DDQN. Combine guidance with temperature 0.35 and fading exposure, a Random/H8 opponent curriculum, and an equal mix of individual and team survivor/outcome reward. Use device replay, AMP and fused Adam. | The combined change loses all Staff matches and damages Easy kill rate. For the next comparison I wanted a frozen opponent pool and a clearly separated teacher loss. |

## Guided IQL and its matched margin test

| Version | Algorithm detail and network | Current problem and reason for next version |
|---|---|---|
| **V4, Kaggle v8/v9** | IQL-0-F Q with advice during exploration, Random/H8/frozen opponents and zero teacher weight. Per-setting snapshots are captured at episode indices 1, 3 and 7. | The Hard actor often reaches the limit and results move with the training stop point. H8 gets limited exposure in actual selected actions. I wanted explicit priorities and aligned checkpoints. |
| **V4 / V5a, action-aware Q17** | Both use the 17-feature residual network. Exploration allocates 70% to advice, with 75% of the advice mass on H8's best supported scores and 25% on its full rank. V4 uses DDQN alone. V5a adds H8's margin at 0.5 and reuses V4's frozen pool. | The first action-specific network does not directly represent whether a proposed move improves an outnumbered unit's position. I wanted the agent to compare fighting, retreating and returning toward support. |
| **V4 / V5a, action-aware Q23** | Compute local disadvantage `r = max(0,E-F)/(0.1+E+F)` with distance-weighted HP. Feed 23 features into the Q network. For exploration, let epsilon decay with steps and increase with disadvantage and a small gap between the top two Q values. Mix H8 and viable retreat candidates, tilt the mixture by Q, then reserve 30% for uniform exploration. Both versions add a 0.2 Huber auxiliary on observed risk change. V5a adds the 0.5 H8 margin and reduces it when H8 and retreat conflict. V4 leaves that term at zero. | I expected resemblance to H8 in surrounding and attacking a shared target. The individual TD objective can miss the team value of covering or drawing attention. I wanted to keep the local actor while testing a reward for the whole team. |

V5a's margin is the positive part of `0.2 + max(Q outside H8 support) − max(Q inside H8 support)`. Equal best H8 scores are accepted as alternatives. Loss applies to live, informative labels. The teacher ranks exploratory choices and the actor uses local Q for exploitation.

## Controlled VDN research branch

| Version | Algorithm detail and network | Current problem and reason for next version |
|---|---|---|
| **V1** | Use the V1 backbone and aggregate selected live Q as a sum divided by 81. Apply Double DQN to the joint target, with the starter's approach shaping on team reward. A dead slot contributes zero future value. | A sum of local Q can fit contextual differences poorly. V1-S tests a training-state baseline. |
| **V1-S** | Add a training-only state baseline to joint Q. Two convolutions and pooling encode the 45×45×7 global state. An MLP combines it with remaining time and the survivor difference. The scalar term does not depend on action, so the local actor still ranks actions as in V1. | Team TD alone provides one target per team step. V7 tests extra learning from individual rewards. |
| **V7** | Add a second 21-value head to the shared V1-S encoder. The head learns individual TD with each agent's reward and death mask. Its weight is 0.5 and the actor uses the team head. | The two losses can push the shared encoder in different directions. V7-V4 tests a declining individual loss. |
| **V7-V4** | Use the V7 architecture and decay the auxiliary coefficient from 0.5 to 0.05. Log encoder gradient norms and cosine similarity. | The implementation has synthetic checks. Kaggle runs are needed to see whether reducing conflict improves results within the training time. |

## VDN-H8 and VDN-H8 Survival

| Version | Algorithm detail and network | Current problem and reason for next version |
|---|---|---|
| **VDN-H8** | I kept the V5a action-aware Q23 network, guidance and risk/margin losses. Replay stores whole team steps. Joint Q sums selected Q over live units and divides by 81. Joint reward sums actual personal rewards and uses the same divisor. Online selects each next action, target supplies its utility, and the joint Double DQN target masks dead units and complete episodes. The deployed actor chooses local Q. | V11 won all 120 Staff matches while losing 60–65% of units per setting. Train logs show few selected retreats among eligible cases. I made preserving units the next objective and wanted a direct matchup with H8. |
| **VDN-H8 Survival** | Warm-start separately from the v11 Easy and Hard states and reuse the v11 snapshots as training opponents. Keep the same network, and filter attacks when at least two enemies are within three Chebyshev cells and distance-weighted enemy HP exceeds friendly HP. Q ranks available moves. The filter also applies to exploration and DDQN targets. Penalize each actual Red death by an extra 0.25 in replay and decay H8 margin from 0.5 to 0.1 over 10,000 updates. | The filter may sacrifice a finishing attack or delay the team's advance. I set the comparison to v11, v11 with only the filter, and the fine-tuned model against the same H8 on the same seeds. This warm-start run is a research experiment. |

**Provenance and contributions.** The course supplied the environment, starting notebooks and evaluator. H8 is the team heuristic. I set the tactical goals, requested the comparisons and chose which work to pursue. Codex assisted with implementation, tests, retrieving runs and preparing the comparison. [Team H8 implementation](../../opponents/heuristic) · [Course notebook](https://www.kaggle.com/code/kimanh2002/value-based-baseline) · [VDN paper](https://arxiv.org/abs/1706.05296)
