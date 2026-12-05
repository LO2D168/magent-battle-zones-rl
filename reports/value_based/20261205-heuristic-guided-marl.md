# Heuristic-guided multi-agent reinforcement learning

This report describes the project's three uses of H8 in the QTRAN-base design used for Kaggle v55 and v56. The same distinction between training inputs and local inference guides the Value track's later experiments.

## 1. Motivation

In large-scale multi-agent reinforcement learning (MARL), the joint action space grows exponentially. Each agent observes a local view, assigning credit is difficult, and random exploration can produce many low-quality experiences.

| Heuristic | Reinforcement learning |
| --- | --- |
| Starts with domain knowledge | Learns from interactions |
| Guides exploration | Optimizes long-term reward |
| Runs without training | Adapts to new situations |
| Follows hand-designed rules | Can discover behavior beyond those rules |

The method uses H8 as an initial source of tactical knowledge and lets environment rewards shape what the learner retains and extends.

## 2. Method overview

| H8 role | Mechanism | Expected effect |
| --- | --- | --- |
| Blue opponent | Opponent sampling | Produce structured interactions |
| Red action adviser | Guided exploration | Concentrate exploratory decisions on promising actions |
| Red training labels | Set-valued imitation | Transfer action preferences into AgentQ |

```mermaid
flowchart TD
    H[H8 heuristic] --> O[Opponent sampling]
    H --> E[Guided exploration]
    H --> I[Top-action labels]
    O --> D[Environment interaction]
    E --> D
    D --> B[Replay buffer]
    I --> B
    B --> L[RL, imitation, and risk learning]
    L --> A[AgentQ]
    A --> X[Decentralized execution]
```

During Kaggle evaluation, AgentQ receives a local observation crop and selects the greedy action from its learned Q-values.

## 3. Heuristic-based opponent sampling

Training samples one Blue opponent per episode using the configured mixture.

| Configuration | H8 | Live self-play | Random |
| --- | ---: | ---: | ---: |
| H100 | 100% | 0% | 0% |
| HT50Self | 50% | 30% | 20% |
| H50Self50 | 50% | 50% | 0% |

$$
p_{\mathrm{opp}}=\alpha p_{H8}+\beta p_{\mathrm{self}}+\gamma p_{\mathrm{random}},
\qquad
\alpha+\beta+\gamma=1.
$$

H8 produces structured interactions. Random increases behavioral diversity. Live self-play provides an opponent that changes as the learner updates. Mixing opponents may reduce overfitting to one policy. The probabilities above are fixed for each configuration.

The 50% H8 setting in HT50Self governs which opponent Blue plays in each episode. Red can receive H8 advice and labels in episodes against self-play or Random as well.

## 4. Heuristic-guided exploration

### Uniform exploration

Conventional epsilon-greedy exploration uses

$$
\pi(a\mid o)=(1-\epsilon)\pi_{\mathrm{greedy}}(a\mid o)+\epsilon U(a).
$$

With 21 actions, any specific action has probability $1/21\approx4.76\%$ conditional on a uniform exploratory draw. In a large joint action space, such draws can produce many uninformative interactions.

### H8 as an action prior

H8 scores all 21 actions from the local crop. Its top-scoring group defines a preferred action set.

$$
\mathbf h_i=[H_8(o_i,a_1),\ldots,H_8(o_i,a_{21})],
\qquad
\mathcal H_i(o_i)=\arg\max_a H_8(o_i,a).
$$

The H8 distribution allocates 75% of its probability mass to the preferred group and distributes the remainder by soft scores. Local risk, retreat candidates, and current Q-values adjust the guided distribution. When suitable advice is available, the exploration branch samples from

$$
p_{\mathrm{explore}}(a\mid o)=0.7p_{\mathrm{guided}}(a\mid o)+0.3U(a).
$$

The branch samples uniformly when suitable advice is unavailable.

| Component | Role |
| --- | --- |
| H8 score | Supplies domain knowledge and action preferences |
| Retreat guidance | Adjusts advice using local risk |
| Q-values | Reorder actions according to learned preferences |
| Uniform sampling | Preserves the chance of trying other actions |

For illustration, suppose the guided distribution assigns 40% to A and 30% to B. After mixing, their probabilities are $0.7\times0.4+0.3/21\approx29.43\%$ and $0.7\times0.3+0.3/21\approx22.43\%$. Each action retains a floor of $0.3/21\approx1.43\%$ within this exploration branch.

### Adaptive exploration

Base epsilon decays with a 1,000-step half-life toward a floor of 0.08.

$$
\epsilon_{\mathrm{base}}(t)=0.08+(\epsilon_0-0.08)2^{-t/1000}.
$$

| Step | Base epsilon for $\epsilon_0=1$ |
| ---: | ---: |
| 0 | 1.0000 |
| 1,000 | 0.5400 |
| 2,000 | 0.3100 |
| 3,000 | 0.1950 |
| 5,000 | 0.1088 |
| 10,000 | 0.0809 |

Exploration also increases when local risk is high or the gap between the two largest Q-values is small. The gap serves as a heuristic proxy for indecision. The resulting behavior policy is

$$
\pi_{\mathrm{behavior}}(a\mid o)=(1-\epsilon_i)\pi_{\mathrm{greedy}}(a\mid o)
+\epsilon_i p_{\mathrm{explore}}(a\mid o).
$$

The expected outcome is improved experience quality during the cold start while preserving room to explore beyond H8's preferences.

## 5. Set-valued heuristic imitation

Standard behavior cloning can use the loss $L_{\mathrm{BC}}=-\log\pi(a^H\mid o)$ for one expert action. A single target can constrain the learner too strongly when the teacher is imperfect or several actions work equally well. This method uses a preferred set.

$$
Q_i^+=\max_{a\in\mathcal H_i}Q_i(o_i,a),\qquad
Q_i^-=\max_{a\notin\mathcal H_i}Q_i(o_i,a).
$$

When both sides of the comparison contain an action, the imitation loss is

$$L_{\mathrm{imit},i}=w_i[m+Q_i^--Q_i^+]_+,$$

with margin $m=0.2$ and label confidence $w_i$. Zero loss requires one action in the preferred set to outrank every action outside it by the margin. Preferred actions can have different Q-values. This adapts the large-margin idea from DQfD to a set of labels. [Hester et al., Deep Q-learning from Demonstrations, AAAI 2018](https://arxiv.org/abs/1704.03732)

If H8 prefers A and B and C is the remaining action, the zero-loss condition is $\max(Q_A,Q_B)-Q_C\geq0.2$. Set $x=Q_A-Q_C$ and $y=Q_B-Q_C$. The zero-loss region is the union of $x\geq0.2$ and $y\geq0.2$. The penalty applies where both differences fall below the margin. The learner can leave that region when the other terms in its objective outweigh the penalty.

| $Q_A$ | $Q_B$ | $Q_C$ | Greedy action | Imitation loss at $w_i=1$ |
| ---: | ---: | ---: | --- | ---: |
| 0.8 | 0.5 | 0.6 | A | 0.0 |
| 0.5 | 0.9 | 0.6 | B | 0.0 |
| 0.7 | 0.5 | 0.6 | A | 0.1 |
| 0.5 | 0.4 | 0.9 | C | 0.6 |

The first two cases admit either H8-preferred action. The last case illustrates the cost of choosing outside the set.

## 6. Imitation confidence and the risk head

When the H8 preferred set conflicts with the retreat candidates, the method lowers label confidence stored in replay. It retains the confidence when the two sets agree.

$$L_{\mathrm{imit}}=\frac{1}{N}\sum_i w_i[m+Q_i^--Q_i^+]_+.$$

This weighting reduces the influence of labels that appear unsuitable in a local risk situation. The supplied description leaves the exact confidence weights unspecified.

The auxiliary risk head predicts the change in risk following the recorded action. It shares the action representation with AgentQ, while the rollout's retreat priorities come directly from crop features. The risk task may help the learner represent relevant features. Its effect on chosen actions requires an ablation.

## 7. AgentQ architecture

Each agent receives a $13\times13\times7$ local crop and produces 21 Q-values.

| Branch | Architecture | Information |
| --- | --- | --- |
| Spatial | Two convolutional layers, 128-dimensional vector, 21 Q outputs | Local layout, obstacles, entities, and recovery zones |
| Statistics | 10 features and a 10–16–21 MLP | Local state and relationships |
| Action | 32 context features, 23 features per action, and a 55–32–1 MLP | Action-specific features |

$$Q_i(o_i,a)=Q_{\mathrm{spatial}}(o_i,a)+Q_{\mathrm{stat}}(o_i,a)+Q_{\mathrm{action}}(o_i,a).$$

```mermaid
flowchart TD
    O[Local crop 13 x 13 x 7] --> S[Spatial branch]
    O --> T[Statistics branch]
    O --> A[Action branch]
    S --> Q[Sum of 21 Q-values]
    T --> Q
    A --> Q
    A --> R[Risk head]
    H[H8 labels] -. Imitation loss .-> Q
    Q --> G[Greedy action]
```

H8 influences data collection and the imitation loss. AgentQ's forward pass uses the learned functions of the crop.

## 8. Training and execution

Replay stores the executed action, environment reward, observations before and after the action, team state, and H8 labels. The QTRAN centralized critic embeds the global map and pools the observation–action representations of live agents. [Son et al., QTRAN, ICML 2019](https://proceedings.mlr.press/v97/son19a.html)

$$L=L_{\mathrm{TD}}+L_{\mathrm{opt}}+L_{\mathrm{nonopt}}+0.2L_{\mathrm{risk}}+0.5L_{\mathrm{imit}}.$$

- TD learns from team rewards and bootstrapped targets.
- The optimality and non-optimality terms align local utilities with the joint critic.
- The risk loss trains the prediction of risk changes.
- The imitation loss transfers H8's action preferences.

At evaluation, each agent chooses $a_i^*=\arg\max_a Q_\theta(o_i,a)$ from the local crop. The exported actor is sufficient for execution. H8, the joint critic, and the replay labels are training components.

## 9. Expected effects and ablations

| Challenge | Mechanism | Expected effect |
| --- | --- | --- |
| Cold start | H8 teacher | Learn basic behavior sooner |
| Inefficient exploration | Guided exploration | Collect more informative experience |
| Large action space | Action prior | Focus on promising actions |
| Imperfect teacher | Set-valued imitation | Give the learner more flexibility |
| Uneven teacher reliability | Confidence weighting | Reduce the influence of unsuitable labels |
| Overfitting to one opponent | Mixed opponents | Increase adaptability |
| Limited representation | Auxiliary risk objective | Learn useful features |
| Heuristic dependence | Local greedy inference | Run an independent actor |

Test these hypotheses by removing guidance, imitation, both together, confidence weighting, or the risk loss under matched budgets. Test the opponent mixtures separately. Compare win rate, reward, sample efficiency, and generalization across seeds.

## 10. Conclusion

Heuristic-guided value decomposition combines opponent sampling, guided exploration, and set-valued imitation. H8 supplies tactical preferences. Environment rewards supply the long-term objective. The learner stores what it learns in AgentQ and deploys independently, with room to discover coordination beyond H8.

The report describes the project setup supplied for v55 and v56. Source-code and Kaggle-result verification were outside the original review. The probability, loss, and epsilon examples illustrate the method. For the dated project decision and completed screens, see the [December 5 Value daily](../../notebooks/daily/2026-12-05-value.ipynb).
