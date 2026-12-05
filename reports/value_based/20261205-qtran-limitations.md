# QTRAN limitations in heuristic-guided MARL

This report records why the Value track moved its next experiments from QTRAN-base to QPLEX. Its scope is the QTRAN-base design used for Kaggle v55 and v56.

## 1. Factorization in QTRAN

QTRAN transforms a joint action-value function into an additive representation that preserves its optimal actions. The Individual-Global-Max (IGM) condition asks that the tuple of local greedy actions also maximize joint value. [Son et al., QTRAN, ICML 2019](https://proceedings.mlr.press/v97/son19a.html)

$$
\bar{\mathbf a}=\bigl(\arg\max_{a_i} Q_i(o_i,a_i)\bigr)_{i=1}^N
\in\arg\max_{\mathbf a}Q_{\mathrm{tot}}(s,\mathbf a).
$$

The transformed value is $Q'_{\mathrm{tot}}(\mathbf o,\mathbf a)=\sum_i Q_i(o_i,a_i)$. Define its residual against the joint critic by

$$D(s,\mathbf a)=\sum_i Q_i(o_i,a_i)-Q_{\mathrm{tot}}(s,\mathbf a)+V(s).$$

A sufficient condition is $D(s,\bar{\mathbf a})=0$ for the greedy tuple and $D(s,\mathbf a)\geq0$ for every other joint action. QTRAN-base encourages these conditions through an optimality loss and a non-optimality loss.

$$
L_{\mathrm{opt}}=D(s,\bar{\mathbf a})^2,\qquad
L_{\mathrm{nonopt}}=\min(0,D(s,\mathbf a))^2.
$$

The trial combined those terms with team TD, an auxiliary risk loss, and imitation.

$$L=L_{\mathrm{TD}}+L_{\mathrm{opt}}+L_{\mathrm{nonopt}}+0.2L_{\mathrm{risk}}+0.5L_{\mathrm{imit}}.$$

## 2. A local H8 preference can conflict with team value

The imitation loss pushes local Q-values toward H8's ordering. The QTRAN constraints also change those local values to align their greedy tuple with the joint critic. These signals can disagree when the team benefits from an action that H8 rates lower.

```mermaid
flowchart TD
    H[H8 local heuristic] --> I[Imitation loss]
    C[Team critic] --> T[Optimality and non-optimality losses]
    I --> A[AgentQ]
    T --> A
```

| Hypothetical comparison | A | B |
| --- | ---: | ---: |
| H8 score | 10 | 8 |
| Joint Q with teammates' actions held fixed | 5 | 15 |
| H8 preference | Yes | |
| Critic preference in this joint context | | Yes |

Imitation pushes $Q_i(A)-Q_i(B)\geq0.2$. If the unique team-optimal joint action uses B for this agent, reproducing it through independent greedy actions requires $Q_i(B)>Q_i(A)$. With $x=Q_i(A)-Q_i(B)$, the two requirements are $x\geq0.2$ and $x<0$. The training objective must trade off the two terms in this example.

The project reduces imitation confidence when H8's advice conflicts with a local retreat signal. That addresses a specific local disagreement. A conflict between the teacher and the team objective can also occur with QPLEX or another value factorization.

## 3. How the team objective reaches AgentQ

```mermaid
flowchart LR
    R[Team reward] -->|TD loss| C[Joint critic]
    C -->|IGM constraints| A[AgentQ]
    H[H8 local heuristic] -->|Imitation loss| A
```

The joint critic receives its training signal from team TD. QTRAN stops gradients through the joint critic value in the constraint losses. Shared representations may still receive team TD gradients, depending on the implementation. Several local utility assignments can preserve the same greedy action, so the constraints do not uniquely specify each agent's contribution to the reward. H8 supplies a direct ranking signal and could dominate the local decisions if the reinforcement signal is weak or inaccurate. [Son et al., §3.3](https://proceedings.mlr.press/v97/son19a/son19a.pdf#page=5)

## 4. What the non-optimality loss enforces

For $L_{\mathrm{nonopt}}=\min(0,D)^2$, the derivative is $2D$ when $D<0$ and zero when $D\geq0$.

| Residual $D$ | Loss | Derivative |
| ---: | ---: | ---: |
| -2 | 4 | -4 |
| -1 | 1 | -2 |
| 0 | 0 | 0 |
| 1 | 0 | 0 |
| 2 | 0 | 0 |

After the inequality is satisfied, this loss gives no additional ranking signal for that residual. The imitation margin may still change local Q-values. The QTRAN paper discusses the looseness of this condition and develops QTRAN-alt to address it. [Son et al., §3.3](https://proceedings.mlr.press/v97/son19a/son19a.pdf#page=5)

## 5. Joint-action coverage under guided exploration

With 21 actions per agent, $N$ agents have $21^N$ joint actions.

| Agents | Joint actions |
| ---: | ---: |
| 1 | 21 |
| 2 | 441 |
| 5 | 4,084,101 |
| 10 | $1.67\times10^{13}$ |
| 20 | $2.78\times10^{26}$ |
| 50 | $1.29\times10^{66}$ |

QTRAN-base trains the non-optimality loss on sampled joint actions. H8-guided exploration can concentrate replay on actions near the heuristic. That may limit how often the constraints are exercised elsewhere. The uniform 30% component of the guided exploratory draw retains a chance to try other actions. Its presence alone does not establish joint-action coverage.

## 6. Why the next experiments use QPLEX

In a simplified QPLEX formulation, the positive transformations can be absorbed into the mixing coefficients.

$$
Q_{\mathrm{tot}}(s,\mathbf o,\mathbf a)
=V_{\mathrm{tot}}(s,\mathbf o)+\sum_i\lambda_i(s,\mathbf o,\mathbf a)A_i(o_i,a_i),
\qquad
A_i(o_i,a_i)=Q_i(o_i,a_i)-\max_b Q_i(o_i,b).
$$

With an action-independent $V_{\mathrm{tot}}$ and strictly positive $\lambda_i$, all advantages are non-positive. The tuple of local greedy actions makes every advantage zero and therefore maximizes the joint value. This encodes IGM in the mixer. [Wang et al., QPLEX, ICLR 2021, §3.2](https://arxiv.org/pdf/2008.01062#page=5)

```mermaid
flowchart LR
    A[AgentQ] --> M[Advantage mixer]
    M --> J[Joint Q]
    J --> T[TD loss]
    T -. Gradient .-> A
    H[H8] --> I[Imitation loss]
    I -. Gradient .-> A
```

| Property | QTRAN-base | QPLEX |
| --- | --- | --- |
| IGM during training | Optimality and non-optimality penalties | Positive advantage decomposition |
| Reinforcement objective | TD plus the two constraints | TD through the mixer |
| Link from local to joint Q | Transformed utility and constraints | Differentiable joint mixer |
| Nonmonotonic interactions | Representable | Representable |
| H8 guidance and imitation | Compatible, with possible teacher conflict | Compatible, with possible teacher conflict |

The proposed objective is $L_{\mathrm{TD}}+0.2L_{\mathrm{risk}}+0.5L_{\mathrm{imit}}$. Holding AgentQ, opponent sampling, collection guidance, risk, and imitation fixed lets a controlled experiment isolate the decomposition. The mixer still needs to handle varying numbers of live agents with appropriate masking and aggregation.

## 7. Comparisons that could test the hypothesis

Match AgentQ, opponent distribution, and training budget. Start with the following ablations, and repeat promising comparisons across paired seeds.

| Trial | Decomposition | H8-guided exploration | H8 imitation |
| --- | --- | --- | --- |
| Base | QTRAN | On | On |
| A | QTRAN | Off | On |
| B | QTRAN | On | Off |
| C | QTRAN | Off | Off |
| D | QMIX | On | On |
| E | QPLEX | On | On |
| F | QPLEX | Off | Off |

In addition to win rate and reward, record the optimality residual, violation frequency, agreement with H8's action set, and gradient alignment on shared AgentQ parameters.

$$
\cos(g_{\mathrm{RL}},g_H)
=\frac{g_{\mathrm{RL}}^\top g_H}{\|g_{\mathrm{RL}}\|\|g_H\|}.
$$

A negative cosine identifies gradient disagreement at the measured update. A long-run performance effect requires the matched ablations.

## 8. Decision and limits

The Value track retired QTRAN-base because the project would have to balance the constraint losses against the H8 teacher, check the quality of constraint supervision under guided replay, and establish stable training within the available budget. QPLEX gives the team a simpler objective and an architectural IGM check. The exploration and teacher-alignment questions still need separate experiments. The retirement decision and completed screening runs are in the [December 5 Value daily](../../notebooks/daily/2026-12-05-value.ipynb).

This design analysis was based on the description supplied for v55 and v56. Its examples are mathematical illustrations. It does not measure source-level gradient flow, convergence, or a causal performance difference between QTRAN and QPLEX.
