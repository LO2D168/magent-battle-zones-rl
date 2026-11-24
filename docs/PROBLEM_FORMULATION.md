# Battle-Zones problem formulation

## Intuition

Two teams play a partially observed grid game. Units resemble identical members of a team who can see a neighborhood and choose one move or attack per tick. Nearby teammates can make coordinated choices from the same policy weights. Three terrain types determine passive HP recovery, so decisions may depend on what is locally visible while changing aggregate survival.

| Object | Definition and example |
|---|---|
| State | `state()` is a 45 × 45 × 7 raster of obstacles, red presence/HP, blue presence/HP, red/green zones. A red unit with 6 HP appears with presence 1 and HP 0.6. The Markov state also includes per-agent identity, simulation internals and the elapsed step, so the raster is a centralized feature. |
| Observation | Each live agent receives 13 × 13 × 7 over a radius-6 disc. Channels give obstacles, own presence/HP, enemy presence/HP and both zone flags. A red object outside the disc cannot inform its action. The environment mirrors blue observations and blue actions internally. |
| Actions | Integers 0–12 map to 13 moves (6 stays), 13–20 map to eight adjacent attacks. The joint red action has up to 81 choices of indices, with 21 options per living agent. |
| Reward | Documented defaults per agent add −0.005 for a step, −0.1 per attack, +0.2 for a hit, +5 for an enemy kill, and −0.1 on death. A non-killing hit is nominally `−0.005−0.1+0.2=0.095`. The C++ death path assigns the death penalty to its reward accumulator, so use the emitted rewards and test exact combinations. |
| HP and zones | Units start at 10 HP; a hit removes 2. HP under 0 kills a unit. Surviving agents heal 0.1 HP on normal cells, 0 on red, 0.2 on green, capped at 10. A unit that starts a step at 7.0 HP and stays on green without damage reaches 7.2. Red takes precedence if overlapping green. |
| End and result | Elimination terminates the game. At 500 steps the time limit ends it. If red has 53 survivors and blue has 42, red wins and has 39 kills and 28 deaths. Equal survivors draw. |

## Markov game

Let $I_R,I_B$ be the initial agent slots, 81 each. At step $t$, $m^i_t\in\{0,1\}$ is the alive indicator and $\ell_t=\{i:m_t^i=1\}$ is the set of live slots. Let $s_t\in\mathcal S$ denote the Markov state and $o_t^i=O_i(s_t)\in[0,1]^{13\times13\times7}$ the local observation. A simultaneous action $a_t=(a_t^i)_{i\in\ell_t}$ advances the simulator via $s_{t+1}\sim P(\cdot\mid s_t,a_t)$. Each $a_t^i$ is an integer from 0 through 20. Easy fixes the zone component of the initial distribution $\rho_E$. Hard draws zones in $\rho_H$ at reset and mirrors them.

Let $h_t^i=(o_0^i,a_0^i,\ldots,o_t^i)$ be agent $i$'s available history. With shared parameters $\theta$, decentralized execution factors the action distribution as $\prod_{i\in I_R\cap\ell_t}\pi_\theta(a_t^i\mid h_t^i)$. The initial designs use $o_t^i$ only. An actor accepts batch size $N$ and returns $N\times21$ logits. The blue policy $\mu$ determines the opponent's action distribution. Fixing $\mu$ yields a cooperative partially observed training problem for red. Updating $\mu$ through self-play changes the effective transition distribution.

A learning objective is $J(\theta)=\mathbb E[\sum_{t=0}^{T-1}\gamma^t r^R_t]$. Here $T\le500$ is episode length, $0\le\gamma<1$ discounts delayed rewards, and $r^R_t$ is a declared aggregation of per-agent learning rewards for a team objective. With $\gamma=0.99$ and rewards 0.1 then 5, the two-step return is 5.05. For shaping $F=\gamma\Phi(o')-\Phi(o)$, potentials of 2 then 3 give 0.97 before weighting. Policy invariance requires assumptions about the Markov potential, objectives and terminal handling.

## Learning and evaluation

- **Partial observability** creates state aliasing. Two equal local views can hide different global enemy counts.
- **Coordination** means agents benefit from complementary decisions, for example when one unit's action changes another unit's immediate options.
- **Credit assignment** asks which local actions contributed to a delayed team result. A central mixer learns one team value from per-agent utilities, while a critic estimates baselines that reduce gradient variance.
- **Non-stationarity** arises if other policies learn concurrently. A frozen opponent snapshot holds its weights fixed for data collection and enables reproducible comparisons.
- **Parameter sharing** uses the same policy across all identical units. Up to 81 experience rows per team step increase throughput, and their dependence matters for statistics.
- **CTDE** permits the mixer or critic to see the full raster in training. The exported actor accepts only the local tensor.
- **Value-based learning** estimates action values such as (Q_i(o_i,a_i)) and selects through scored actions. **Policy-based learning** directly estimates (\pi_\theta(a_i\mid o_i)), using its scores as logits. The official evaluator samples categorically by default even when given value scores. Document Q-score scale, deterministic options and any mapping before freeze.
- **Generalization** tests unseen Hard maps. **Transfer** is the frozen Easy-trained policy evaluated on Hard without updates. **Self-play** uses team-produced snapshots during training. Keep held-out evaluation opponents separate from training.
- **Metrics** for $E$ episodes are wins, draws and losses divided by $E$. Kill and death percentages are totals divided by $81E$ multiplied by 100. K/D divides total kills by `max(1,total deaths)`. With 30 wins, 10 draws, 10 losses, 2,430 kills and 810 deaths in 50 episodes, the rates are 0.6/0.2/0.2, kill%=60, death%=20, K/D=3 and baseline score 0.70.

Sources: course PDF §§2–5; original notebook cells 4, 8, 10–13; ZIP files `battle_zones/env.py`, `zones.py`, `csrc/gridworld/GridWorld.cc`, `GridWorld.h` and `Map.cc`. See [algorithm selection](ALGORITHM_SELECTION.md) for papers and planned losses.
