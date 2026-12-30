# What `src/train_distributed_ppo.py` does

This document describes one run of

```
python src/train_distributed_ppo.py [options]
```

from the repository root. It covers the world, the agents, how information is shared, what the policy observes, the network, the objective, and the training loop. Every symbol is defined where it first appears. Section 10 collects the symbols, and Section 11 lists known caveats.

**Abbreviations.**
- PPO: Proximal Policy Optimization.
- MPC: Model Predictive Control.
- CBF: Control Barrier Function.
- IPOPT: Interior Point OPTimizer, the nonlinear program solver.
- RK4: fourth-order Runge–Kutta integration.
- GAE: Generalized Advantage Estimation.
- SMDP: Semi-Markov Decision Process, a decision process whose actions last a variable number of time steps.
- CVaR: Conditional Value at Risk.
- FCN: Fully Convolutional Network.
- W&B: Weights & Biases, the experiment logger.
- CLI: command-line interface.

---

## 1. Overview

Four agents (unicycle robots) move in a $30 \times 30$ grid world. Each cell has a fixed importance, called its *heat*, and a *coverage level* that rises while an agent senses the cell and decays otherwise. The goal is to keep high-heat cells covered over time. This task is called *persistent coverage*.

Each agent has two layers of control:

1. **Decision layer (learned).** When its current waypoint is finished, the agent picks a new waypoint: one grid cell within distance $r_w$ of itself. A neural policy chooses it from the agent's *local* information only. All agents share the same network weights, but each runs it on its own observation, so execution is decentralized.
2. **Control layer (fixed).** A Dubins path (the shortest path for a vehicle with a minimum turning radius) is planned to the waypoint. An MPC controller with CBF obstacle constraints tracks this path, solved with IPOPT through CasADi.

PPO trains the decision layer. Decisions start and end at different times for different agents, so the decision process is an SMDP and the advantage estimate accounts for each decision's duration (Section 7).

---

## 2. The world

### 2.1 Grid and heat
- World size $30 \times 30$ cells, cell side $\ell = 1$. Cell $g$ in row $r$, column $c$ has centre $x_g = \big((c + \tfrac12)\ell,\ (r + \tfrac12)\ell\big)$. The x coordinate runs along columns and y along rows.
- Heat $h_g \in [0, 1]$ is fixed and identical in every run: six vertical bands of width 5 with heat $0, 0.2, 0.4, 0.6, 0.8, 1.0$ from left to right. So $h_g = 0.2\,\lfloor c / 5 \rfloor$.

### 2.2 True coverage dynamics (`GridWorld.step`)
Let $c_g(t) \in [0, 1]$ be the coverage level of cell $g$ at MPC step $t$, starting from $c_g(0) = 0$. Let $p_i(t) \in \mathbb{R}^2$ be the position of agent $i$ and $r_s = 3$ the sensing radius. Sensing is a hard indicator: agent $i$ senses cell $g$ if $\lVert x_g - p_i(t) \rVert < r_s$. The number of agents sensing $g$ is

$$
n_g(t) = \sum_{i=1}^{n} \mathbb{1}\big[\lVert x_g - p_i(t+1) \rVert < r_s\big],
$$

where $n = 4$ is the number of agents and $p_i(t+1)$ is the position after the move of step $t$. The update is

$$
c_g(t+1) = \operatorname{clip}_{[0,1]}\big(c_g(t) + \beta\, n_g(t) - \delta\big), \qquad \beta = 0.05,\ \delta = 0.001 .
$$

A cell sensed continuously fills in $1/\beta = 20$ steps. Once unsensed, a full cell empties in $1/\delta = 1000$ steps.

Obstacles do **not** enter the world dynamics (`GridWorld(..., obstacles=None)`); they only affect motion (Section 3.3) and the waypoint mask (Section 5.2).

### 2.3 Performance measures (logged, not optimized directly)
- **Mean coverage** $\;\bar{C}(t) = \frac{1}{|G|} \sum_g h_g\, c_g(t)$, with $|G| = 900$. Higher is better. The logged `mean_reward` is this same quantity; the variable `thre` passed to `get_reward_mean` is unused.
- **CVaR of uncovered heat.** Let $u_g(t) = h_g\,(1 - c_g(t))$. $\mathrm{CVaR}_\alpha$ is the mean of the largest $\alpha |G|$ values of $u_g(t)$, with $\alpha = 0.1$ (90 cells). Lower is better. It measures the worst-served cells, which a mean can hide.

Both are averaged over the MPC steps of each rollout and logged to W&B as `mean_coverage` and `cvar_uncovered`.

---

## 3. The agent and its motion

### 3.1 State and dynamics
The state of agent $i$ is $s_i = (x_i, y_i, \theta_i)$, with position $p_i = (x_i, y_i)$ and heading $\theta_i$. The controls are the forward speed $v \in [0, 5]$ and the turn rate $\omega \in [-\pi/3, \pi/3]$. The unicycle model is

$$
\dot{x} = v\cos\theta, \qquad \dot{y} = v\sin\theta, \qquad \dot{\theta} = \omega .
$$

The control period is $\Delta t = 0.1$. The plant is advanced by forward Euler with the first MPC control: $s_i \leftarrow s_i + \Delta t\, f(s_i, u_0)$.

Initial positions are uniform on $[0, 30]^2$ and initial headings uniform on $[0, 1)$ rad. They are drawn with numpy, which the baseline does not seed (Section 11).

### 3.2 Reference path
When a decision starts with waypoint $w$, a Dubins path is planned from the current state to $w$:
- The final heading is the direction from $p_i$ to $w$.
- The turning radius is $\rho = 1$.
- Path points are spaced $v_{\max}\Delta t = 0.5$ apart.

The reference therefore advances at the maximum speed $v_{\max} = 5$. At decision step $k$, the MPC uses path points $k+1, \dots, k+N$, repeating the final point once the path ends.

### 3.3 MPC with CBF (`setup`, `solve`)
- **Horizon:** $N = 30$ steps (3 s).
- **Decision variables:** states $X = (s_0, \dots, s_N)$ and controls $U = (u_0, \dots, u_{N-1})$, where $u_k = (v_k, \omega_k)$.
- **Problem:**

$$
\min_{X, U} \sum_{k=0}^{N-1} (s_k - s^{\text{ref}}_{k+1})^\top Q\, (s_k - s^{\text{ref}}_{k+1}) + u_k^\top R\, u_k
$$

$$
Q = \operatorname{diag}(10, 10, 1), \qquad R = \operatorname{diag}(0.5, 0.01),
$$

subject to:
- $s_0 = s_i$ (the current state);
- RK4 dynamics $s_{k+1} = \Phi_{\text{RK4}}(s_k, u_k)$;
- the speed and turn-rate bounds of Section 3.1;
- the position bounds $0 \le x, y \le 29.9$;
- for each obstacle $o$ within sensing distance, the discrete-time CBF condition

$$
h_o(s_{k+1}) - h_o(s_k) + \alpha_{\text{cbf}}\, h_o(s_k) \ge 0, \qquad h_o(s) = \lVert p - p_o \rVert^2 - \big(\tfrac{r_d}{2} + \tfrac{d_o}{2}\big)^2 .
$$

Here $p_o$ is the obstacle centre, $d_o = 3$ its diameter, $r_d = 0.5$ the agent's collision diameter, and $\alpha_{\text{cbf}} = 0.005$. The safety radius is $r_d/2 + d_o/2 = 1.75$. The condition keeps $h_o \ge 0$, i.e. outside the safety disc, if it holds initially. An obstacle counts as sensed when the distance from $p_i$ to its edge is at most $r_s$. Constraints of unsensed obstacles are relaxed.

The obstacle list is $(14,4), (18,15), (6,19), (29,44), (38,15), (36,29), (25,26)$. Three of these lie outside the $30 \times 30$ world and never matter.

Warm start: the next solve starts from the previous solution shifted by one step.

### 3.4 When a decision ends (`decision_done`)
A decision of agent $i$ ends at the first step at which one of these holds:
- **reached:** $\lVert p_i - w \rVert < 1$;
- **blocked:** the waypoint now lies inside a newly sensed obstacle's safety disc;
- **timeout:** the decision has lasted $t_{\max} = 60$ steps (6 s).

Its duration is $\tau \in \{1, \dots, 60\}$ steps.

---

## 4. Local maps and information sharing

### 4.1 What each agent stores
Agent $i$ keeps two maps of the whole world:
- **Local heatmap $\hat{h}^i_g$.** It is initialized to 1, so unknown cells are assumed maximally important, which encourages exploration. Each step, cells inside the sensing disc are overwritten with the true heat $h_g$.
- **Local coverage $\hat{c}^i_g$.** It is initialized to 0. Each step, it is updated from the agent's **own** sensing with the same rule as the world:

  $$
  \hat{c}^i_g \leftarrow \operatorname{clip}_{[0,1]}\big(\hat{c}^i_g + \beta\, \mathbb{1}[\lVert x_g - p_i \rVert < r_s] - \delta\big).
  $$

  It does not see other agents' sensing directly; that information arrives only through communication.

### 4.2 Communication (`communicate`, once per MPC step)
The neighbour set of agent $i$ is

$$
N_i = \{\, j : \lVert p_i - p_j \rVert \le r_c \,\},
$$

where $r_c$ is the communication radius. $N_i$ includes $i$ itself. Positions are read from the true states (`GridWorld.agents_dist`); there is no communication noise or packet loss. Each step:
1. Every agent sends copies of $\hat{h}^j$ and $\hat{c}^j$ to every agent in $N_j$.
2. Every agent merges what it received, element by element:

$$
\hat{h}^i_g \leftarrow \min_{j \in N_i} \hat{h}^j_g, \qquad \hat{c}^i_g \leftarrow \max_{j \in N_i} \hat{c}^j_g .
$$

- **Why min for heat.** Heat is static and every observed value is the truth, which is at most the default 1. The minimum therefore returns the true heat if any agent in $N_i$ has observed the cell.
- **Why max for coverage.** Each local coverage map counts only part of the sensing that happened, so the largest value is the best available estimate. It is still an approximation: when $m$ agents sense a cell in the same step, the world adds $m\beta$, but each local map adds only $\beta$, so $\hat{c}^i$ can underestimate $c$.
- **Multi-hop spreading.** Merging happens every step, so information also crosses multi-hop paths, with a delay of one step per hop. What matters is the connectivity of the communication graph over time, not only direct links.
- **Default r_c.** The default $r_c = 50$ exceeds the world diagonal $30\sqrt{2} \approx 42.4$, so the graph is always complete and every agent knows the merged maps of all agents.

### 4.3 Waypoint sharing (option `--share-waypoints`, off by default)
When on, each agent also sends its current waypoint $w_j$ to its neighbours. Agent $i$ keeps the waypoints received in the last round from $j \in N_i \setminus \{i\}$, and drops those of agents that have left the range. A new waypoint reaches neighbours one step after it is set, the same delay as the maps. The received waypoints appear in observation channel 8 (Section 5.1).

### 4.4 Order of operations in one MPC step (`collect_trajectory`)
1. Communicate and merge maps, plus waypoints if enabled.
2. For each agent: if its decision is done, store it. If it has no decision, build the observation, sample a waypoint, and plan the Dubins path.
3. For each agent: solve the MPC, apply the first control, update the local coverage and local heatmap from its own sensing.
4. Update the true world coverage (Section 2.2), log the metrics, and add each agent's reward to its open decision (Section 6).

---

## 5. What the policy observes and chooses

### 5.1 Observation (`build_observation`)
The observation is a tensor of shape $(C, 30, 30)$: $C$ images over the grid. $C = 7$, or $C = 8$ with waypoint sharing.

| Channel | Value at cell $g$ | Source |
|---|---|---|
| 1 | $\hat{h}^i_g$ | local heatmap |
| 2 | $\hat{c}^i_g$ | local coverage |
| 3 | $\exp(-\lVert x_g - p_i \rVert^2 / r_s^2)$ | own position |
| 4 | $\cos\theta_i$ (same in every cell) | own heading |
| 5 | $\sin\theta_i$ (same in every cell) | own heading |
| 6 | 1 if $g$ is inside a sensed obstacle's safety disc, else 0 | own sensing |
| 7 | $\sum_{j \in N_i \setminus \{i\}} \exp(-\lVert x_g - p_j \rVert^2 / r_s^2)$ | neighbours' positions |
| 8 (optional) | $\sum_{j \in N_i \setminus \{i\}} \exp(-\lVert x_g - w_j \rVert^2 / r_s^2)$ | neighbours' waypoints |

The heading is given as $(\cos\theta, \sin\theta)$ rather than $\theta$, so that $\theta$ and $\theta + 2\pi$ give the same input.

### 5.2 Why positions are Gaussian bumps
Positions (channels 3, 7, 8) are encoded as $P(x_g) = \exp(-\lVert x_g - p \rVert^2 / r_s^2)$: value 1 at $p$, $e^{-1} \approx 0.37$ at distance $r_s$, about 0.02 at $2r_s$. Reasons:

1. **It fits a convolutional network.** A convolution applies the same weights everywhere, so it cannot see absolute coordinates. A bump is a local pattern that moves with the agent: moving the agent by $k$ cells moves the bump, and the output logits, by $k$ cells. Constant channels holding $(x_i, y_i)$ would give every cell the same value, and a cell could not compare it with its own location.
2. **It is bounded for any map size.** Values lie in $[0, 1]$. A distance map $\lVert x_g - p \rVert$ grows with the map (up to 42.4 here), which would change the input scale between maps of different size.
3. **It keeps sub-cell precision.** A one-hot cell indicator loses the position within a cell. The Gaussian does not: for horizontally adjacent cells (unit step $e_x$),

   $$
   \ln P(x_g + e_x) - \ln P(x_g) = \frac{2(p_x - x_{g,x}) - \ell}{r_s^2},
   $$

   which is linear in $p_x$, so the position can be recovered from the channel.
4. **It is smooth.** A small move $\delta p$ changes every cell value by $O(\lVert \delta p \rVert / r_s)$. A one-hot channel jumps at cell boundaries.
5. **The width $r_s$ has a meaning.** The bump is large over the sensing disc, i.e. roughly over the cells the agent covers now (channels 3, 7) or will cover on arrival (channel 8).
6. **Sums handle any number of neighbours.** Adding bumps gives a fixed-size channel that does not depend on the order or number of neighbours, so no graph network is needed.
7. **The critic uses channel 3 as pooling weights** (Section 5.3), which needs positive weights concentrated near the agent.

Costs: bumps closer than about $r_s$ merge, so the number and identity of agents in a cluster are lost, and the bump only approximates the hard sensing disc.

### 5.3 Action space and mask
The action is a cell index $a \in \{0, \dots, 899\}$. The waypoint is that cell's centre: row $\lfloor a/30 \rfloor$, column $a \bmod 30$. The valid set is

$$
\mathcal{M}_i = \{\, g : \lVert x_g - p_i \rVert < r_w \,\} \setminus \{\text{cells in sensed obstacle safety discs}\}, \qquad r_w = 6 .
$$

If $\mathcal{M}_i$ is empty, the obstacle exclusion is dropped. With network logits $z_a$ (Section 5.4), the policy is the masked softmax

$$
\pi_\theta(a \mid o) = \frac{\mathbb{1}[a \in \mathcal{M}_i]\, e^{z_a}}{\sum_{b \in \mathcal{M}_i} e^{z_b}},
$$

where $\theta$ are the network weights and $o$ the observation. Training samples from $\pi_\theta$; there is no greedy action selection.

### 5.4 Network: `FCNActorCritic` (44,354 parameters; 44,642 with 8 channels)
The input is $o \in \mathbb{R}^{C \times 30 \times 30}$. The hidden width is 32 channels and $\sigma$ is the leaky rectified linear unit (leaky ReLU).

| Layer | Operation | Output |
|---|---|---|
| Input convolution | $3\times3$ convolution $C \to 32$, then $\sigma$ | $F \in \mathbb{R}^{32\times30\times30}$ |
| 4 residual dilated blocks | $F \leftarrow F + \sigma(\text{conv}_{3\times3,\ \text{dilation } d}(F))$ for $d = 1, 2, 4, 8$ | same shape |
| Global context | $F \leftarrow F + W_c\, \operatorname{mean}_g F_g + b_c$, added to every cell | same shape |
| Actor head | $1\times1$ convolution $32 \to 1$, flattened | logits $z \in \mathbb{R}^{900}$ |
| Critic head | $\phi = [\operatorname{mean}_g F_g;\ \bar{F}^{\text{agent}}]$, then $64 \to 64 \to 1$ with $\sigma$ | value $V_\theta(o) \in \mathbb{R}$ |

$F_g \in \mathbb{R}^{32}$ is the feature vector at cell $g$, and $W_c, b_c$ are the weights and bias of the context layer. The agent-centred pooled feature is

$$
\bar{F}^{\text{agent}} = \frac{\sum_g P_i(x_g)\, F_g}{\sum_g P_i(x_g) + 10^{-6}},
$$

where $P_i$ is channel 3.

- **Receptive field.** $3 + 2(1 + 2 + 4 + 8) = 33$ cells, which covers the 30-cell map. The global-context term also gives every cell a summary of the whole map.
- **Independence from map size.** No layer depends on the map size, so the same weights run on any grid.
- **Shared weights.** One network serves all agents. The 7-channel and 8-channel versions differ only in the input convolution, so their checkpoints are not interchangeable.

---

## 6. Reward

### 6.1 Per-step reward of each agent (`GridWorld.get_agent_gains`)
The gain of cell $g$ over the counterfactual "no agent senses $g$" is

$$
\Delta_g(t) = c_g(t+1) - \operatorname{clip}_{[0,1]}\big(c_g(t) - \delta\big) \ \ge 0 .
$$

It is split equally among the $n_g(t)$ agents that sense the cell, weighted by heat, and normalized:

$$
r_i(t) = \frac{1}{\beta \pi r_s^2 / \ell^2} \sum_g h_g\, \mathbb{1}\big[\lVert x_g - p_i(t+1) \rVert < r_s\big]\, \frac{\Delta_g(t)}{n_g(t)} .
$$

The normalizer $\beta\pi r_s^2/\ell^2 \approx 1.41$ is the gain of a full sensing disc of uncovered heat-1 cells, so $r_i(t) \in [0, \approx 1]$.

Properties:
- $\sum_i r_i(t)$ is the total heat-weighted coverage gain of the team, so credit is split without double counting.
- Sensing an already full cell ($c_g = 1$) gives only the gain $\delta$ that prevents its decay.
- Sensing a zero-heat cell gives nothing.

### 6.2 Reward of one decision
Agent $i$'s $k$-th decision starts at step $t_k$ and lasts $\tau_k$ steps. With the per-step discount $\gamma_s = \gamma^{1/t_{\max}}$, where $\gamma = 0.9$ is the discount per 60 steps (so $\gamma_s \approx 0.99825$), its reward is

$$
R_k = \frac{1}{t_{\max}} \sum_{s=0}^{\tau_k - 1} \gamma_s^{\,s}\; r_i(t_k + s) .
$$

The factor $1/t_{\max}$ keeps $R_k \le \tau_k / t_{\max} \le 1$. The effective horizon is $1/(1 - \gamma_s) \approx 570$ steps, about 10 decision timeouts.

---

## 7. Objective and advantage estimation

### 7.1 Objective
The policy maximizes each agent's expected discounted sum of its own rewards,

$$
J(\theta) = \mathbb{E}_{\pi_\theta}\Big[\sum_{t \ge 0} \gamma_s^{\,t}\, r_i(t)\Big],
$$

which, up to the constant $1/t_{\max}$, equals the SMDP form $\mathbb{E}\big[\sum_k \gamma_s^{\,t_k}\, R_k\big]$. The task is continuing: the world is never reset during training (Section 8).

### 7.2 GAE over variable-duration decisions (`process_trajectory`)
For each agent, over its own sequence of finished decisions $k = 1, \dots, K$, let $V_k = V_\theta(o_k)$ be the critic's value of the observation at which decision $k$ started. The temporal-difference error and advantage are

$$
\delta_k = R_k + \gamma_s^{\,\tau_k} V_{k+1} - V_k, \qquad A_k = \delta_k + \gamma_s^{\,\tau_k} \lambda\, A_{k+1}, \qquad \lambda = 0.95 .
$$

The discount of a decision is $\gamma_s^{\tau_k}$: longer decisions are discounted more, as in an SMDP. $V_{K+1}$ is the value of the agent's still-open decision at the end of the rollout, which is dropped from the batch but used to bootstrap. The value target (return) is $G_k = A_k + V_k$.

### 7.3 PPO loss (`ppo_update`)
Advantages are normalized over the batch: $\hat{A}_k = (A_k - \operatorname{mean} A)/(\operatorname{std} A + 10^{-8})$. With the probability ratio $\rho_k = \pi_\theta(a_k \mid o_k) / \pi_{\theta_{\text{old}}}(a_k \mid o_k)$, using the same mask as at sampling time, the minimized loss on a minibatch $B$ is

$$
\mathcal{L}(\theta) = -\frac{1}{|B|}\sum_{k \in B}\Big[\min\big(\rho_k \hat{A}_k,\ \operatorname{clip}(\rho_k, 1-\epsilon, 1+\epsilon)\, \hat{A}_k\big) - c_1 \big(G_k - V_\theta(o_k)\big)^2 + c_2\, \mathcal{H}\big(\pi_\theta(\cdot \mid o_k)\big)\Big],
$$

where $\mathcal{H}$ is the entropy over the valid waypoints. Settings: $\epsilon = 0.2$, $c_1 = 0.6$, $c_2 = 0.01$.

The value loss is not clipped. Gradients are clipped to global norm 1. The optimizer is Adam with learning rate $10^{-3}$.

---

## 8. Training loop

For each of `epochs` = 40 epochs:
1. **Collect.** Run the world (Section 4.4) until 1024 decisions have finished over all agents, about 256 per agent. The world, the agents' states and their local maps carry over from the previous epoch: one long trajectory, never reset.
2. **Estimate.** Compute advantages and returns (Section 7.2).
3. **Update.** 20 PPO epochs over the 1024 samples, in shuffled minibatches of 256, so $20 \times 4 = 80$ gradient steps.
4. **Schedule.** `ReduceLROnPlateau` halves the learning rate when `mean_reward` (mean coverage, Section 2.3) has not set a new best for 3 epochs, with minimum $10^{-5}$.
5. **Save.** Write `results/saved_models/model_<name>_last.tar` every epoch, and `model_<name>.tar` when `mean_reward` sets a new best. Both contain the network, optimizer and scheduler states.
6. **Log** to W&B: `mean_reward`, `mean_agent_reward`, `mean_coverage`, `cvar_uncovered`, `return`, `reached_frac`, `blocked_frac`, `decision_steps`, `lr`, and per minibatch the losses, entropy and gradient norm.

`WANDB_API_KEY` must be set in the environment. Set `WANDB_MODE=disabled` to run without logging.

### 8.1 Command-line options
All are optional; the defaults reproduce the baseline run.

| Option | Default | Effect |
|---|---|---|
| `--r-c` | 50 | communication radius $r_c$; a non-default value adds `rc<value>` to the run name |
| `--share-waypoints` | off | waypoint sharing and the 8-channel observation; adds `wp` to the run name |
| `--run-tag` | `rw6` | suffix of the checkpoint and W&B run names |
| `--epochs` | 40 | training epochs |
| `--decisions-per-rollout` | 1024 | decisions per epoch |
| `--seed` | none | seeds both torch and numpy; without it, torch is seeded with 1 and numpy is unseeded |
| `--model-name` | generated | fixed checkpoint and TensorBoard name |
| `--no-save` | off | no checkpoints (smoke tests) |

---

## 9. Sweeping the communication radius

$r_c$ changes three things:
- which maps are merged (Section 4.2);
- channel 7, the visible neighbours;
- channel 8, the visible waypoints, when sharing is on.

It does not change the true coverage dynamics or the reward.

Two scripts measure its effect:
- `src/sweep_rc.py --checkpoint <file>` evaluates **one** trained policy at several $r_c$. This measures robustness of a policy trained at one radius.
- `src/sweep_rc_sharing.py` trains one policy **per** $r_c$, with and without waypoint sharing, and evaluates each at its own $r_c$. This measures how the achievable performance depends on $r_c$.
  - It plots mean coverage and $\mathrm{CVaR}_{0.1}$ against $r_c$, one line per sharing setting.
  - It is resumable: finished trainings and evaluations are reused.
  - With the defaults ($r_c \in \{0, 3, 6, 10, 20, 50\}$, one training seed) it trains 12 policies.
  - Use `--train-seeds 1 2 3` to measure the variation between training runs, which a single seed cannot show.

Evaluation (`src/eval_ppo.py`) uses the hard sensing indicator. It reports mean coverage and $\mathrm{CVaR}_{0.1}$, plus the communication graph's mean degree $\frac{1}{n}\sum_i |N_i \setminus \{i\}|$ and the fraction of steps at which it is connected.

---

## 10. Symbols

| Symbol | Meaning | Value |
|---|---|---|
| $n$ | number of agents | 4 |
| $g$, $x_g$, $\lvert G\rvert$ | cell, its centre, number of cells | $\lvert G\rvert = 900$ |
| $\ell$ | cell side length | 1 |
| $h_g$, $c_g$ | true heat, true coverage level | |
| $\hat{h}^i_g$, $\hat{c}^i_g$ | agent $i$'s local heatmap and coverage | |
| $\beta$, $\delta$ | coverage increase per sensing agent, decay per step | 0.05, 0.001 |
| $p_i$, $\theta_i$ | position and heading of agent $i$ | |
| $r_s$, $r_w$, $r_c$ | sensing, waypoint, communication radii | 3, 6, 50 |
| $N_i$ | neighbours of $i$ within $r_c$, including $i$ | |
| $w_j$ | current waypoint of agent $j$ | |
| $\Delta t$, $N$ | control period, MPC horizon | 0.1, 30 |
| $Q$, $R$ | MPC state and control weights | diag(10,10,1), diag(0.5,0.01) |
| $r_d$, $d_o$, $\alpha_{\text{cbf}}$ | agent collision diameter, obstacle diameter, CBF rate | 0.5, 3, 0.005 |
| $t_{\max}$ | decision timeout (steps) | 60 |
| $\tau_k$, $R_k$ | duration and reward of decision $k$ | |
| $r_i(t)$ | per-step reward of agent $i$ | |
| $\gamma$, $\gamma_s$ | discount per 60 steps, per step | 0.9, 0.99825 |
| $\lambda$ | GAE parameter | 0.95 |
| $\epsilon$, $c_1$, $c_2$ | PPO clip, value-loss weight, entropy weight | 0.2, 0.6, 0.01 |
| $\alpha$ | CVaR tail fraction | 0.1 |

---

## 11. Caveats in the current code

1. **Random initial states.** numpy is not seeded in the baseline, so starting positions differ between runs even with the same torch seed. Use `--seed` for reproducible runs.
2. **Model mismatch.** The MPC predicts with RK4 but the plant steps with forward Euler. With $\Delta t = 0.1$ and $v \le 5$ the difference is small, but the model is not exact.
3. **Heading not wrapped.** The heading is not wrapped to $(-\pi, \pi]$ in the MPC cost. If the state heading and the reference heading differ by a multiple of $2\pi$, the heading cost is large although the headings agree.
4. **Local coverage can be underestimated.** The max merge of Section 4.2 underestimates coverage when several agents sense a cell at once, even with a complete communication graph.
5. **Best checkpoint selected on noise.** `model_<name>.tar` is chosen by the highest training `mean_reward`. That value is a noisy, on-trajectory estimate, so `_last.tar` is the less biased checkpoint for comparisons; the Phase 0 evaluation used it.
6. **Obstacles do not block sensing.** The world ignores obstacles, so cells inside obstacles still have heat and can be covered by sensing from outside. Three listed obstacles lie outside the map.
7. **Unused settings.** `T`, the first `gamma = 0.2`, `thre`, `hypers.init(...)` and the TensorBoard `writer` have no effect on training.
