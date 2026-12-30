# Project status: progress, open problems, future directions

Last updated: 2026-12-30.

**Abbreviations.**
- PPO: Proximal Policy Optimization.
- MPC: Model Predictive Control.
- CVaR: Conditional Value at Risk.
- W&B: Weights & Biases, the experiment logger.

**Symbols.** They follow `docs/train_distributed_ppo.md` (Section 10 there lists all of them).
- $g$: a grid cell. $|G| = 900$: the number of cells.
- $h_g \in [0, 1]$: heat (importance) of cell $g$. $c_g \in [0, 1]$: its coverage level.
- **Mean coverage:** $\frac{1}{|G|}\sum_g h_g c_g$. Higher is better.
- $\mathrm{CVaR}_{0.1}$: the mean of the largest 10% of the values $u_g = h_g (1 - c_g)$ over cells. It measures the worst-served cells. Lower is better.
- $r_c$: communication radius. Two agents closer than $r_c$ are *neighbours* and merge their local maps at every MPC step.
- **Mean degree:** average number of neighbours per agent (at most 3 with 4 agents).
- **Connected fraction:** fraction of MPC steps at which the communication graph is connected.
- **Waypoint sharing:** each agent also sends its current waypoint to its neighbours (option `--share-waypoints`).

---

## 1. Summary

- **Direction.** Since 2026-12-06 the work studies communication in the PPO pipeline: how $r_c$ and waypoint sharing change coverage. The differentiable-MPC plan (`docs/plan_diff_mpc.md`) is on hold after its Phase 0.
- **Main result so far.** With waypoint sharing on, going from no communication ($r_c = 0$) to $r_c = 5$ gives about 70% of the total gain in both metrics. Beyond $r_c \approx 10$ the changes are within the evaluation noise.
- **Main gap.** The same sweep *without* waypoint sharing has not been run. The effect of waypoint sharing is therefore still unknown.
- **Strength of evidence.** Low: one training seed per point, and a shorter training (18 epochs) than the baseline (40 epochs).

---

## 2. Progress

### 2.1 Tools (done)

| Item | Where | Note |
|---|---|---|
| Metrics: mean coverage and exact $\mathrm{CVaR}_\alpha$ | `GridWorld.mean_coverage`, `GridWorld.cvar_uncovered` in `src/env.py` | Logged in training and in `src/test_distributed.py` |
| Evaluation of a checkpoint | `src/eval_ppo.py` | Hard sensing indicator, several seeds, also reports mean degree and connected fraction |
| Command-line options of the training script | `src/train_distributed_ppo.py` | `--r-c`, `--share-waypoints`, `--seed`, `--epochs`, and others. The defaults reproduce the baseline |
| Waypoint sharing (opt-in) | `src/mpc_cbf/robot_unicycle_local_map.py` | Adds an 8th observation channel. `src/checks/check_waypoint_sharing.py` passes (re-run on 2026-12-30) |
| One policy evaluated at several $r_c$ | `src/sweep_rc.py` | Written, not run yet |
| One policy trained per $r_c$, with and without sharing | `src/sweep_rc_sharing.py` | Resumable. Only the sharing arm has been run |
| W&B key | training and test scripts | Removed from the source, read from `WANDB_API_KEY` |
| Description of the training run | `docs/train_distributed_ppo.md` | World, agents, communication, observation, network, objective, caveats |

### 2.2 Baseline (Phase 0 of the differentiable-MPC plan, 2026-11-03)

PPO, no waypoint sharing, $r_c = 50$ (complete graph), 40 epochs, last-epoch checkpoint. Evaluation: seeds 1–5, 3000 MPC steps per seed, sampled waypoints. Entries are the mean ± sample standard deviation over evaluation seeds.

| Metric | Whole rollout | Second half |
|---|---|---|
| Mean coverage | 0.4140 ± 0.0018 | 0.4308 ± 0.0022 |
| $\mathrm{CVaR}_{0.1}$ | 0.3591 ± 0.0141 | 0.2994 ± 0.0061 |

### 2.3 Sweep of $r_c$ with waypoint sharing (2026-12-06)

Settings:
- One policy trained per $r_c$, with waypoint sharing, and evaluated at the same $r_c$.
- Training: seed 42, **18 epochs** of 1024 decisions, last-epoch checkpoint.
- Evaluation: as for the baseline (seeds 1–5, 3000 MPC steps, sampled waypoints, hard sensing indicator).
- Entries: mean ± sample standard deviation over the 5 evaluation seeds. This spread does **not** include the variation between training runs.

| $r_c$ | Mean degree | Connected fraction | Mean coverage (whole) | $\mathrm{CVaR}_{0.1}$ (whole) | Mean coverage (second half) | $\mathrm{CVaR}_{0.1}$ (second half) |
|---|---|---|---|---|---|---|
| 0 | 0.00 | 0.00 | 0.3678 ± 0.0046 | 0.5286 ± 0.0347 | 0.3904 ± 0.0087 | 0.4373 ± 0.0193 |
| 5 | 0.37 | 0.01 | 0.3922 ± 0.0027 | 0.4389 ± 0.0112 | 0.4106 ± 0.0031 | 0.3744 ± 0.0165 |
| 10 | 0.84 | 0.12 | 0.3970 ± 0.0029 | 0.4205 ± 0.0133 | 0.4143 ± 0.0026 | 0.3573 ± 0.0171 |
| 20 | 2.28 | 0.91 | 0.3986 ± 0.0046 | 0.4067 ± 0.0125 | 0.4161 ± 0.0039 | 0.3467 ± 0.0186 |
| 30 | 2.99 | 1.00 | 0.4000 ± 0.0027 | 0.3970 ± 0.0143 | 0.4144 ± 0.0033 | 0.3412 ± 0.0108 |
| 50 | 3.00 | 1.00 | 0.4015 ± 0.0018 | 0.4077 ± 0.0140 | 0.4209 ± 0.0046 | 0.3333 ± 0.0213 |

![Mean coverage and CVaR against the communication radius, with waypoint sharing](figures/sweep_rc_wp.png)

The figure shows the whole-rollout columns. The raw files are in `results/eval/sweep_wp*.json`, which git ignores.

What the numbers support:
1. **Some communication matters, mostly for the tail.** From $r_c = 0$ to $r_c = 50$, mean coverage rises by 0.034 (9%) and $\mathrm{CVaR}_{0.1}$ falls by 0.121 (23%).
2. **A small radius gives most of it.** $r_c = 5$ already gives 72% of the coverage gain and 74% of the CVaR reduction, although the agents have 0.37 neighbours on average and the graph is connected 1% of the time.
3. **No measurable trend beyond $r_c \approx 10$.** From $r_c = 10$ to $50$, coverage changes by 0.0045 and CVaR by 0.013, both about one standard deviation over evaluation seeds. CVaR is not even monotone (0.397 at $r_c = 30$, 0.408 at $r_c = 50$).

What they do not support:
- **Any claim about waypoint sharing.** The sharing policy at $r_c = 50$ is worse than the baseline (coverage 0.4015 against 0.4140, CVaR 0.408 against 0.359). But the two differ in three ways at once: sharing, training length (18 against 40 epochs), and training seed.

Hypothesis for point 2 (not tested): maps are merged at every contact, heat is static, and a full cell needs 1000 steps to empty. Rare meetings may therefore be enough to keep the local maps nearly current.

---

## 3. Open problems

Ordered by importance.

1. **The effect of waypoint sharing is not measured.** The sweep without sharing is missing (Section 4, step 1).
2. **No variation between training runs.** Each point is one training seed. The differences beyond $r_c = 10$ are smaller than what a second seed could change.
3. **Training length.** The sweep used 18 epochs, the baseline 40. In all six runs the learning rate was never reduced, which suggests the training metric was still improving when training stopped. The sweep is therefore not comparable with the baseline numbers.
4. **The task may need little communication.** This is a hypothesis. The heat map is identical in every run, so the policy can learn it and does not need it from neighbours. The world is small (4 agents on $30 \times 30$ cells), and coverage decays slowly. If true, the flat curve beyond $r_c = 10$ is a property of this task, not of communication in general.
5. **Robustness to a different $r_c$ at test time is not measured.** `src/sweep_rc.py` exists for this but has not been run.
6. **Communication is idealized.** Whole maps are sent at every step, with no delay beyond one step per hop, no loss and no bandwidth limit.
7. **Code caveats that affect the study** (full list in `docs/train_distributed_ppo.md`, Section 11):
   - The merged local coverage underestimates the true coverage when several agents sense the same cell.
   - Evaluation samples waypoints from the policy; greedy selection has not been compared.
8. **Old W&B key in the git history.** The key was removed from the source, but earlier commits on the remote still contain it. It should be revoked in the W&B account settings.

---

## 4. Future directions

### 4.1 Finish the current comparison
1. **Run the arm without sharing** at the same settings as Section 2.3, then plot both arms together:
   ```
   python src/sweep_rc_sharing.py --settings nowp --r-c 0 5 10 20 30 50 --train-seeds 42 --epochs 18 --out results/eval/sweep_nowp.json
   python src/sweep_rc_sharing.py --plot-only results/eval/sweep_wp.json results/eval/sweep_nowp.json --out results/eval/sweep_both.json
   ```
   The six sharing runs took about 1.5 hours when run in parallel.
2. **Add training seeds** (`--train-seeds 1 2 3`), so the error band shows the variation between training runs.
3. **Decide the training length.** Either keep 18 epochs (reuses the existing six policies) or rerun both arms at 40 epochs (comparable with the baseline, 12 new runs per seed). The second is the more reliable choice if the compute is available.
4. **Run the robustness sweep:** `python src/sweep_rc.py --checkpoint results/saved_models/model_rcsweep_wp_rc50_s42_last.tar`.

### 4.2 Make communication matter
5. **Randomize the heat map per run** (opt-in), so that heat must be discovered and shared. Then repeat the sweep. Larger worlds and more agents test the same question.
6. **Limit communication:** delay, message loss, or a bandwidth limit (send part of the map instead of all of it).
7. **Share more intent:** the planned path instead of only the waypoint.

### 4.3 Differentiable MPC and the tail objective (on hold)
8. Phases 1–5 of `docs/plan_diff_mpc.md` are not started. Phase 5 already asks for experiments at small $r_c$ and with randomized heat maps, so steps 5 and 1–4 above feed into it directly.
