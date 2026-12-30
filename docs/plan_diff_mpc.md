# Plan: analytic gradients through MPC + tail coverage objective

Goal: train the waypoint policy by differentiating a team coverage objective through the MPC and the coverage dynamics (SHAC-style short-horizon actor-critic), first on mean coverage and then on a tail (CVaR) objective. Compare against PPO (the current method), MAPPO with a team reward, and REINFORCE with a control variate (the iMTSP estimator).

> **On hold since 2026-12-06.** Phase 0 is done and Phases 1–5 are not started. The current work (communication radius and waypoint sharing in the PPO pipeline) is described in `docs/status.md`.

Work on one phase at a time. Each phase ends with its acceptance check passing and the Status section updated.

## Phase 0: Housekeeping and metrics
- Remove the hard-coded W&B key from `train_distributed_ppo.py` and read it from `WANDB_API_KEY`.
- Add metric functions to `env.py`: weighted mean coverage `mean(h*c)`, and exact `CVaR_alpha` of `u = h*(1-c)` (the mean of the worst `alpha*|G|` cells, with a fractional weight on the last cell when `alpha*|G|` is not an integer).
- Log both metrics in `train_distributed_ppo.py` and `test_distributed.py`.
- Acceptance: a script that evaluates the existing PPO checkpoint on both metrics. I run it and record the numbers below.

## Phase 1: Smooth sensing (opt-in)
- Add a `footprint` option to `GridWorld` and to the agent's local coverage update: `'hard'` (default, current behavior) or `'sigmoid'` with width `s`, where coverage weight = `sigmoid((r_s - d) / s)`.
- Implement the coverage step in torch in `src/diff/coverage.py` (differentiable with respect to agent positions).
- Acceptance: in `'hard'` mode, the torch and numpy steps match to 1e-6. A finite-difference check of d(coverage)/d(position) in `'sigmoid'` mode passes.

## Phase 2: Differentiable MPC layer
- New MPC formulation in `src/diff/mpc_layer.py`: the parameters are `p = [x0; goal]`, the cost is a terminal or straight-line cost toward the goal (no Dubins), and the CBF constraints stay.
- Wrap it in a `torch.autograd.Function`. The forward pass runs IPOPT (tighter tolerance than now). The backward pass uses CasADi parametric sensitivities of the first control (and the predicted states) with respect to `p`.
- If IPOPT does not converge, return a zero gradient and count the failure.
- Acceptance: `src/checks/check_mpc_grad.py` compares the analytic d x_{t+1}/d goal and d x_{t+1}/d x_t with finite differences at random states, including states with active control-limit or CBF constraints. Report the relative errors, the per-solve time, and the timing compared with the current `solve`.

## Phase 3: Differentiable rollout and policy (mean coverage)
- Waypoint = soft-argmax over the masked logits (temperature τ), plus reparameterized Gaussian noise for exploration.
- A torch version of `build_observation`, so the own-position channel is differentiable with respect to position. At first, local maps are detached; gradients flow through the world coverage map and the agent positions.
- Roll out all agents for H MPC steps (start with H = 20–30). Actor loss = −(Σ discounted team gain + γ^H V(s_H)). The critic is trained on TD(λ) targets from detached rollouts.
- Log gradient norm and minibatch gradient variance (as in iMTSP Fig. 3), and wall-clock time per update.
- Acceptance: the smoke test (a few iterations) runs with finite gradients. I run the full comparison against PPO.

## Phase 4: Tail objective
- Differentiable CVaR: the Rockafellar–Uryasev form with η set to the empirical (1−α) quantile (detached), or the top-k mean.
- Baselines: PPO with the per-agent reward (existing), MAPPO with a team CVaR reward, and REINFORCE with a control variate.
- Acceptance: all methods train with the same seeds and budget logging (environment steps and wall-clock time).

## Phase 5: Experiments
- Map sizes, team sizes, randomized heatmaps and obstacles, and a small r_c so that map sharing actually matters.
- Ablations: footprint width s, horizon H, critic on/off, gradient through local maps on/off.

## Open decisions
- Fixed H versus one decision per horizon.
- Whether gradients flow through the local (max-merged) maps or only through the world map.

## Status
- Phase 0: done (2026-11-03). Results below. Reproduce with `python src/eval_ppo.py --checkpoint results/saved_models/<model>.tar` in the `NS_PC` conda environment.
- Phases 1–5: not started (on hold, see the note at the top).

### Phase 0 results (PPO checkpoint)
Checkpoint: `model_agent4_epoch40_distributed_ppo_shuffled_clipped_2026-09-28_rw6_last.tar` (last epoch, not the best-reward checkpoint).
Seeds 1–5, 3000 MPC steps per seed, sampled (not greedy) waypoints, hard sensing indicator. Each entry is the time average per seed, then the mean ± sample standard deviation over seeds. Higher is better for mean coverage. Lower is better for CVaR.

| Metric | Whole rollout | Second half |
|---|---|---|
| Mean coverage `mean(h*c)` | 0.4140 ± 0.0018 | 0.4308 ± 0.0022 |
| `CVaR_0.1` of `h*(1-c)` | 0.3591 ± 0.0141 | 0.2994 ± 0.0061 |
