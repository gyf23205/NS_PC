# NS_PC: multi-agent persistent coverage

## What this is
Decentralized persistent coverage. Each agent picks its next waypoint with a neural policy, then tracks it with a CasADi/IPOPT MPC that uses CBFs for obstacle avoidance. Each agent keeps local heat and coverage maps and merges them with neighbors within the communication radius r_c.

## Key files
- `src/env.py`: `GridWorld`. True coverage dynamics (`step`), per-agent gains (`get_agent_gains`), metrics.
- `src/mpc_cbf/robot_unicycle_local_map.py`: the agent. Local maps, map sharing, the 7-channel observation (`build_observation`), the waypoint mask (`valid_waypoints`), and the CasADi MPC (`setup`, `solve`, `shift_timestep`).
- `src/networks/ACnet.py`: `FCNActorCritic`, the current policy. It is fully convolutional, not a GNN.
- `src/train_distributed_ppo.py`: current PPO training (asynchronous decisions, SMDP GAE). This is the baseline. Do not change its behavior.
- `src/test_distributed.py`: evaluation rollouts and logging.
- `src/train_distributed_diff_mpc.py`, `src/mpc_cbf/robot_unicycle_diff_mpc.py`: an earlier, unfinished PyPose attempt. Reference only.
- `src/archive/`: old experiments. Ignore.

## Current project
Since 2026-12-06: study how communication changes coverage in the PPO pipeline (communication radius r_c, waypoint sharing with `--share-waypoints`). Progress, open problems and next steps are in `docs/status.md`; keep it up to date. The tools are `src/eval_ppo.py`, `src/sweep_rc.py` and `src/sweep_rc_sharing.py`, and the training run is described in `docs/train_distributed_ppo.md`.

On hold: replace score-function gradients (PPO) with analytic gradients through the MPC and the coverage dynamics, then add a tail (CVaR) coverage objective. The plan and its status are in `docs/plan_diff_mpc.md` (Phase 0 done). When it resumes, work on one phase at a time, and update the Status section there when a phase is done.

## Conventions
- Platform: Windows. Python with numpy, torch, casadi, wandb.
- Put new methods in new files (e.g. `src/train_diff_mpc.py`, `src/diff/`). Keep the PPO pipeline runnable as a baseline. Changes to shared code (env, agent) must be opt-in through arguments whose defaults keep the current behavior.
- Every function gets a docstring. Inline comments explain why, not what.
- No secrets in code. Read `WANDB_API_KEY` from the environment.
- Every new gradient path gets a finite-difference check script under `src/checks/`.
- Do not launch long training runs. Write the script and a short smoke test (a few iterations), and leave full runs to me.
- Evaluation always uses the hard sensing indicator and reports both mean coverage `mean(h*c)` and `CVaR_0.1` of `h*(1-c)`.
