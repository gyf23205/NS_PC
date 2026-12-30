import os
import argparse
from tqdm import tqdm
import casadi
import torch
import numpy as np
import hypers
from utils import action2waypoints
from env import GridWorld
from networks.ACnet import FCNActorCritic
import torch.nn.functional as F
from torch.distributions import Categorical
from mpc_cbf.robot_unicycle_local_map import MPC_CBF_Map_Unicycle
from mpc_cbf.plan_dubins import plan_dubins_path
from torch.utils.tensorboard import SummaryWriter
import wandb
from datetime import datetime

def get_theta_goals(xy_goal, pos):
    diff = xy_goal - pos.view(n_agents, 2)
    theta_goal = torch.atan2(diff[:, 1], diff[:, 0]).view(n_agents, 1)
    return theta_goal

def compute_gradient_norm(model, norm_type=2):
    with torch.no_grad():
        total_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                param_norm = param.grad.norm(norm_type)
                total_norm += param_norm.item() ** norm_type
        total_norm = total_norm ** (1.0 / norm_type)
    return total_norm

def start_decision(agent, agents):
    '''
    Sample a new waypoint for one agent and plan the Dubins reference path to it.
    The waypoint is restricted to grids inside the waypoint radius r_w and outside sensed obstacles.
    Returns the open decision, which accumulates reward until it ends (see decision_done).
    '''
    obs = agent.build_observation(agents)
    mask = torch.tensor(agent.valid_waypoints(), device=dev)
    with torch.no_grad():
        logits, value = agent.decisionNN(obs)
    dist = Categorical(logits=logits.squeeze(0).masked_fill(~mask, float('-inf')))
    action = dist.sample()
    xy_goal = action2waypoints(action, size_world, len_grid).cpu().numpy()
    agent.set_waypoint(xy_goal) # Sent to neighbors only if the agent was built with share_waypoints=True
    theta_goal = np.arctan2(xy_goal[1] - agent.states[1], xy_goal[0] - agent.states[0]) # plan_dubins_path expects radians
    # Dubins takes curvature (1/turning radius), and its step_size is scaled by curvature: v*dt/r gives v*dt meters between points
    path_x, path_y, path_yaw, _, _ = plan_dubins_path(agent.states[0], agent.states[1], agent.states[2],
                                                      xy_goal[0], xy_goal[1], theta_goal, 1 / r, step_size=v*dt / r)
    return {'obs': obs, 'mask': mask, 'action': action, 'log_prob': dist.log_prob(action), 'value': value.squeeze(0),
            'probs': dist.probs, 'goal': xy_goal, 'ref': np.array([path_x, path_y, path_yaw]).T,
            'reward': 0.0, 'steps': 0,
            # Only possible in the fallback of valid_waypoints (all grids in range are in obstacles). Such a waypoint is not dropped
            'blocked_at_start': agent.waypoint_blocked(xy_goal),
            # Initial guess for the first MPC solve toward the new waypoint; later solves are warm-started from the previous solution
            'X0': casadi.repmat(agent.states, 1, N + 1), 'u0': casadi.DM.zeros((agent.n_controls, N))}

def decision_done(agent, decision):
    '''
    A decision ends when the agent reaches its waypoint, when the waypoint turns out to be inside a newly sensed obstacle (dropped),
    or after t_max MPC steps.
    '''
    reached = np.linalg.norm(agent.states[0:2] - decision['goal']) < reach_tol
    blocked = not decision['blocked_at_start'] and agent.waypoint_blocked(decision['goal'])
    return reached, blocked, reached or blocked or decision['steps'] >= t_max

def communicate(world):
    agents = world.agents
    dists = world.agents_dist()
    # Update neighbors
    for i in range(n_agents):
        agents[i].update_neighbors(dists[i, :])
    # Comunicate local heatmap and cov_lvl with neighbors
    for i in range(n_agents):
        agents[i].share_local_maps(agents)
    # Update heatmap and cov_lvl with received messages from neighbors
    for i in range(n_agents):
        agents[i].update_heatmap_cov()

def collect_trajectory(world, n_decisions):
    '''
    Run the agents asynchronously: every MPC step, each agent whose decision is done closes it and samples a new waypoint.
    Collect until n_decisions decisions have been closed over all agents.
    Decisions still open at the end are dropped, and their values bootstrap the last closed decision of each agent.
    '''
    agents = world.agents
    ub = [size_world[1] * len_grid - 0.1, size_world[0] * len_grid - 0.1, casadi.inf]
    lb = [0, 0, -casadi.inf]

    decisions = [None] * n_agents # Open decision of each agent
    buffers = [[] for _ in range(n_agents)] # Closed decisions of each agent, in time order
    rewards_step, agent_rewards_step = [], []
    coverages_step, cvars_step = [], []
    n_closed, n_reached, n_blocked = 0, 0, 0
    pbar = tqdm(total=n_decisions, desc="Collecting decisions")
    while n_closed < n_decisions:
        communicate(world)

        # Close finished decisions and sample new waypoints
        for i in range(n_agents):
            if decisions[i] is not None:
                reached, blocked, done = decision_done(agents[i], decisions[i])
                if done:
                    buffers[i].append(decisions[i])
                    decisions[i] = None
                    n_closed += 1
                    n_reached += reached
                    n_blocked += blocked
                    pbar.update(1)
            if decisions[i] is None:
                decisions[i] = start_decision(agents[i], agents)

        # One MPC step for every agent
        for i in range(n_agents):
            d = decisions[i]
            u, X_pred = agents[i].solve(d['X0'], d['u0'], d['ref'], d['steps'], ub, lb)
            # Apply the first control to the current state (passing X_pred here would step every column and move the agent twice)
            _, X_next, d['u0'] = agents[i].shift_timestep(dt, 0, casadi.DM(agents[i].states), u)
            agents[i].states = X_next[:, 0]
            # Warm start: shift the predicted trajectory by one step. The first column must be the current state (solve reads x0 from it)
            d['X0'] = casadi.horzcat(casadi.DM(agents[i].states), X_pred[:, 2:], X_pred[:, -1])
            agents[i].update_local_cov()
            agents[i].update_local_heatmap(world.heatmap)
        cov_before = world.cov_lvl.copy()
        world.step()

        # Each open decision collects the discounted coverage gain produced by its own agent (per-agent reward)
        # The world reward is kept as the performance measure
        rewards_step.append(world.get_reward_mean(thre=thre))
        coverages_step.append(world.mean_coverage())
        cvars_step.append(world.cvar_uncovered(cvar_alpha))
        gains = world.get_agent_gains(cov_before)
        agent_rewards_step.append(np.mean(gains))
        for i, d in enumerate(decisions):
            d['reward'] += gamma_step ** d['steps'] * gains[i] / t_max
            d['steps'] += 1
    pbar.close()

    bootstrap_values = [d['value'] for d in decisions]
    stats = {'mean_reward': np.mean(rewards_step), 'mean_agent_reward': np.mean(agent_rewards_step), 'reached_frac': n_reached / n_closed, 'blocked_frac': n_blocked / n_closed,
             'decision_steps': np.mean([d['steps'] for b in buffers for d in b]),
             'mean_coverage': np.mean(coverages_step), 'cvar_uncovered': np.mean(cvars_step)}
    return buffers, bootstrap_values, stats

def process_trajectory(buffers, bootstrap_values):
    '''
    GAE over each agent's own sequence of decisions. A decision lasting tau steps is discounted by gamma_step**tau.
    '''
    decisions, advantages = [], []
    for i in range(n_agents):
        gae = 0
        next_value = bootstrap_values[i]
        advantages_i = []
        for d in reversed(buffers[i]):
            discount = gamma_step ** d['steps']
            delta = d['reward'] + discount * next_value - d['value']
            gae = delta + discount * lam * gae
            next_value = d['value']
            advantages_i.insert(0, gae)
        decisions += buffers[i]
        advantages += advantages_i

    obs = torch.cat([d['obs'] for d in decisions], dim=0) # (n_decisions, channels, height, width)
    masks = torch.stack([d['mask'] for d in decisions]) # (n_decisions, height * width)
    actions = torch.stack([d['action'] for d in decisions])
    old_log_probs = torch.stack([d['log_prob'] for d in decisions])
    values = torch.stack([d['value'] for d in decisions])
    advantages = torch.stack([torch.as_tensor(a, dtype=torch.float32, device=dev) for a in advantages])
    returns = advantages + values
    return obs, masks, actions, old_log_probs, advantages, returns

def ppo_update(optimizer, obs, masks, actions, old_log_probs, advantages, returns):
    print("Updating PPO...")
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    for _ in range(ppo_epochs):
        # Shuffle the order of minibatch
        idx = torch.randperm(len(actions))
        shuffled_obs = obs[idx]
        shuffled_masks = masks[idx]
        shuffled_actions = actions[idx]
        shuffled_old_log_probs = old_log_probs[idx]
        shuffled_advantages = advantages[idx]
        shuffled_returns = returns[idx]

        for i in range(0, len(actions), mini_batch_size):
            end = i + mini_batch_size
            batch = slice(i, end)

            # Each sample is one decision of one agent. All agents share the same decision network
            logits, values = decisionNN(shuffled_obs[batch])
            # Same mask as when sampling, so the ratio and entropy are over the same valid waypoints
            dist = Categorical(logits=logits.masked_fill(~shuffled_masks[batch], float('-inf')))
            entropy = dist.entropy().mean()
            new_log_probs = dist.log_prob(shuffled_actions[batch])
            ratio = torch.exp(new_log_probs - shuffled_old_log_probs[batch])
            surr1 = ratio * shuffled_advantages[batch] # Both (batch,). Do not add a dim, or it broadcasts to (batch, batch)
            surr2 = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * shuffled_advantages[batch]

            policy_loss = torch.min(surr1, surr2).mean()
            
            value_loss = (shuffled_returns[batch] - values).pow(2).mean()

            loss = - (policy_loss - c1 * value_loss + c2 * entropy) # Gradient ascent

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decisionNN.parameters(), max_norm=1.0)
            optimizer.step()

            wandb.log({
            "loss": loss.item(),
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "gradient_norm": compute_gradient_norm(decisionNN)
            })


if __name__=='__main__':
    # Opt-in command line overrides. The defaults reproduce the baseline run
    parser = argparse.ArgumentParser()
    parser.add_argument('--r-c', type=float, default=50, help='Communication radius. 50 exceeds the world diagonal 42.4, so the default graph is complete')
    parser.add_argument('--run-tag', default='rw6', help="Suffix of the model file and W&B run names ('' for none)")
    parser.add_argument('--share-waypoints', action='store_true', help='Agents send their current waypoints to neighbors (8-channel observation)')
    parser.add_argument('--epochs', type=int, default=40, help='Epochs to train in this run')
    parser.add_argument('--decisions-per-rollout', type=int, default=1024, help='Decisions over all agents per rollout')
    parser.add_argument('--no-save', action='store_true', help='Do not write checkpoints (for smoke tests)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Seed of torch and numpy. Default: torch seed 1 and numpy unseeded (random initial states), as in the baseline')
    parser.add_argument('--model-name', default=None, help='Replaces the generated name of the checkpoint files and the TensorBoard folder')
    cli = parser.parse_args()

    # Set training to be deterministic
    seed = 1 if cli.seed is None else cli.seed
    if cli.seed is not None:
        np.random.seed(cli.seed) # The initial agent states are drawn with numpy
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

    # Exvironment settings
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    n_agents = 4
    epochs = cli.epochs # Epochs to train in this run
    # Suffix of the model file and W&B run names, to tell runs of the same date apart ('' for none). A non-default r_c is added to it
    run_tag = '_'.join(t for t in (cli.run_tag, f'rc{cli.r_c:g}' if cli.r_c != 50 else '', 'wp' if cli.share_waypoints else '') if t)
    # Resume a previous run: loads the checkpoint and continues its W&B run. Set resume_path = None to start a new run
    resume_path = None # e.g. 'results/saved_models/model_<affix>_last.tar'
    resume_run_id = None # W&B run to continue, e.g. '1dljai4m'
    start_epoch = 20 # Epochs already trained
    resume_best_reward = 0.3808 # Best mean_reward so far. Only used if the checkpoint does not store it (checkpoints before 2026-09-28)
    if resume_path is None:
        start_epoch = 0
    t_max = 60 # Timeout of one decision, in MPC steps
    reach_tol = 1.0 # A waypoint is reached within this distance
    T = 10
    gamma = 0.2
    hypers.init([5, 5, 0.1])
    size_world = (30, 30)
    len_grid = 1
    # heatmap = np.random.uniform(0.1, 0.5, size_world)
    heatmap = np.ones(size_world)
    for i in range(6):
        heatmap[:, int(i*5):int((i+1)*5)] = 0.2 * i # * np.random.uniform(0, 1, (20, 20))

    date = datetime.now().strftime("%Y-%m-%d")
    world = GridWorld(size_world, len_grid, heatmap, obstacles=None)
    affix = f'agent{n_agents}_epoch{start_epoch + epochs}_distributed_ppo_shuffled_clipped' + f'_{date}' + (f'_{run_tag}' if run_tag else '')
    if cli.model_name:
        affix = cli.model_name
    writer = SummaryWriter(log_dir='runs/overfitting/' + affix)

    # Training settings
    thre = np.mean(heatmap * 0.3)
    gamma = 0.9 # Discount per t_max MPC steps
    gamma_step = gamma ** (1 / t_max) # Discount per MPC step. A decision lasting tau steps is discounted by gamma_step**tau
    lam = 0.95
    clip_epsilon = 0.2
    lr = 1e-3
    ppo_epochs = 20
    mini_batch_size = 256 # One sample is one decision of one agent. 1024 / 256 x ppo_epochs = 80 updates per epoch, as before the asynchronous change
    decisions_per_rollout = cli.decisions_per_rollout # Decisions over all agents per rollout (was 256 synchronous steps x 4 agents)
    c1 = 0.6 # 0.5
    c2 = 0.01
    cvar_alpha = 0.1 # Tail fraction of the logged CVaR metric. Logging only, the reward does not use it

    # MPC settings
    Q_x = 10
    Q_y = 10
    Q_theta = 1
    R_v = 0.5
    R_omega = 0.01
    r_s = 3 # Sensing radius
    r_w = 6 # Waypoint radius: the next waypoint is chosen within this distance
    r_c = cli.r_c # Communication radius
    dt = 0.1
    N = 30
    r = 1 # Dubins turning radius
    v = 5

    v_lim = [0, v]
    omega_lim = [-casadi.pi/3, casadi.pi/3]
    Q = [Q_x, Q_y, Q_theta]
    R = [R_v, R_omega]
    obstacles = [(14,4,0), (18,15,0), (6,19,0), (29, 44,0), (38,15,0), (36,29,0), (25, 26,0)]

    save = not cli.no_save

    # Initialize wandb
    wandb.login(key=os.environ.get('WANDB_API_KEY')) # None: wandb uses the key saved by `wandb login` (_netrc)
    config = {
        "n_agents": n_agents,
        "net": "FCNActorCritic",
        "reward_type": "per-agent coverage gain",
        "r": r,
        "r_w": r_w,
        "r_c": r_c,
        "share_waypoints": cli.share_waypoints,
        "epochs": epochs,
        "t_max": t_max,
        "reach_tol": reach_tol,
        "T": T,
        "gamma": gamma,
        "lr": lr,
        "ppo_epochs": ppo_epochs,
        "mini_batch_size": mini_batch_size,
        "decisions_per_rollout": decisions_per_rollout,
        "c1": c1,
        "c2": c2,
        "cvar_alpha": cvar_alpha
    }
    if resume_run_id is None:
        wandb.init(project="NSPC", name="distributed-ppo" + date + (f"-{run_tag}" if run_tag else ""), config=config)
    else:
        # Continue the same W&B run, so the logged curves continue
        wandb.init(project="NSPC", id=resume_run_id, resume="must")
        wandb.config.update({"epochs": start_epoch + epochs}, allow_val_change=True)

    # TODO Move the definition of obstacles to env, not in agents. Agents must be able to detect obstacles on the run.
    x_init = np.random.uniform(0., size_world[0], (n_agents, 1))
    y_init = np.random.uniform(0., size_world[1], (n_agents, 1))
    # xy_init[0, :] = np.array([25, 25])
    theta_init= np.random.rand(n_agents, 1)
    state_init = np.concat((x_init, y_init, theta_init), axis=-1)
    # state_init = np.array([[15, 15, 3*np.pi/4],[15, 15, -np.pi/4],[15, 15, np.pi/4]])
    # t0_list = [0 for i in range(n_agents)]
    agents = [MPC_CBF_Map_Unicycle(i, dt, N, v_lim, omega_lim, Q, R, init_state=state_init[i, :], world_size=size_world, obstacles=obstacles, flag_cbf=True, r_s=r_s, r_w=r_w, r_c=r_c,
                                   share_waypoints=cli.share_waypoints) for i in range(n_agents)]
    # decisionNN = GraphConvNet(hypers.n_embed_channel, size_kernal=3, dim_observe=2*r_s, size_world=size_world, n_rel=hypers.n_rel, n_head=4).to(dev)
    # decisionNN = GCNPos(hypers.n_embed_channel, size_kernal=3, dim_observe=2*r_s, size_world=size_world, n_rel=hypers.n_rel, n_head=4).to(dev)
    decisionNN = FCNActorCritic(in_channels=8 if cli.share_waypoints else 7).to(dev) # Weights do not depend on the map size
    for i in range(n_agents):
        # During the training time, all the agents share the same decision network. Modify this configuration can achieve distributed learning.
        agents[i].decisionNN = decisionNN
    world.add_agents(agents)
    optim = torch.optim.Adam(decisionNN.parameters(), lr=lr)
    # Halve lr when mean_reward has not reached a new best for 3 epochs. Patience > 1 because mean_reward is noisy between epochs
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode='max', factor=0.5, patience=3, min_lr=1e-5)
    decisionNN.train()
    best_reward = -np.inf
    if resume_path is not None:
        checkpoint = torch.load(resume_path, weights_only=True)
        decisionNN.load_state_dict(checkpoint['net_dict'])
        if 'optim_dict' in checkpoint:
            optim.load_state_dict(checkpoint['optim_dict'])
            lr_scheduler.load_state_dict(checkpoint['scheduler_dict'])
        best_reward = checkpoint.get('best_reward', resume_best_reward)
        lr_scheduler.best = best_reward # The plateau counting continues from the previous best
        print(f"Resumed from {resume_path} at epoch {start_epoch}, best mean_reward {best_reward:.4f}, lr {optim.param_groups[0]['lr']:.1e}")

    # Training
    for ep in range(start_epoch, start_epoch + epochs):
        buffers, bootstrap_values, stats = collect_trajectory(world, decisions_per_rollout)
        obs, masks, actions, old_log_probs, advantages, returns = process_trajectory(buffers, bootstrap_values)
        ppo_update(optim, obs, masks, actions, old_log_probs, advantages, returns)

        rewards = float(stats['mean_reward']) # Python float, so checkpoints load with torch.load(weights_only=True)
        lr_scheduler.step(rewards)
        current_return = returns.mean().item()
        # Save the best model by mean_reward (the world coverage reward). The return mostly tracks how far the critic has learned
        is_best = rewards > best_reward
        best_reward = max(best_reward, rewards)
        checkpoint = {'net_dict': decisionNN.state_dict(), 'optim_dict': optim.state_dict(), 'scheduler_dict': lr_scheduler.state_dict(),
                      'epoch': ep + 1, 'best_reward': best_reward, 'wandb_id': wandb.run.id}
        if save:
            torch.save(checkpoint, 'results/saved_models/model_' + affix + '_last.tar') # Latest state, to resume training
            if is_best:
                torch.save(checkpoint, 'results/saved_models/model_' + affix + '.tar')
        wandb.log({
            "epoch": ep,
            "mean_reward": rewards,
            "mean_agent_reward": stats['mean_agent_reward'],
            'mean_coverage': stats['mean_coverage'],
            'cvar_uncovered': stats['cvar_uncovered'],
            'return': current_return,
            'reached_frac': stats['reached_frac'],
            'blocked_frac': stats['blocked_frac'],
            'decision_steps': stats['decision_steps'],
            'lr': optim.param_groups[0]['lr']
        })

        if ep % 3 == 0:
            print(f"Iteration {ep}: reward = {rewards:.2f}")
            print(f"Iteration {ep}: return = {current_return:.2f}")

    # net_dict = decisionNN.state_dict()

    # if save:
    #     torch.save({'net_dict': net_dict}, 'results/saved_models/model_' + affix+ '.tar')

    wandb.finish()
        