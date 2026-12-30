import os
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
from utils import dm_to_array
from torch.utils.tensorboard import SummaryWriter
import wandb
from datetime import datetime
import pickle

def get_theta_goals(xy_goal, pos):
    diff = xy_goal - pos.view(n_agents, 2)
    theta_goal = torch.atan2(diff[:, 1], diff[:, 0]).view(n_agents, 1)
    return theta_goal


def start_decision(agent, agents):
    '''
    Sample a new waypoint for one agent and plan the Dubins reference path to it.
    Same as in train_distributed_ppo.py: the waypoint is restricted to grids inside the waypoint radius r_w and outside sensed obstacles.
    '''
    obs = agent.build_observation(agents)
    mask = torch.tensor(agent.valid_waypoints(), device=dev)
    with torch.no_grad():
        logits, value = agent.decisionNN(obs)
    dist = Categorical(logits=logits.squeeze(0).masked_fill(~mask, float('-inf')))
    action = dist.sample()
    xy_goal = action2waypoints(action, size_world, len_grid).cpu().numpy()
    theta_goal = np.arctan2(xy_goal[1] - agent.states[1], xy_goal[0] - agent.states[0]) # plan_dubins_path expects radians
    # Dubins takes curvature (1/turning radius), and its step_size is scaled by curvature: v*dt/r gives v*dt meters between points
    path_x, path_y, path_yaw, _, _ = plan_dubins_path(agent.states[0], agent.states[1], agent.states[2],
                                                      xy_goal[0], xy_goal[1], theta_goal, 1 / r, step_size=v*dt / r)
    return {'probs': dist.probs.cpu().numpy().astype(np.float32), 'goal': xy_goal, 'ref': np.array([path_x, path_y, path_yaw]).T, 'steps': 0,
            'blocked_at_start': agent.waypoint_blocked(xy_goal), # Only in the fallback of valid_waypoints. Such a waypoint is not dropped
            'X0': casadi.repmat(agent.states, 1, N + 1), 'u0': casadi.DM.zeros((agent.n_controls, N))}

def test(world, n_steps):
    '''
    Run the agents asynchronously for n_steps MPC steps: each agent samples a new waypoint when it reaches the current one,
    when the current one turns out to be inside a newly sensed obstacle (dropped), or after t_max steps.
    Logs the data for visualization at every MPC step.
    '''
    agents = world.agents
    ub = [size_world[1] * len_grid - 0.1, size_world[0] * len_grid - 0.1, casadi.inf]
    lb = [0, 0, -casadi.inf]
    decisions = [None] * n_agents
    n_closed, n_reached, n_blocked = 0, 0, 0
    for t in tqdm(range(n_steps), desc="Testing"):
        # Comunicate local heatmap and cov_lvl with neighbors
        dists = world.agents_dist()
        for i in range(n_agents):
            agents[i].update_neighbors(dists[i, :])
        for i in range(n_agents):
            agents[i].share_local_maps(agents)
        for i in range(n_agents):
            agents[i].update_heatmap_cov()

        # Close finished decisions and sample new waypoints
        for i in range(n_agents):
            d = decisions[i]
            if d is not None:
                reached = np.linalg.norm(agents[i].states[0:2] - d['goal']) < reach_tol
                blocked = not d['blocked_at_start'] and agents[i].waypoint_blocked(d['goal'])
                if reached or blocked or d['steps'] >= t_max:
                    decisions[i] = None
                    n_closed += 1
                    n_reached += reached
                    n_blocked += blocked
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
            d['steps'] += 1
            agents[i].update_local_cov()
            agents[i].update_local_heatmap(world.heatmap)

            # Log for visualization
            cat_states_list[i].append(dm_to_array(X_pred))
        world.step()
        heatmaps.append(np.copy(world.heatmap))
        cov_lvls.append(np.copy(world.cov_lvl))
        xy_goals_all.append(np.stack([d['goal'] for d in decisions], axis=0))
        probs_all.append(np.stack([d['probs'] for d in decisions], axis=0))
        mean_coverages.append(world.mean_coverage())
        cvars_uncovered.append(world.cvar_uncovered(cvar_alpha))

        if (t + 1) % t_max == 0:
            cov_mean = world.get_cost_mean(thre=thre)
            print(f'step {t+1}: cov_mean {cov_mean:.4f}, mean_coverage {mean_coverages[-1]:.4f}, CVaR_{cvar_alpha} {cvars_uncovered[-1]:.4f}, '
                  f'decisions {n_closed}, reached {n_reached / max(n_closed, 1):.2f}, dropped {n_blocked / max(n_closed, 1):.2f}')
            writer.add_scalar("Cost/mean", cov_mean, t + 1)
            writer.add_scalar("Metric/mean_coverage", mean_coverages[-1], t + 1)
            writer.add_scalar("Metric/cvar_uncovered", cvars_uncovered[-1], t + 1)
            writer.flush()


if __name__=='__main__':
    # Set training to be deterministic
    seed = 1
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

    # Exvironment settings
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    n_agents = 4
    epochs = 40 # Epochs of the model to test (used in the model file name)
    epochs_test = 50 # Test length in units of t_max MPC steps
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

    date = '2026-09-28'
    world = GridWorld(size_world, len_grid, heatmap, obstacles=None)
    run_tag = 'rw6' # Suffix of the model name, e.g. 'rw6' ('' for none)
    affix = f'agent{n_agents}_epoch{epochs}_distributed_ppo_shuffled_clipped' + f'_{date}' + (f'_{run_tag}' if run_tag else '')
    writer = SummaryWriter(log_dir='runs/overfitting/' + affix)

    thre = np.mean(heatmap * 0.3)
    cvar_alpha = 0.1 # Tail fraction of the reported CVaR metric


    # MPC settings
    Q_x = 10
    Q_y = 10
    Q_theta = 1
    R_v = 0.5
    R_omega = 0.01
    r_s = 3 # Sensing radius
    r_w = 6 # Waypoint radius: the next waypoint is chosen within this distance
    r_c = 50
    dt = 0.1
    N = 30
    r = 1 # Dubins turning radius
    v = 5

    v_lim = [0, v]
    omega_lim = [-casadi.pi/3, casadi.pi/3]
    Q = [Q_x, Q_y, Q_theta]
    R = [R_v, R_omega]
    obstacles = [(14,4,0), (18,15,0), (6,19,0), (29, 44,0), (38,15,0), (36,29,0), (25, 26,0)]

    save = True

    # # Initialize wandb
    # wandb.login(key=os.environ['WANDB_API_KEY'])
    # wandb.init(project="NSPC", name="distributed-ppo" + date, config={
    #     "n_agents": n_agents,
    #     "epochs": epochs,
    #     "n_inner": n_inner,
    #     "T": T,
    #     "gamma": gamma,
    #     "lr": lr,
    #     "ppo_epochs": ppo_epochs,
    #     "mini_batch_size": mini_batch_size,
    #     "steps_per_rollout": steps_per_rollout,
    #     "c1": c1,
    #     "c2": c2
    # })

    # TODO Move the definition of obstacles to env, not in agents. Agents must be able to detect obstacles on the run.
    x_init = np.random.uniform(0., size_world[0], (n_agents, 1))
    y_init = np.random.uniform(0., size_world[1], (n_agents, 1))
    # xy_init[0, :] = np.array([25, 25])
    theta_init= np.random.rand(n_agents, 1)
    state_init = np.concat((x_init, y_init, theta_init), axis=-1)
    # state_init = np.array([[15, 15, 3*np.pi/4],[15, 15, -np.pi/4],[15, 15, np.pi/4]])
    # t0_list = [0 for i in range(n_agents)]
    agents = [MPC_CBF_Map_Unicycle(i, dt, N, v_lim, omega_lim, Q, R, init_state=state_init[i, :], world_size=size_world, obstacles=obstacles, flag_cbf=True, r_s=r_s, r_w=r_w, r_c=r_c) for i in range(n_agents)]
    # decisionNN = GraphConvNet(hypers.n_embed_channel, size_kernal=3, dim_observe=2*r_s, size_world=size_world, n_rel=hypers.n_rel, n_head=4).to(dev)
    # decisionNN = GCNPos(hypers.n_embed_channel, size_kernal=3, dim_observe=2*r_s, size_world=size_world, n_rel=hypers.n_rel, n_head=4).to(dev)
    decisionNN = FCNActorCritic(in_channels=7).to(dev) # Weights do not depend on the map size
    decisionNN.load_state_dict(torch.load('results/saved_models/model_' + affix + '.tar', weights_only=True)['net_dict'])
    for i in range(n_agents):
        # During the training time, all the agents share the same decision network. Modify this configuration can achieve distributed learning.
        agents[i].decisionNN = decisionNN
    world.add_agents(agents)
    decisionNN.eval()
    # Data for visualization, logged at every MPC step
    cat_states_list = [[np.tile(agents[i].states[..., None], (1, N+1))] for i in range(n_agents)]
    heatmaps = []
    cov_lvls = []
    xy_goals_all = []
    probs_all = []
    mean_coverages = []
    cvars_uncovered = []

    # Test
    test(world, epochs_test * t_max)
    print(f'Time average over {len(mean_coverages)} steps: mean_coverage {np.mean(mean_coverages):.4f}, CVaR_{cvar_alpha} {np.mean(cvars_uncovered):.4f}')
    cat_states_list = [np.stack(c, axis=2) for c in cat_states_list] # (n_states, N+1, n_steps+1) per agent


    log_dict = {'cat_states_list': cat_states_list,
                'heatmaps': heatmaps,
                'cov_lvls': cov_lvls,
                'xy_goals': xy_goals_all,
                'probs': probs_all,
                'obstacles': obstacles,
                'mean_coverage': mean_coverages,
                'cvar_uncovered': cvars_uncovered,
                'cvar_alpha': cvar_alpha}
    
    with open(f'./results/traj_log/train_traj_' + affix + '.pkl', 'wb') as f:
        pickle.dump(log_dict, f)
        