'''
Evaluate a trained PPO checkpoint on mean coverage and CVaR, over several seeds (Phase 0 acceptance in docs/plan_diff_mpc.md).

Run from the repository root:
    python src/eval_ppo.py --checkpoint results/saved_models/<model>.tar

Both metrics are computed on the world map after every MPC step, with the hard sensing indicator of GridWorld.step:
    mean coverage:  (1/|G|) * sum_g h_g * c_g(t)                  (higher is better)
    CVaR_alpha:     exact CVaR of the empirical distribution of u_g(t) = h_g * (1 - c_g(t)), see GridWorld.cvar_uncovered    (lower is better)
Each seed gets a time average of each metric, and the report gives the mean and sample standard deviation over seeds.
CVaR_alpha is taken per step and then averaged over time, so it is not the CVaR of the values pooled over all steps.
'''
import argparse
import json
import os
import time
import casadi
import numpy as np
import torch
from torch.distributions import Categorical
from tqdm import tqdm
from env import GridWorld
from mpc_cbf.plan_dubins import plan_dubins_path
from mpc_cbf.robot_unicycle_local_map import MPC_CBF_Map_Unicycle
from networks.ACnet import FCNActorCritic
from utils import action2waypoints

# Same settings as train_distributed_ppo.py and test_distributed.py. A checkpoint is only comparable under the settings it was trained with
N_AGENTS = 4
SIZE_WORLD = (30, 30)
LEN_GRID = 1
T_MAX = 60 # Timeout of one decision, in MPC steps
REACH_TOL = 1.0 # A waypoint is reached within this distance
Q = [10, 10, 1]
R = [0.5, 0.01]
R_S = 3 # Sensing radius
R_W = 6 # Waypoint radius
R_C = 50 # Communication radius. Larger than the world diagonal 30*sqrt(2) = 42.4, so the default communication graph is complete
DT = 0.1
N = 30 # MPC horizon
TURN_RADIUS = 1 # Dubins turning radius
V_MAX = 5
V_LIM = [0, V_MAX]
OMEGA_LIM = [-casadi.pi / 3, casadi.pi / 3]
OBSTACLES = [(14, 4, 0), (18, 15, 0), (6, 19, 0), (29, 44, 0), (38, 15, 0), (36, 29, 0), (25, 26, 0)]


def make_heatmap():
    '''
    The training heatmap: six vertical bands of width 5, with heat 0, 0.2, ..., 1 from left to right.
    '''
    heatmap = np.ones(SIZE_WORLD)
    for i in range(6):
        heatmap[:, i * 5:(i + 1) * 5] = 0.2 * i
    return heatmap


def load_policy(path, dev):
    '''
    Load a checkpoint of FCNActorCritic. Returns (net, share_waypoints): an 8-channel input means the policy was trained with
    waypoint sharing (see MPC_CBF_Map_Unicycle.build_observation), a 7-channel input means it was not.
    '''
    state = torch.load(path, map_location=dev, weights_only=True)['net_dict']
    in_channels = state['conv_in.weight'].shape[1]
    net = FCNActorCritic(in_channels=in_channels).to(dev)
    net.load_state_dict(state)
    net.eval()
    return net, in_channels == 8


def make_world(net, dev, r_c=R_C, share_waypoints=False):
    '''
    Build a world with uncovered maps and agents at random states, all sharing the decision network. Uses the numpy global random state.
    r_c: Communication radius. Agents i and j exchange maps at a step if ||p_i - p_j|| <= r_c.
    share_waypoints: Agents also send their current waypoints to neighbors. Must match the policy's input channels.
    '''
    world = GridWorld(SIZE_WORLD, LEN_GRID, make_heatmap(), obstacles=None)
    states = np.concatenate((np.random.uniform(0., SIZE_WORLD[0], (N_AGENTS, 1)),
                             np.random.uniform(0., SIZE_WORLD[1], (N_AGENTS, 1)),
                             np.random.rand(N_AGENTS, 1)), axis=-1)
    agents = [MPC_CBF_Map_Unicycle(i, DT, N, V_LIM, OMEGA_LIM, Q, R, init_state=states[i, :], world_size=SIZE_WORLD, obstacles=OBSTACLES,
                                   flag_cbf=True, r_s=R_S, r_w=R_W, r_c=r_c, dev=dev,
                                   share_waypoints=share_waypoints) for i in range(N_AGENTS)]
    for agent in agents:
        agent.decisionNN = net
    world.add_agents(agents)
    return world


def start_decision(agent, agents, dev):
    '''
    Sample a new waypoint from the policy and plan the Dubins reference path to it. Same as start_decision in test_distributed.py.
    '''
    obs = agent.build_observation(agents)
    mask = torch.tensor(agent.valid_waypoints(), device=dev)
    with torch.no_grad():
        logits, _ = agent.decisionNN(obs)
    action = Categorical(logits=logits.squeeze(0).masked_fill(~mask, float('-inf'))).sample()
    goal = action2waypoints(action, SIZE_WORLD, LEN_GRID).cpu().numpy()
    agent.set_waypoint(goal)
    theta_goal = np.arctan2(goal[1] - agent.states[1], goal[0] - agent.states[0])
    path_x, path_y, path_yaw, _, _ = plan_dubins_path(agent.states[0], agent.states[1], agent.states[2], goal[0], goal[1], theta_goal,
                                                      1 / TURN_RADIUS, step_size=V_MAX * DT / TURN_RADIUS)
    return {'goal': goal, 'ref': np.array([path_x, path_y, path_yaw]).T, 'steps': 0,
            'blocked_at_start': agent.waypoint_blocked(goal),
            'X0': casadi.repmat(agent.states, 1, N + 1), 'u0': casadi.DM.zeros((agent.n_controls, N))}


def graph_stats(dists, r_c):
    '''
    Statistics of the communication graph with adjacency A_ij = 1[||p_i - p_j|| <= r_c], i != j.
    Returns (mean degree (1/n) sum_i sum_{j != i} A_ij, connected), where connected is True if every pair of agents is joined by a path.
    A pair joined only by a path of k hops still exchanges maps, with a delay of k steps, because maps are merged every step.
    '''
    n = dists.shape[0]
    adj = (dists <= r_c) & ~np.eye(n, dtype=bool)
    reach = np.eye(n, dtype=bool) | adj
    # After k squarings, reach holds all paths of length <= 2^k, and n - 1 hops suffice
    for _ in range(int(np.ceil(np.log2(max(n - 1, 1))))):
        reach = (reach.astype(int) @ reach.astype(int)) > 0
    return float(adj.sum() / n), bool(reach.all())


def rollout(world, n_steps, alpha, dev):
    '''
    Run the asynchronous decision loop of test_distributed.test for n_steps MPC steps.
    Returns a dict of per-step lists of length n_steps: mean coverage, CVaR_alpha, mean degree and connectivity of the communication graph.
    '''
    agents = world.agents
    ub = [SIZE_WORLD[1] * LEN_GRID - 0.1, SIZE_WORLD[0] * LEN_GRID - 0.1, casadi.inf]
    lb = [0, 0, -casadi.inf]
    decisions = [None] * N_AGENTS
    coverages, cvars, degrees, connected = [], [], [], []
    for _ in tqdm(range(n_steps), desc='Evaluating'):
        dists = world.agents_dist()
        degree, conn = graph_stats(dists, agents[0].r_c)
        degrees.append(degree)
        connected.append(conn)
        for i in range(N_AGENTS):
            agents[i].update_neighbors(dists[i, :])
        for i in range(N_AGENTS):
            agents[i].share_local_maps(agents)
        for i in range(N_AGENTS):
            agents[i].update_heatmap_cov()

        for i in range(N_AGENTS):
            d = decisions[i]
            if d is not None:
                reached = np.linalg.norm(agents[i].states[0:2] - d['goal']) < REACH_TOL
                blocked = not d['blocked_at_start'] and agents[i].waypoint_blocked(d['goal'])
                if reached or blocked or d['steps'] >= T_MAX:
                    decisions[i] = None
            if decisions[i] is None:
                decisions[i] = start_decision(agents[i], agents, dev)

        for i in range(N_AGENTS):
            d = decisions[i]
            u, X_pred = agents[i].solve(d['X0'], d['u0'], d['ref'], d['steps'], ub, lb)
            _, X_next, d['u0'] = agents[i].shift_timestep(DT, 0, casadi.DM(agents[i].states), u)
            agents[i].states = X_next[:, 0]
            d['X0'] = casadi.horzcat(casadi.DM(agents[i].states), X_pred[:, 2:], X_pred[:, -1])
            d['steps'] += 1
            agents[i].update_local_cov()
            agents[i].update_local_heatmap(world.heatmap)
        world.step()
        coverages.append(world.mean_coverage())
        cvars.append(world.cvar_uncovered(alpha))
    return {'coverages': coverages, 'cvars': cvars, 'degrees': degrees, 'connected': connected}


def summarize(values):
    '''
    Time averages of one metric's per-step values: over the whole rollout, and over its second half.
    The second half reduces the effect of the start from zero coverage, which takes order 1/decay = 1000 steps to be forgotten.
    '''
    return {'all': float(np.mean(values)), 'second_half': float(np.mean(values[len(values) // 2:]))}


def main():
    '''
    Evaluate the checkpoint on every seed, print the mean and standard deviation over seeds, and save the results as JSON.
    '''
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True, help='Checkpoint saved by train_distributed_ppo.py')
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    parser.add_argument('--n-steps', type=int, default=50 * T_MAX, help='MPC steps per seed. The default is the test_distributed.py length')
    parser.add_argument('--alpha', type=float, default=0.1, help='Tail fraction of CVaR')
    parser.add_argument('--r-c', type=float, default=R_C, help='Communication radius. The default is the training value')
    parser.add_argument('--out', default=None, help='Output JSON path. Default: results/eval/<checkpoint name>.json')
    args = parser.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net, share_waypoints = load_policy(args.checkpoint, dev)

    per_seed = {}
    for seed in args.seeds:
        # test_distributed.py seeds only torch, but the initial states come from numpy
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        world = make_world(net, dev, args.r_c, share_waypoints)
        start = time.perf_counter()
        traj = rollout(world, args.n_steps, args.alpha, dev)
        coverages, cvars = traj['coverages'], traj['cvars']
        per_seed[seed] = {'mean_degree': float(np.mean(traj['degrees'])), 'connected_frac': float(np.mean(traj['connected'])),'mean_coverage': summarize(coverages), 'cvar_uncovered': summarize(cvars),
                          'seconds_per_step': (time.perf_counter() - start) / args.n_steps,
                          'mean_coverage_per_step': coverages, 'cvar_uncovered_per_step': cvars}
        print(f"seed {seed}: mean_coverage {per_seed[seed]['mean_coverage']['all']:.4f}, CVaR_{args.alpha} {per_seed[seed]['cvar_uncovered']['all']:.4f}, "
              f"{per_seed[seed]['seconds_per_step']:.3f} s/step")

    report = {}
    for metric in ('mean_coverage', 'cvar_uncovered'):
        for window in ('all', 'second_half'):
            values = [per_seed[seed][metric][window] for seed in args.seeds]
            # Sample standard deviation is undefined for one seed
            std = float(np.std(values, ddof=1)) if len(values) > 1 else float('nan')
            report[f'{metric}/{window}'] = {'mean': float(np.mean(values)), 'std': std}
            print(f"{metric:15s} {window:12s} {report[f'{metric}/{window}']['mean']:.4f} +- {std:.4f}")

    # The suffix keeps the default file name of Phase 0 when r_c is the training value
    suffix = '' if args.r_c == R_C else f'_rc{args.r_c:g}'
    out = args.out or os.path.join('results', 'eval', os.path.splitext(os.path.basename(args.checkpoint))[0] + suffix + '.json')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out, 'w') as f:
        json.dump({'checkpoint': args.checkpoint, 'r_c': args.r_c, 'share_waypoints': share_waypoints, 'alpha': args.alpha, 'n_steps': args.n_steps, 'seeds': args.seeds, 'report': report, 'per_seed': per_seed}, f)
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
