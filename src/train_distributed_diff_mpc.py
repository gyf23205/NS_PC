import os
import pickle
import torch
import numpy as np
import hypers
from utils import action2waypoints
from env import GridWorldSepAgents
from networks.gcn import GCNDistributedMap
from mpc import mpc
from mpc.mpc import QuadCost, LinDx, GradMethods
from mpc.env_dx import pendulum
from mpc_cbf.robot_unicycle_diff_mpc import UnicycleDiffMPC
from mpc_cbf.plan_dubins import plan_dubins_path
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

def compute_gradient_norm(model, norm_type=2):
    with torch.no_grad():
        total_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                param_norm = param.grad.norm(norm_type)
                total_norm += param_norm.item() ** norm_type
        total_norm = total_norm ** (1.0 / norm_type)
    return total_norm

def train(world, optim):
    '''
    Define one training episode.
    For each agent, generate one waypoint, following by several MPC steps.
    '''
    agents = world.agents
    observations = world.check()
    ref_states = []
    # lb = [-casadi.inf, -casadi.inf, -casadi.inf]
    # ub = [casadi.inf, casadi.inf, casadi.inf]

    ref_states_list = []
    temp = []
    neighbors = agents.update_neighbors() # Boolean, (n_agents, n_agents)
    agents.update_local_maps(neighbors) # (n_agents, 2, size, size)
    # states = torch.tensor(agents.get_agents_pos(), dtype=torch.float32, device=dev)
    targets = agents.generate_waypoints()

    px = -torch.sqrt(goal_weights)*targets
    p = torch.cat((px, torch.zeros(agents.n_ctrl)))
    # n_inner = np.min([n_inner, len(ref_states[i])])
    for k in range(n_inner): # Multiply MPC steps for each training step
        nominal_states, nominal_actions, nominal_objs = mpc.MPC(
        agents.n_states, agents.n_ctrl, mpc_T,
        u_init=None,
        u_lower=agents[0].lower, u_upper=agents[0].upper,
        lqr_iter=50,
        verbose=0,
        exit_unconverged=False,
        detach_unconverged=False,
        linesearch_decay=agents[0].linesearch_decay,
        max_linesearch_iter=agents[0].max_linesearch_iter,
        grad_method=GradMethods.AUTO_DIFF,
        eps=1e-2,
    )(states, QuadCost(Q, p), model)
        # cost_world_list.append(torch.tensor(world.get_cost_max()))
        heatmaps.append(np.copy(world.heatmap))
        cov_lvls.append(np.copy(world.cov_lvl))

    
    loss = torch.mul(torch.stack(log_probs), cost).sum()
    # optim.zero_grad()
    loss.backward()
    optim.step()
    grad_norm = compute_gradient_norm(decisionNN)

    print("Cost:%.3f"%cost.sum().detach().cpu().numpy())
    print('loss: %.3f'%loss.detach().cpu().numpy())
    print('Gradient norm: %.3f'%grad_norm)
    print()
    
    writer.add_scalar("Cost/cost", cost.sum().detach().cpu().numpy(), ep * T + t)
    writer.add_scalar("Cost/world", cost_world.sum().detach().cpu().numpy(), ep * T + t)
    writer.add_scalar("Cost/agent", cost_agents.sum().detach().cpu().numpy(), ep * T + t)
    writer.add_scalar("Loss/train", loss.detach().cpu().numpy(), ep * T + t)
    writer.add_scalar('Norm/grad', grad_norm, ep * T + t)
    writer.flush()
 


if __name__=='__main__':
    # Set training to be deterministic
    seed = 5
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    ########## Hyperparameters ##########
    # World and agents
    size_world = (30, 30)
    len_grid = 1
    n_agents = 4
    heatmap = np.ones(size_world)
    for i in range(6):
        heatmap[:, int(i*5):int((i+1)*5)] = 0.2 * i # * np.random.uniform(0, 1, (20, 20))
    obstacles = [(14,4,0), (18,15,0), (6,19,0), (29, 44,0), (38,15,0), (36,29,0), (25, 26,0)]
    n_states = UnicycleDiffMPC.n_states
    n_ctrl = UnicycleDiffMPC.n_ctrl
    upper = UnicycleDiffMPC.upper
    lower = UnicycleDiffMPC.lower

    # Training
    epochs = 5
    dim_embed = 64
    n_rel = 5
    T = 10
    n_inner = 50
    lr = 1e-4

    # MPC
    goal_weights = torch.tensor((10, 10, 1))
    ctrl_penalty = 0.001
    dt = 0.1
    q = torch.cat((
    goal_weights,
    ctrl_penalty*torch.ones(n_ctrl)
    ))
    
    mpc_T = 30
    Q = torch.diag(q).unsqueeze(0).unsqueeze(0).repeat(mpc_T, n_agents, 1, 1)
    r = 3 
    v = 5
    v_lim = torch.tensor([0.0, v])
    omega_lim = torch.tensor([-torch.pi/4, torch.pi/4])
    ########## Hyperparameters end ##########

    world = GridWorldSepAgents(size_world, len_grid, heatmap, obstacles=obstacles)
    affix = f'agent{n_agents}_epoch{epochs}_pre_only'
    writer = SummaryWriter(log_dir='runs/overfitting/' + affix)
    thre = np.mean(heatmap * 0.3)

    # Define hyperparameters
    hparams = {
        'epochs': epochs,
        'T': T,
        "n_inner": n_inner,
        # 'cost': 'agent+mean_world',
        'r_c':r_c,
        'r_s':r_s,
        'mpc_T': mpc_T,
    }   
    # writer.add_hparams(hparams, {})
    save = True

    xy_init = torch.rand(n_agents, 2) * torch.tensor(size_world, dtype=torch.float32)
    # xy_init[0, :] = np.array([25, 25])
    theta_init = torch.rand(n_agents, 1) * 2 * np.pi
    state_init = torch.cat([xy_init, theta_init], dim=1)
    # t0_list = [0 for i in range(n_agents)]
    ids = np.arange(n_agents)
    agents = UnicycleDiffMPC(ids, dt, state_init)
    # Network should intake (batch, n_agents, n_features)
    decisionNN = GCNDistributedMap(size_world, dim_embed, n_rel).to(dev)
    agents.decisionNN = decisionNN
    world = GridWorldSepAgents(size_world, len_grid, heatmap, obstacles)
    optim = torch.optim.Adam(decisionNN.parameters(), lr=lr)
    torch.nn.utils.clip_grad_norm_(decisionNN.parameters(), max_norm=20.)
    decisionNN.train()
    # Data for visualization
    cat_states_list = [np.tile(agents[i].states[..., None], (1, mpc_T+1)) for i in range(n_agents)] # !!!!!!!!!!!!!!!!!!!
    heatmaps = []
    cov_lvls = []
    xy_goals_all = []

    # Training
    for ep in range(epochs):
        optim.zero_grad()
        for t in range(T):
            print(t)
            train(world, optim)


    net_dict = decisionNN.state_dict()
    log_dict = {'cat_states_list': cat_states_list,
                'heatmaps': heatmaps,
                'cov_lvls': cov_lvls,
                'xy_goals': xy_goals_all,
                'obstacles': obstacles}
    
    with open(f'./results/traj_log/train_traj_' + affix + '.pkl', 'wb') as f:
        pickle.dump(log_dict, f)

    if save:
        torch.save({'net_dict': net_dict}, 'results/saved_models/model_' + affix+ '.tar')
        