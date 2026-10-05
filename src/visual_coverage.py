import pickle
import numpy as np
from env import GridWorld
from visualization import simulate, animate_probs
from datetime import datetime


if __name__=='__main__':
    size_world = (30, 30)
    len_grid = 1
    heatmap = np.ones(size_world) * 0
    heatmap[20:40, 25:45] = 0.8
    world = GridWorld(size_world, len_grid, heatmap, obstacles=None)
    n_agents = 4
    epochs = 40
    date = '2026-09-28'
    run_tag = 'rw6' # Suffix of the model name, e.g. 'rw6' ('' for none)
    affix = f'agent{n_agents}_epoch{epochs}_distributed_ppo_shuffled_clipped' + f'_{date}' + (f'_{run_tag}' if run_tag else '')
    # affix = f'agent{n_agents}_epoch{epochs}_centralized_ppo_shuffled'
    
    with open(f'./results/traj_log/train_traj_' + affix + '.pkl', 'rb') as f:
        log_dict = pickle.load(f)

    # Downsampling the frames
    interval = 2 # Keep every 2nd MPC step (dt=0.1 s), so one frame = 0.2 s
    fps = 20 # 20 fps x 0.2 s per frame = 4x real time
    cat_states_list = log_dict['cat_states_list']
    for i in range(len(cat_states_list)):
        cat_states_list[i] = cat_states_list[i][:, :, ::interval]
    heatmaps = log_dict['heatmaps'][::interval]
    cov_lvls =  log_dict['cov_lvls'][::interval]
    probs = np.array(log_dict['probs'])
    goals = np.array(log_dict['xy_goals'])
    if len(goals) == len(log_dict['heatmaps']):
        # Asynchronous decisions: goals and probs are logged at every MPC step
        goals = goals[::interval]
        probs = probs[::interval]
    else:
        # Synchronous decisions: goals and probs are logged once per decision
        n_inner = len(heatmaps) / len(goals)
        goals = np.repeat(goals, n_inner, axis=0)
        probs = np.repeat(probs, n_inner, axis=0)
    obstacles = log_dict['obstacles']
    # Obstacle size used by the agents (MPC_CBF_Map_Unicycle defaults). The obstacle tuples in the log have radius 0
    obs_diam, r_d = 3, 0.5
    n_frames = cat_states_list[0].shape[-1] - 1
    init_states = np.array([cat_states_list[i][:, 0, 0] for i in range(n_agents)])
    simulate(world, n_agents, cat_states_list, heatmaps, cov_lvls, goals, obstacles,
              n_frames, init_states, save=True, save_path='results/visual_train_' + affix + '.mp4', fps=fps,
              obs_radius=obs_diam / 2, safety_radius=r_d / 2 + obs_diam / 2)
    animate_probs(probs, size_world, save=True, save_path='results/visual_probs_' + affix + '.mp4', fps=fps) # Same fps, so both videos stay in sync
    print('Animations saved!')