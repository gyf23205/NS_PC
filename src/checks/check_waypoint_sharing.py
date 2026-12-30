'''
Check of waypoint sharing in MPC_CBF_Map_Unicycle (share_waypoints=True). No gradient path is involved, so this is an exact check, not a finite-difference one.

Run from the repository root:  python src/checks/check_waypoint_sharing.py

Checked properties, with w_j the waypoint of agent j, x_g the center of grid g, and N_i = {j != i : ||p_i - p_j|| <= r_c}:
 1. Default (share_waypoints=False): the observation has 7 channels, equal to the first 7 channels with sharing on.
 2. Channel 8 of agent i equals sum_{j in N_i} exp(-||x_g - w_j||^2 / r_s^2): neighbors only, never its own waypoint.
 3. A waypoint set after a communication round is seen only after the next round (one round of delay, as for maps).
 4. Once j leaves the range r_c, i no longer has w_j after the next round.
'''
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mpc_cbf.robot_unicycle_local_map import MPC_CBF_Map_Unicycle

SIZE_WORLD = (30, 30)
R_S = 3


def make_agents(states, r_c, share):
    '''
    Agents with the training MPC settings at the given states (x, y, theta).
    '''
    return [MPC_CBF_Map_Unicycle(i, 0.1, 30, [0, 5], [-np.pi / 3, np.pi / 3], [10, 10, 1], [0.5, 0.01], init_state=np.array(s, dtype=float),
                                 world_size=SIZE_WORLD, obstacles=[(14, 4, 0)], flag_cbf=True, r_s=R_S, r_w=6, r_c=r_c, dev='cpu',
                                 share_waypoints=share) for i, s in enumerate(states)]


def communicate(agents):
    '''
    One communication round, in the same order as communicate() in train_distributed_ppo.py.
    '''
    pos = np.array([a.states[0:2] for a in agents])
    dists = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    for i, a in enumerate(agents):
        a.update_neighbors(dists[i])
    for a in agents:
        a.share_local_maps(agents)
    for a in agents:
        a.update_heatmap_cov()


def bump(agent, w):
    '''
    Expected channel-8 contribution of one waypoint w.
    '''
    return np.exp(-((agent.x_coord - w[0])**2 + (agent.y_coord - w[1])**2) / R_S**2)


def main():
    '''
    Run every check and stop at the first failure.
    '''
    states = [(5, 5, 0), (8, 5, 0), (25, 25, 0)] # Agents 0 and 1 are 3 apart, agent 2 is about 28 from both
    goals = [np.array([5.5, 9.5]), np.array([12.5, 3.5]), np.array([20.5, 20.5])]
    r_c = 10

    # 1. Default observation is unchanged
    plain, shared = make_agents(states, r_c, False), make_agents(states, r_c, True)
    for agents in (plain, shared):
        for a, g in zip(agents, goals):
            a.set_waypoint(g)
        communicate(agents)
    obs_plain, obs_shared = plain[0].build_observation(plain), shared[0].build_observation(shared)
    assert obs_plain.shape == (1, 7, *SIZE_WORLD), obs_plain.shape
    assert obs_shared.shape == (1, 8, *SIZE_WORLD), obs_shared.shape
    assert np.array_equal(obs_plain.numpy(), obs_shared[:, :7].numpy())
    print('1 ok: default observation has 7 channels and equals the first 7 with sharing on')

    # 2. Neighbors only: agent 0 sees w_1 only, agent 2 sees nothing
    ch = lambda i: shared[i].build_observation(shared)[0, 7].numpy()
    assert np.allclose(ch(0), bump(shared[0], goals[1]), atol=1e-6)
    assert np.allclose(ch(1), bump(shared[1], goals[0]), atol=1e-6)
    assert np.allclose(ch(2), 0)
    print('2 ok: channel 8 is the sum of Gaussians at the waypoints of neighbors within r_c, without the own waypoint')

    # 3. One round of delay
    new_goal = np.array([2.5, 2.5])
    shared[1].set_waypoint(new_goal)
    assert np.allclose(ch(0), bump(shared[0], goals[1]), atol=1e-6)
    communicate(shared)
    assert np.allclose(ch(0), bump(shared[0], new_goal), atol=1e-6)
    print('3 ok: a new waypoint is seen after the next communication round')

    # 4. Out of range drops the waypoint
    shared[1].states = np.array([25.0, 5.0, 0.0])
    communicate(shared)
    assert np.allclose(ch(0), 0)
    print('4 ok: a waypoint is dropped once its sender is out of range')

    # Complete graph: agent 0 sees both other waypoints
    full = make_agents(states, 50, True)
    for a, g in zip(full, goals):
        a.set_waypoint(g)
    communicate(full)
    assert np.allclose(full[0].build_observation(full)[0, 7].numpy(), bump(full[0], goals[1]) + bump(full[0], goals[2]), atol=1e-6)
    print('5 ok: with r_c = 50 (complete graph) every other waypoint is received')
    print('All checks passed')


if __name__ == '__main__':
    main()
