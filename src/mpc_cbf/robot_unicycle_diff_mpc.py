import torch
import hypers
import numpy as np
import pypose as pp
import matplotlib.pyplot as plt


class UnicycleDiffMPC(pp.module.NLS):
    '''
    Include all data of the agents. The decision process is still decentralized.
    '''
    n_states = 3
    n_ctrl = 2
    lower = -5.
    upper = 5.
    linesearch_decay = 0.2
    max_linesearch_iter = 5
    
    def __init__(self, ids, dt, init_states, heatmap_prior, len_grid = 1, v_lim=1, omega_lim=torch.pi/4, r_d = 0.5, r_c=2.0, r_s=5, dev='cuda'):
        super().__init__()
        # Dynamics
        self.ids = ids
        self.n_agents = len(ids)
        self.dt = dt
        self.states = init_states
        self.v_range = [-v_lim, v_lim]
        self.omega_range = [-omega_lim, omega_lim]
        # Sensening and collision avoidance
        self.r_d = r_d
        self.r_c = r_c
        self.r_s = r_s
        # Communication
        self.neighbors = None
        self.local_embed = None
        # Memory
        heatmaps = np.tile(heatmap_prior[None, :, :], (len(ids), 1, 1))
        cov_lvls = np.zeros_like(heatmaps)
        self.current_maps = np.stack([heatmaps, cov_lvls], axis=1)
        self.size_world = heatmap_prior.shape
        self.len_grid = len_grid

        self.dev = dev

    def get_agent_dist(self):
        '''
        Get the inter-agent distance matrix. This is a bit cheating. In real experiment, this need to be replaced by a sensing based function.
        '''
        coords = self.states[:, 0:2]
        dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
        return dist

    def update_neighbors(self):
        dist = self.get_agent_dist()
        self.neighbors = dist <= self.r_c

    def update_local_maps(self, neighbors):
        '''
        Update the local maps for all agents to be the mean of their neighbors and itself.
        '''
        local_maps = np.zeros_like(self.current_maps) # (n_agents, 2, size, size)
        for i in range(self.n_agents):
            local_maps[i] = np.mean(self.current_maps[neighbors[i]], axis=0)

        self.current_maps = local_maps

    def generate_waypoints(self): # Need to check gradient flow
        targets = torch.zeros((self.n_agents, 3), device=self.dev)
        for i in range(self.n_agents):
            maps = torch.tensor(self.current_maps[i], device=self.dev, dtype=torch.float32)
            pos_neighbors = torch.tensor(self.states[self.neighbors[i], :], device=self.dev, dtype=torch.float32)
            target_temp = self.decisionNN(maps, pos_neighbors)
            # Scale the output to the environment size
            target_temp = target_temp * torch.tensor(np.concatenate([self.len_grid * self.size_world, np.pi*2], axis=0), device=self.dev)
            targets[i, :] = target_temp
        return targets

    def forward(self, x, u, t=None):
        squeeze = x.ndimension() == 1
        if squeeze:
           x = x.unsqueeze(0)
           u = u.unsqueeze(0)

        assert x.ndimension() == 2
        assert x.shape[0] == u.shape[0]
        assert x.shape[1] == 3
        assert u.shape[1] == 2
        assert u.ndimension() == 2
        px, py, theta = x[:, 0], x[:, 1], x[:, 2]
        v, omega = u[:, 0], u[:, 1]
        d_state = torch.stack([v*torch.cos(theta), v*torch.sin(theta), omega], dim=1)
        states = x + d_state * self.dt
        if squeeze:
            states = states.squeeze(0)
        return states

    def observation(self, x, u, t=None):
         return x

    # def get_discount_cost(self, costs):
    #         discounts = torch.tensor([hypers.discount**(i+1) for i in range(len(costs))])
    #         return torch.sum(costs * discounts)



if __name__=='__main__':
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    n_batch = 1
    dt = 0.1
    T = 7
    Q_x = 10
    Q_y = 10
    Q_theta = 10
    R_v = 0.5
    R_omega = 0.005
    n_states = 3
    n_control = 2
    n_sc = n_states + n_control
    Q = torch.diag(torch.tensor([Q_x, Q_y, Q_theta, R_v, R_omega]))
    Q = torch.tile(Q, (n_batch, T, 1, 1)).to(dev)
    p = torch.zeros((n_batch, T, n_sc), device=dev)
    # time  = torch.arange(0, T, device=dev) * dt

    target = torch.tensor([5., 8., 0.], device=dev)
    init_states = torch.tensor([1., 2., 0.], device=dev).unsqueeze(0)
    init_control = torch.tile(torch.tensor([0., 0.], device=dev), (n_batch, T, 1))

    unicycle = UnicycleDiffMPC(0, dt, init_states.squeeze())
    MPC = pp.module.MPC(unicycle, Q, p, T).to(dev)
    states = []
    for i in range(40):
        x, u, cost = MPC(dt, (unicycle.states - target).unsqueeze(0))
        unicycle.states = x[0, 1, :] + target
        states.append(unicycle.states)

    states = torch.stack(states, dim=0).cpu().numpy()
    plt.plot(states[:, 0])
    plt.plot(states[:, 1])
    plt.plot(states[:, 2])
    plt.show()
    # print(u)
    # print(cost)
    