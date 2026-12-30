import numpy as np
import matplotlib.pyplot as plt


class GridWorld(object):
    def __init__(self, size_world, len_grid, heatmap, obstacles, decay=0.001, increase=0.05, alpha=-5) -> None:
        '''
        The left-up is (0, 0). Down and right are positive directions for y and x.
        size: 2-D integer array. Size of the grid world.
        len_grid: Edge length of each square grid.
        rate: 2-D array with the same size of heatmap, indicating the changing rate of each grid.
        decay: Decaying rate of coverage level
        increase: Increasing rate of coverage level when been covered by agents. cov_lvl += increase * n_agents_covering.
        '''
        self.size_world = size_world
        self.obstacle = None # Add later
        self.heatmap = heatmap
        self.cov_lvl = np.zeros_like(self.heatmap) # Coverage level, naturally decay. Increase when a grid been checked.
        self.heatmap_pad = None
        self.agents = []
        self.env_state = None
        self.cov_max = 1
        self.heat_max = 1
        self.decay = decay
        self.increase = increase
        self.len_grid = len_grid
        self.agent_rs = None
        self.alpha = alpha
        self.x_coord = 0.5 * len_grid + np.repeat(np.arange(size_world[1])[None, :] * len_grid, size_world[0], axis=0)
        self.y_coord = 0.5 * len_grid + np.repeat(np.arange(size_world[0])[:, None] * len_grid, size_world[1], axis=1)
        print()
    
    def init_agents_pos(self, pos):
        for i,a in enumerate(self.agents):
            a.states[0:2] = pos[i, :]

    def get_agents_pos(self):
        pos = [a.states for a in self.agents]
        return np.array(pos)


    def grid_agents_dist(self):
        dist = []
        for a in self.agents:
            dx = self.x_coord - a.states[0]
            dy = self.y_coord - a.states[1]
            dist.append(np.sqrt(dx**2 + dy**2))
        return dist

    def agents_dist(self):
        '''
        Get the inter-agent distance matrix. This is a bit cheating. In real experiment, this need to be replaced by a sensing based function.
        '''
        coords = np.array([a.states[0:2] for a in self.agents])
        dist = np.array([np.linalg.norm(coords[i, :] - coords, axis=1) for i in range(coords.shape[0])])
        return dist
    

    def check(self):
        '''
        Check the surrounding environemtn and return the observations. Now using square shape observing regions.
        '''
        observations = []
        grid_agent_dist = self.grid_agents_dist()
        for i, agent in enumerate(self.agents):
            # dist = np.sqrt((self.x_coord - agent.states[0])**2 + (self.y_coord - agent.states[1])**2)
            current_grid = (int((agent.states[0] + self.agent_rs) / self.len_grid),
                             int((agent.states[1] + self.agent_rs) / self.len_grid))
            r_s_grid = np.ceil(self.agent_rs / self.len_grid)
            left, right = int(current_grid[0] - r_s_grid), int(current_grid[0] + r_s_grid),
            up, down = int(current_grid[1] - r_s_grid), int(current_grid[1] + r_s_grid)
            # print(current_grid)
            # print((left, right, up, down))
            temp = np.copy(self.heatmap_pad)
            mask = grid_agent_dist[i] > self.agent_rs
            mask = np.pad(mask, int(np.ceil(self.agents[0].r_s / self.len_grid)), constant_values=True)
            temp[mask] = 0
            observations.append(temp[None, up:down+1, left:right+1])
            # observations.append(np.ones((1,6,6))*0.1*i)
        return observations

    def check_square(self):
        '''
        Check the surrounding environemtn and return the observations. Now using square shape observing regions.
        '''
        observations = []
        grid_agent_dist = self.grid_agents_dist()
        for i, agent in enumerate(self.agents):
            obs = np.zeros(self.size_world)
            mask = grid_agent_dist[i] < self.agent_rs
            obs[mask] = self.heatmap[mask]
            observations.append(obs)
        return observations

    def step(self):
        grid_agent_dist = self.grid_agents_dist()
        for d in grid_agent_dist:
            self.cov_lvl[d < self.agent_rs] += self.increase
        self.cov_lvl -= self.decay
        self.cov_lvl[self.cov_lvl < 0] = 0
        self.cov_lvl[self.cov_lvl > self.cov_max] = self.cov_max
        # self.cov_lvl = np.ones_like(self.heatmap)

    def get_agent_gains(self, cov_before):
        '''
        Coverage gain produced by each agent in the last step(), used as per-agent reward.
        The gain of a grid over "no agent there" is split equally among the agents covering it, weighted by heat and summed over each agent's covered grids.
        Normalized by the maximum gain per step (a full sensing disc of uncovered grids with heat 1), so each gain is in [0, ~1].
        cov_before: cov_lvl before step().
        '''
        covered = np.array(self.grid_agents_dist()) < self.agent_rs # (n_agents, height, width)
        n_cover = covered.sum(axis=0)
        gain = self.cov_lvl - np.clip(cov_before - self.decay, 0, self.cov_max)
        share = np.where(n_cover > 0, gain / np.maximum(n_cover, 1), 0)
        gains = (self.heatmap * share * covered).sum(axis=(1, 2))
        return gains / (self.increase * np.pi * self.agent_rs**2 / self.len_grid**2)
    
    def add_agents(self, agents):
        self.agents = agents
        self.agent_rs = self.agents[0].r_s
        self.heatmap_pad = np.pad(self.heatmap, int(np.ceil(self.agents[0].r_s / self.len_grid)))

    def get_agent_cost(self, id):
        grid_agent_dist = self.grid_agents_dist()
        for i, a in enumerate(self.agents):
            if a.id == id:
                mask = grid_agent_dist[i] < self.agent_rs
                break
        return -np.mean(self.heatmap[mask]) # By overlapping, each agent can get lower cost. Is this reasonable?

    def get_cost_max(self):
        '''
        Get the maximum value of the heatmap, it could be strict and the cost is always max
        '''
        return np.max(self.heatmap * (self.cov_max - self.cov_lvl))
    
    def get_cost_mean(self,thre):
        # if np.mean(self.heatmap * self.cov_lvl) > thre:
        #     return -np.mean(self.heatmap * self.cov_lvl)
        # else:
        #     return 0
        return -np.mean(self.heatmap * self.cov_lvl)

    def get_reward_mean(self, thre):
        # if np.mean(self.heatmap * self.cov_lvl) > thre:
        #     return 1
        # else:
        #     return 0
        return np.mean(self.heatmap * self.cov_lvl)

    def mean_coverage(self):
        '''
        Heat-weighted mean coverage of the current state: (1/|G|) * sum_g h_g * c_g, over all grids G. Higher is better.
        '''
        return float(np.mean(self.heatmap * self.cov_lvl))

    def cvar_uncovered(self, alpha=0.1):
        '''
        Tail metric of the current state: exact conditional value at risk CVaR_alpha of the empirical distribution of u_g = h_g * (1 - c_g). Lower is better.
        With m = alpha*|G|, k = ceil(m), and u_(i) the i-th largest value: CVaR_alpha = [sum_{i<k} u_(i) + (m - k + 1) * u_(k)] / m.
        When m is an integer, this is the mean of the m largest values.
        alpha: Tail fraction in (0, 1].
        '''
        if not 0 < alpha <= 1:
            raise ValueError(f'alpha must be in (0, 1], got {alpha}')
        u = (self.heatmap * (1 - self.cov_lvl)).ravel()
        m = alpha * u.size
        # The tolerance stops rounding error in m from adding one cell when m is an integer
        k = max(int(np.ceil(m - 1e-9)), 1)
        top = np.partition(u, u.size - k)[u.size - k:]
        # Same as the formula above: the k-th largest value (the minimum of top) keeps only its fractional weight
        return float((top.sum() - (k - m) * top.min()) / m)

    def get_cost_explore(self):
        pos = np.stack([agent.states[0:2] for agent in self.agents], axis=0)
        pos_mean = np.mean(pos, axis=0)
        dist = np.linalg.norm(pos - pos_mean)
        return -np.exp(self.alpha * dist)
    
    # def get_cost_avg(self):
    #     '''
    #     For every grid in the heatmap, reward = - (distance to the cloest agent) * heat of this grid.
    #     But this could be too gentle, leaving some grid not been checked at all.
    #     '''
    #     dists = []
    #     for agent in self.agents:
    #         dists.append(np.sqrt((self.x_coord - agent.states[0])**2 + (self.y_coord - agent.states[1])**2))
    #     dists = np.array(dists)
    #     idx_agent_cloest = np.argmin(dists, axis=0)
    #     cost = np.zeros_like(dists[0, :, :])
    #     # Try to get rid of the double for loop
    #     row, col = np.indices(self.heatmap.shape)  # row indices = column indices^T, 10*10. 
    #     cost = self.heatmap * dists[idx_agent_cloest, row, col]  # dim(dists[idx_agent_cloest]) = 10*10*10*10, dim(dists[idx_agent_cloest, row, col]) = 10*10
    #     return cost
    
    

class GridWorldSepAgents:
    def __init__(self, size_world, len_grid, heatmap, obstacles, decay=0.001, increase=0.05, alpha=-5) -> None:
        '''
        The left-up is (0, 0). Down and right are positive directions for y and x.
        size: 2-D integer array. Size of the grid world.
        len_grid: Edge length of each square grid.
        rate: 2-D array with the same size of heatmap, indicating the changing rate of each grid.
        decay: Decaying rate of coverage level
        increase: Increasing rate of coverage level when been covered by agents. cov_lvl += increase * n_agents_covering.
        '''
        self.size_world = size_world
        self.obstacle = obstacles
        self.heatmap = heatmap
        self.cov_lvl = np.zeros_like(self.heatmap) # Coverage level, naturally decay. Increase when a grid been checked.
        self.heatmap_pad = None
        self.agents = []
        self.env_state = None
        self.cov_max = 1
        self.heat_max = 1
        self.decay = decay
        self.increase = increase
        self.len_grid = len_grid
        self.agent_rs = None
        self.alpha = alpha
        self.x_coord = 0.5 * len_grid + np.repeat(np.arange(size_world[1])[None, :] * len_grid, size_world[0], axis=0)
        self.y_coord = 0.5 * len_grid + np.repeat(np.arange(size_world[0])[:, None] * len_grid, size_world[1], axis=1)
        

    def update_neighbors(self, dist, r_c):
        self.neighbors = np.where(dist <= r_c)[0]



if __name__=='__main__':
    world = GridWorld((10, 10), 1, None)
    class Agent(object):
        def __init__(self, init_state) -> None:
            self.state = init_state
            self.r_s = 2.0
    
    agents = [Agent(np.array([0., 0.]))]

    world.add_agents(agents)
    for _ in range(10):
        print(world.heatmap)
        world.update_heatmap()
        world.agents[0].state += 1.0
