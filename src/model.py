import numpy as np
import torch

class GridWorldSepAgents:
    def __init__(self, size_world, len_grid, heatmap, obstacles, decay=0.001, increase=0.05, alpha=-5) -> None:
        '''
        This class capsulates boththe grid world and data for agents to enable batch processing.
        The left-up is (0, 0). Down and right are positive directions for y and x.
        params:
        size_world: 2-D integer array. Size of the grid world.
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
        

    def update_neighbors(self, dist, r_c):
        self.neighbors = np.where(dist <= r_c)[0]
