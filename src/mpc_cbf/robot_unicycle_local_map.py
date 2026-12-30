import numpy as np
import casadi
import copy
import matplotlib
import torch
from torch.distributions import Categorical
matplotlib.use('tkagg')
import matplotlib.pyplot as plt
import hypers
from mpc_cbf.plan_dubins import plan_dubins_path
# from visualization import simulate
from utils import dm_to_array, normalize_pos
from networks.gcn import GraphConvNet

class MPC_CBF_Map_Unicycle:
    def __init__(self, id, dt ,N, v_lim, omega_lim,  
                 Q, R, flag_cbf, init_state, world_size, 
                 increase = 0.05, decay = 0.001, obstacles= None,  obs_diam = 3, len_grid = 1.,
                 r_d = 0.5, r_c=2.0, r_s=5, r_w=6, alpha=0.005, dev='cuda', share_waypoints=False):
        '''
        Inputs:
        dt: Scalar, computing period of the MPC solver.
        N: Time horizen of the MPC solver.
        Q: np array with size (3,), containing the diagnal elements of the PSD matrix which is used to penalize the states in the quadratic MPC cost.
        R: np array with size (3,) vector, penalize inputs in the MPC cost.
        v_lim: Scalar. Maximum velocity input.
        omega_lim: Scalar. Maximum angular velocity input.
        flag_cbf: Bool. Flag to enable obstacle avoidance
        init_state: np array. [init_x, init_y, init_omega]
        r_d: Scalar. Radius of danger, i.e., collision radius.
        r_c: Scalar. Communication radius.
        r_s: Integer for square shape sensing regions. Sensing radius. Grids whose center locates in this range is considered as been "checked" by the robot. Heat of that grid is set to 0.
        r_w: Scalar. Waypoint radius. The next waypoint is chosen among grids whose center locates in this range.
        alpha: Positive scalar for class-K function.
        share_waypoints: Bool. If True, the agent sends its current waypoint to its neighbors with its maps, and build_observation
            adds an 8th channel with the waypoints received from neighbors. False keeps the 7-channel observation.
        '''
        self.id = id # 0 ~ N-1
        self.dt = dt # Period
        self.N = N  # Horizon Length 
        self.Q_x = Q[0]
        self.Q_y = Q[1]
        self.Q_theta = Q[2]
        self.R_v = R[0]
        self.R_omega = R[1]
        self.n_states = 0
        self.n_controls = 0
        self.states = init_state
        self.increase = increase
        self.decay = decay
        self.size_world = world_size
        self.len_grid = len_grid
        self.heatmap = np.ones(world_size)
        self.heatmap_received = []
        self.cov_max = 1
        self.cov_lvl = np.zeros_like(self.heatmap)
        self.cov_lvl_received = []
        self.x_coord = 0.5 * len_grid + np.repeat(np.arange(world_size[1])[None, :] * len_grid, world_size[0], axis=0)
        self.y_coord = 0.5 * len_grid + np.repeat(np.arange(world_size[0])[:, None] * len_grid, world_size[1], axis=1)
        # print()

        self.v_lim = v_lim
        self.omega_lim = omega_lim

        # Initialized in mpc_setup
        self.solver = None
        self.f = None

        self.r_d = r_d
        self.r_c = r_c
        self.r_s = r_s
        self.r_w = r_w
        self.obs_diam = obs_diam
        self.flag_cbf = flag_cbf # Bool flag to enable obstacle avoidance
        self.alpha= alpha # Parameter for scalar class-K function, must be positive
        self.obstacles = obstacles
        self.neighbors = None
        self.local_embed = None
        self.dev = dev
        self.share_waypoints = share_waypoints
        self.waypoint = None # Current waypoint (x, y), set by set_waypoint when a decision starts
        self.waypoints_received = {} # Sender id -> waypoint, filled by neighbors during share_local_maps
        self.neighbor_waypoints = {} # Waypoints received at the last communication round, used by build_observation
        # Setup with initialization params
        self.setup()

    def get_local_cov(self):
        return self.cov_lvl
    
    def send_message(self, agents):
        '''
        Share local cov_lvl and heatmap with neighbors.
        agents: List of all agents in the world.
        '''
        if self.neighbors is None:
            return
        for i in self.neighbors:
            agents[i].cov_lvl_received.append(self.cov_lvl.copy())
            agents[i].heatmap_received.append(self.heatmap.copy())

    def update_heatmap_cov(self):
        '''
        Update heatmap and cov_lvl with received messages from neighbors.
        '''
        self.heatmap = np.min(self.heatmap_received, axis=0)
        self.cov_lvl = np.max(self.cov_lvl_received, axis=0)
        self.heatmap_received = []
        self.cov_lvl_received = []
        # Only waypoints of current neighbors are kept: a waypoint received in an earlier round is dropped once its sender is out of range
        self.neighbor_waypoints = self.waypoints_received
        self.waypoints_received = {}

    def grid_agents_dist(self):
        dx = self.x_coord - self.states[0]
        dy = self.y_coord - self.states[1]
        return np.sqrt(dx**2 + dy**2)

    def update_local_cov(self):
        grid_agent_dist = self.grid_agents_dist()
        self.cov_lvl[grid_agent_dist < self.r_s] += self.increase
        self.cov_lvl -= self.decay
        self.cov_lvl[self.cov_lvl < 0] = 0
        self.cov_lvl[self.cov_lvl > self.cov_max] = self.cov_max
        # plt.imshow(self.cov_lvl)
        # plt.title(f"Local {self.id}")
        # plt.show()

    def share_local_maps(self, agents):
        '''
        Share local cov_lvl and heatmap with neighbors.
        agents: List of all agents in the world.
        '''
        if self.neighbors is None:
            return
        for i in self.neighbors:
            agents[i].cov_lvl_received.append(self.cov_lvl.copy())
            agents[i].heatmap_received.append(self.heatmap.copy())
            if self.share_waypoints and self.waypoint is not None and agents[i].id != self.id:
                agents[i].waypoints_received[self.id] = np.array(self.waypoint, dtype=float).copy()

    def set_waypoint(self, goal):
        '''
        Record the waypoint of the decision that just started. It is sent to neighbors at the next communication round.
        goal: Array (x, y) of the waypoint.
        '''
        self.waypoint = np.array(goal, dtype=float).copy()

    def update_local_heatmap(self, obs):
        '''
        Overwrite the local heatmap with the observed heat of grids inside the sensing radius.
        obs: Array with the same size of the world. Only entries inside the sensing radius are used.
        '''
        mask = self.grid_agents_dist() < self.r_s # Mask by sensing range rather than obs > 0, so zero-heat grids are also observed
        self.heatmap[mask] = obs[mask]

    def sensed_obstacle_cells(self):
        '''
        Grids inside the safety circle (same radius as the CBF) of obstacles whose safety circle meets the sensing disc.
        Only locally sensed obstacles are used. Returns a bool array with the size of the world.
        '''
        cells = np.zeros(self.size_world, dtype=bool)
        if self.obstacles is None:
            return cells
        safety = self.r_d / 2 + self.obs_diam / 2
        for ox, oy, _ in self.obstacles:
            if np.hypot(ox - self.states[0], oy - self.states[1]) < self.r_s + safety:
                cells |= np.hypot(self.x_coord - ox, self.y_coord - oy) < safety
        return cells

    def valid_waypoints(self):
        '''
        Grids that can be chosen as the next waypoint: inside the waypoint radius r_w and not inside a sensed obstacle.
        Only obstacles within the sensing radius are known, so grids beyond r_s may still lie inside an unsensed obstacle (see waypoint_blocked).
        Returns a flat bool array in row-major order (same indexing as utils.action2waypoints).
        '''
        in_range = self.grid_agents_dist() < self.r_w
        valid = in_range & ~self.sensed_obstacle_cells()
        if not valid.any(): # Fallback: ignore obstacles rather than having no valid waypoint
            valid = in_range
        return valid.flatten()

    def waypoint_blocked(self, goal):
        '''
        True if the waypoint (a grid center) lies inside a sensed obstacle, i.e. valid_waypoints() would now exclude it.
        Used to drop a waypoint once the obstacle around it is sensed.
        '''
        col, row = int(goal[0] // self.len_grid), int(goal[1] // self.len_grid)
        return bool(self.sensed_obstacle_cells()[row, col])

    def build_observation(self, agents):
        '''
        Input of the decision network, built from local and communicated information only. Returns a (1, 7, height, width) tensor:
        heatmap, cov_lvl, own position, cos(heading), sin(heading), sensed obstacles, neighbors' positions.
        Positions are Gaussians exp(-d^2/r_s^2) of the distance, which stay in [0, 1] for any map size.
        If share_waypoints, an 8th channel is appended: sum over neighbors j of exp(-||x_g - w_j||^2 / r_s^2), with w_j the waypoint
        received from neighbor j. Width r_s, because an agent at w_j senses the disc of radius r_s around it.
        '''
        own = np.exp(-self.grid_agents_dist()**2 / self.r_s**2)
        neighbors = np.zeros(self.size_world)
        for j in (self.neighbors if self.neighbors is not None else []):
            if agents[j].id != self.id:
                neighbors += np.exp(-agents[j].grid_agents_dist()**2 / self.r_s**2)
        obs = np.stack([self.heatmap, self.cov_lvl, own,
                        np.full(self.size_world, np.cos(self.states[2])), np.full(self.size_world, np.sin(self.states[2])),
                        self.sensed_obstacle_cells().astype(float), neighbors])
        if self.share_waypoints:
            waypoints = np.zeros(self.size_world)
            for w in self.neighbor_waypoints.values():
                waypoints += np.exp(-((self.x_coord - w[0])**2 + (self.y_coord - w[1])**2) / self.r_s**2)
            obs = np.concatenate([obs, waypoints[None]])
        return torch.tensor(obs, dtype=torch.float32, device=self.dev).unsqueeze(0)

    def get_discount_cost(self, costs):
        discounts = torch.tensor([hypers.discount**(i+1) for i in range(len(costs))])
        return torch.sum(costs * discounts)

    def update_neighbors(self, dist):
        self.neighbors = np.where(dist <= self.r_c)[0]

    # def set_decision_NN(self, dim_observe, size_world):
    #     self.decisionNN = GraphConvNet(hypers.n_embed_channel, size_kernal=3, dim_observe=dim_observe, size_world=size_world, n_rel=hypers.n_rel)

    def embed_local(self, observe, size_world, len_grid):
        observe = observe.to(self.dev)
        pos = normalize_pos(self.states, size_world, len_grid)
        self.local_embed = self.decisionNN.embed_observe(observe, torch.tensor(pos, dtype=torch.float32, device=self.dev).view(1, -1))

    def generate_waypoints(self):
        '''
        Generate waypoints given local heatmap and cov_lvl
        '''
        heatmap = torch.tensor(self.heatmap, dtype=torch.float32, device=self.dev).view(-1, 1, self.size_world[0], self.size_world[1])
        cov_lvl = torch.tensor(self.cov_lvl, dtype=torch.float32, device=self.dev).view(-1, 1, self.size_world[0], self.size_world[1])
        pos = normalize_pos(self.states, self.size_world, self.len_grid)
        logits, val = self.decisionNN(heatmap, cov_lvl, torch.tensor(pos, dtype=torch.float32, device=self.dev).view(1, -1))

        return logits, val

    def generate_waypoints_centralized(self, heatmap, cov_lvl):
        '''
        Generate waypoints given local observation and neighbors' embeded information
        observe: (1, dim_map, dim_map)
        neighbors_observe: (n_neighbors, dim_embed)
        '''
        # observe, neighbors_observe = torch.tensor(observe, dtype=torch.float32, device=self.dev), neighbors_observe.to(self.dev)
        heatmap = torch.tensor(heatmap, dtype=torch.float32, device=self.dev).view(-1, 1, self.size_world[0], self.size_world[1])
        cov_lvl = torch.tensor(cov_lvl, dtype=torch.float32, device=self.dev).view(-1, 1, self.size_world[0], self.size_world[1])
        prob = self.decisionNN(heatmap, cov_lvl, torch.tensor(self.states, dtype=torch.float32, device=self.dev).view(1, -1))
        # actions = torch.multinomial(prob, 1).cpu().numpy() # Sample one destination for current time step
        # log_prob = torch.log(prob)
        print(torch.argmax(prob))
        dist = Categorical(prob)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        return action.cpu().numpy(), log_prob

    ## Utilies used in MPC optimization
    # CBF Implementation
    def h_obs(self, state, obstacle, r):
            ox, oy, _ = obstacle
            return ((ox - state[0])**2 + (oy - state[1])**2 - r**2)


    def shift_timestep(self, h, time, state, control):
        '''
        Propagate the plant one step by applying the first MPC control.
        state: Current state, shape (n_states, 1). Not the predicted trajectory, or every column is stepped.
        control: MPC control sequence, shape (n_controls, N).
        '''
        # delta_state = self.f(state, control[:, 0])
        # next_state = casadi.DM.full(state + h * delta_state)
        # next_time = time + h
        # next_control = casadi.horzcat(control[:, 1:],
        #                             casadi.reshape(control[:, -1], -1, 1))
        # return next_time, next_state, next_control
        delta_state = self.f(state, control[:, 0])
        next_state = dm_to_array(state + h * delta_state)
        next_state[0:2][next_state[0:2, :] < 0] = 1e-7
        next_state = casadi.DM(next_state)
        next_state = casadi.DM.full(next_state)
        next_time = time + h
        next_control = casadi.horzcat(control[:, 1:],
                                    casadi.reshape(control[:, -1], -1, 1))
        return next_time, next_state, next_control

    def update_param(self, x0, ref, k, N):
        p = casadi.vertcat(x0)
        for l in range(N):
            if k+l < ref.shape[0]:
                ref_state = ref[k+l, :]
            else:
                ref_state = ref[-1, :]
            xt = casadi.DM([ref_state[0], ref_state[1], ref_state[2]])
            p = casadi.vertcat(p, xt)
        return p
    
    def setup(self):
        x = casadi.SX.sym('x')
        y = casadi.SX.sym('y')
        theta = casadi.SX.sym('theta')
        states = casadi.vertcat(x, y, theta)
        self.n_states = states.numel()

        v = casadi.SX.sym('v')
        omega = casadi.SX.sym('omega')
        controls = casadi.vertcat(v, omega)
        self.n_controls = controls.numel()

        X = casadi.SX.sym('X', self.n_states, self.N + 1)
        U = casadi.SX.sym('U', self.n_controls, self.N)
        P = casadi.SX.sym('P', (self.N + 1) * self.n_states)
        Q = casadi.diagcat(self.Q_x, self.Q_y, self.Q_theta)
        R = casadi.diagcat(self.R_v, self.R_omega)

        rhs = casadi.vertcat(v * casadi.cos(theta), v * casadi.sin(theta), omega)
        self.f = casadi.Function('f', [states, controls], [rhs])

        cost = 0
        g = X[:, 0] - P[:self.n_states]

        for k in range(self.N):
            state = X[:, k]
            control = U[:, k]
            cost = cost + (state - P[(k+1)*self.n_states:(k+2)*self.n_states]).T @ Q @ (state - P[(k+1)*self.n_states:(k+2)*self.n_states]) + \
                    control.T @ R @ control
            next_state = X[:, k + 1]
            k_1 = self.f(state, control)
            k_2 = self.f(state + self.dt/2 * k_1, control)
            k_3 = self.f(state + self.dt/2 * k_2, control)
            k_4 = self.f(state + self.dt * k_3, control)
            predicted_state = state + self.dt/6 * (k_1 + 2 * k_2 + 2 * k_3 + k_4)
            g = casadi.vertcat(g, next_state - predicted_state)
        
        if self.flag_cbf:
            for k in range(self.N):
                state = X[:, k]
                next_state = X[:, k+1]
                for obs in self.obstacles:    
                    h = self.h_obs(state, obs, (self.r_d / 2 + self.obs_diam / 2))
                    h_next = self.h_obs(next_state, obs, (self.r_d / 2 + self.obs_diam / 2))
                    g = casadi.vertcat(g,-(h_next-h + self.alpha*h))

        opt_variables = casadi.vertcat(X.reshape((-1, 1)), U.reshape((-1, 1)))

        nlp_prob = {
            'f': cost,
            'x': opt_variables,
            'g': g,
            'p': P
        }

        opts = {
            'ipopt': {
                'sb': 'yes',
                'max_iter': 200,
                'print_level': 0,
                # Loose tolerances: the solution only needs to track a reference path, not reach 1e-8 optimality
                'tol': 1e-4,
                'acceptable_tol': 1e-3,
                'acceptable_iter': 5,
                'acceptable_obj_change_tol': 1e-4
            },
            'print_time': 0,
        }
        self.solver = casadi.nlpsol('solver', 'ipopt', nlp_prob, opts)


    def solve(self, X0, u0,  ref, idx, ub, lb):   

        lbx = casadi.DM.zeros((self.n_states * (self.N + 1) + self.n_controls * self.N, 1))
        ubx = casadi.DM.zeros((self.n_states * (self.N + 1) + self.n_controls * self.N, 1))

        lbx[0:self.n_states * (self.N + 1):self.n_states] = lb[0]
        lbx[1:self.n_states * (self.N + 1):self.n_states] = lb[1]
        lbx[2:self.n_states * (self.N + 1):self.n_states] = lb[2]

        ubx[0:self.n_states * (self.N + 1):self.n_states] = ub[0]
        ubx[1:self.n_states * (self.N + 1):self.n_states] = ub[1]
        ubx[2:self.n_states * (self.N + 1):self.n_states] = ub[2]

        lbx[self.n_states * (self.N + 1):self.n_states * (self.N + 1) + self.n_controls * self.N:self.n_controls] = self.v_lim[0]
        ubx[self.n_states * (self.N + 1):self.n_states * (self.N + 1) + self.n_controls * self.N:self.n_controls] = self.v_lim[1]
        lbx[self.n_states * (self.N + 1) + 1:self.n_states * (self.N + 1) + self.n_controls *self.N:self.n_controls] = self.omega_lim[0]
        ubx[self.n_states * (self.N + 1) + 1:self.n_states * (self.N + 1) + self.n_controls * self.N:self.n_controls] = self.omega_lim[1]
        
        if self.flag_cbf:
            lbg = casadi.DM.zeros((self.n_states * (self.N + 1) + len(self.obstacles)*(self.N), 1))
            ubg = casadi.DM.zeros((self.n_states * (self.N + 1) + len(self.obstacles)*(self.N), 1))

            lbg[self.n_states * (self.N + 1):] = -casadi.inf
            ubg[self.n_states * (self.N + 1):] = 0

            # Only enforce the CBF for obstacles within the sensing radius. Rows are ordered as [horizon step k][obstacle j], see setup()
            pos = np.array(X0[0:2, 0]).flatten()
            obs_xy = np.array([obs[0:2] for obs in self.obstacles])
            dist_edge = np.linalg.norm(obs_xy - pos, axis=1) - self.obs_diam / 2
            unsensed = np.where(dist_edge > self.r_s)[0]
            for k in range(self.N):
                for j in unsensed:
                    ubg[self.n_states * (self.N + 1) + k * len(self.obstacles) + j] = casadi.inf
        else:
            lbg = casadi.DM.zeros((self.n_states * (self.N+1)))
            ubg = -casadi.DM.zeros((self.n_states * (self.N+1)))

        args = {
            'lbg': lbg,
            'ubg': ubg,
            'lbx': lbx,
            'ubx': ubx
        }
        args['p'] = self.update_param(X0[:,0], ref, idx, self.N)
        args['x0'] = casadi.vertcat(casadi.reshape(X0, self.n_states * (self.N + 1), 1),
                                        casadi.reshape(u0, self.n_controls * self.N, 1))

        sol = self.solver(x0=args['x0'], lbx=args['lbx'], ubx=args['ubx'],
                        lbg=args['lbg'], ubg=args['ubg'], p=args['p'])

        u = casadi.reshape(sol['x'][self.n_states * (self.N + 1):], self.n_controls, self.N)
        X = casadi.reshape(sol['x'][:self.n_states * (self.N + 1)], self.n_states, self.N + 1)
        return u, X 


# def main(args=None):
#     Q_x = 10
#     Q_y = 10
#     Q_theta = 10
#     R_v = 0.5
#     R_omega = 0.005

#     dt = 0.1
#     N = 20
#     idx = 0
#     t0 = 0

#     x_0 = 0
#     y_0 = 0
#     theta_0 = 0

#     x_goal = 6
#     y_goal = 3
#     theta_goal = np.pi/2

#     r = 1 
#     v = 1
#     path_x, path_y, path_yaw, _, _ = plan_dubins_path(x_0, y_0, theta_0, x_goal, y_goal, theta_goal, r, step_size=v*dt)

#     ref_states = np.array([path_x, path_y, path_yaw]).T

#     v_lim = [-1, 1]
#     omega_lim = [-casadi.pi/4, casadi.pi/4]
#     Q = [Q_x, Q_y, Q_theta]
#     R = [R_v, R_omega]
#     obs_list = [(4,0), (8,5), (6,9), (2, -4), (8,-5), (6,-9), (5, -6)]

#     mpc_cbf = MPC_CBF_Unicycle(dt,N, v_lim, omega_lim, Q, R, obstacles= obs_list, flag_cbf=True)
#     state_0 = casadi.DM([x_0, y_0, theta_0])
#     u0 = casadi.DM.zeros((mpc_cbf.n_controls, N))
#     X0 = casadi.repmat(state_0, 1, N + 1)
#     cat_states = dm_to_array(X0)
#     cat_controls = dm_to_array(u0[:, 0])

#     x_arr = [x_0]
#     y_arr = [y_0]
#     for i in range(len(ref_states)):    
#         u, X_pred = mpc_cbf.solve(X0, u0, ref_states, i)

#         cat_states = np.dstack((cat_states, dm_to_array(X_pred)))
#         cat_controls = np.dstack((cat_controls, dm_to_array(u[:, 0])))
        
#         t0, X0, u0 = mpc_cbf.shift_timestep(dt, t0, X_pred, u)
        
#         x_arr.append(X0[0,1])
#         y_arr.append(X0[1,1])
#         idx += 1
    
#     num_frames = len(ref_states)
#     simulate(ref_states, cat_states, cat_controls, num_frames, dt, N,
#          np.array([x_0, y_0, theta_0, x_goal, y_goal, theta_goal]), save=False)


# if __name__ == '__main__':
#     main()