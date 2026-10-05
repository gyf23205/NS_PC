import torch
import torch.nn as nn
import torch.nn.functional as F


class ACNetCentralized(nn.Module):
    def __init__(self, size_world, n_agents):
        super().__init__()
        self.size_world = size_world
        self.n_agents = n_agents
        self.dim_map = size_world[0] * size_world[1]
        self.conv = nn.Conv2d(2, 1, 3)
        # self.pool = nn.MaxPool2d(3)
        h_out = size_world[0] - 2
        w_out = size_world[1] - 2
        self.pos_embed = nn.Linear(2 * n_agents, 256)
        self.linear1 = nn.Linear(256+h_out*w_out, 1024)
        # self.pos_linear1 = nn.Linear(3, 128)
        # self.pos_linear2 = nn.Linear(128, 256)
        self.actor = nn.Sequential(nn.Linear(1024, 256),
                                   nn.Linear(256, self.dim_map * n_agents))
        self.critic = nn.Sequential(nn.Linear(1024, 256),
                                   nn.Linear(256, 1))

    def forward(self, heatmap, cov_lvl, pos):
        maps = torch.cat([heatmap, cov_lvl], dim=1)  # (batch, channel, height, width)
        batch_size = maps.size(0)
        maps = self.conv(maps)
        # maps = self.pool(maps)
        x = self.pos_embed(pos)
        x = F.leaky_relu(x) # (batch, n_agents, 256)
        x = torch.cat([x.view(batch_size, -1), maps.view(batch_size, -1)], dim=-1)
        x = self.linear1(x)
        x = F.leaky_relu(x)
        # x = torch.cat([x, pos], dim=-1)
        logits = self.actor(x).view(batch_size, self.n_agents, self.size_world[0]*self.size_world[1])
        value = torch.squeeze(self.critic(x))
        # probs = F.softmax(logits, dim=1)
        return logits, value
    
    def embed_observe(self, nothing):
        return
    

class ACNetDistributed(nn.Module):
    def __init__(self, size_world, n_agents):
        super().__init__()
        self.size_world = size_world
        self.n_agents = n_agents
        self.dim_map = size_world[0] * size_world[1]
        self.conv = nn.Conv2d(2, 1, 3)
        # self.pool = nn.MaxPool2d(3)
        h_out = size_world[0] - 2
        w_out = size_world[1] - 2
        self.pos_embed = nn.Linear(3, 128) # Only taking agent's own position
        self.linear1 = nn.Linear(128+h_out*w_out, 1024)
        # self.pos_linear1 = nn.Linear(3, 128)
        # self.pos_linear2 = nn.Linear(128, 256)
        self.actor = nn.Sequential(nn.Linear(1024, 256),
                                   nn.Linear(256, self.dim_map))
        self.critic = nn.Sequential(nn.Linear(1024, 256),
                                   nn.Linear(256, 1))

    def forward(self, heatmap, cov_lvl, pos):
        maps = torch.cat([heatmap, cov_lvl], dim=1)  # (batch, channel, height, width)
        batch_size = maps.size(0)
        maps = self.conv(maps)
        # maps = self.pool(maps)
        x = self.pos_embed(pos)
        x = F.leaky_relu(x) # (batch, n_agents, 256)
        x = torch.cat([x.view(batch_size, -1), maps.view(batch_size, -1)], dim=-1)
        x = self.linear1(x)
        x = F.leaky_relu(x)
        # x = torch.cat([x, pos], dim=-1)
        logits = self.actor(x).view(batch_size, self.size_world[0]*self.size_world[1])
        value = torch.squeeze(self.critic(x))
        # probs = F.softmax(logits, dim=1)
        return logits, value
    
    def embed_observe(self, nothing):
        return


class FCNActorCritic(nn.Module):
    '''
    Fully convolutional actor-critic. The weights do not depend on the map size, so a network trained on one map size runs on another.
    Input: (batch, in_channels, height, width). Channel self_channel must be the agent's own position map, used to pool agent-local features for the critic.
    Output: logits (batch, height*width), one per cell in row-major order (same indexing as utils.action2waypoints), and value (batch,).
    '''
    def __init__(self, in_channels=7, n_hidden=32, dilations=(1, 2, 4, 8), self_channel=2):
        super().__init__()
        self.self_channel = self_channel
        self.conv_in = nn.Conv2d(in_channels, n_hidden, 3, padding=1)
        # Dilated convolutions keep the map size. Receptive field: 3 + 2 * sum(dilations) = 33 cells
        self.dilated = nn.ModuleList([nn.Conv2d(n_hidden, n_hidden, 3, padding=d, dilation=d) for d in dilations])
        self.context = nn.Linear(n_hidden, n_hidden) # Global context, added to every cell
        self.actor = nn.Conv2d(n_hidden, 1, 1)
        self.critic = nn.Sequential(nn.Linear(2 * n_hidden, 64), nn.LeakyReLU(), nn.Linear(64, 1))

    def forward(self, x):
        f = F.leaky_relu(self.conv_in(x))
        for conv in self.dilated:
            f = f + F.leaky_relu(conv(f))
        f = f + self.context(f.mean(dim=(2, 3)))[:, :, None, None]
        logits = self.actor(f).flatten(1)
        # Critic: global average pool and a pool weighted by the agent's own position map
        w = x[:, self.self_channel:self.self_channel + 1]
        pooled_agent = (f * w).sum(dim=(2, 3)) / (w.sum(dim=(2, 3)) + 1e-6)
        value = self.critic(torch.cat([f.mean(dim=(2, 3)), pooled_agent], dim=-1)).squeeze(-1)
        return logits, value
