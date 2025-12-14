import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from models.networks.networks import Actor
from models.buffers.buffer import ReplayBuffer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

class SoftQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(SoftQNetwork, self).__init__()
        if isinstance(state_dim, tuple):
            state_dim = state_dim[0]
        self.fc1 = nn.Linear(state_dim + action_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 1)
        
    def forward(self, state, action):
        x = torch.cat([state, action], 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class SACPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(SACPolicy, self).__init__()
        if isinstance(state_dim, tuple):
            state_dim = state_dim[0]
        self.fc1 = nn.Linear(state_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        
        self.mean = nn.Linear(64, action_dim)
        self.log_std = nn.Linear(64, action_dim)
        
        self.max_action = max_action
        self.action_dim = action_dim
        
    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        
        mean = self.mean(x)
        log_std = self.log_std(x)
        log_std = torch.clamp(log_std, -20, 2)
        std = torch.exp(log_std)
        
        return mean, std
    
    def sample(self, state):
        mean, std = self.forward(state)
        normal = torch.distributions.Normal(mean, std)
        
        # Reparameterization trick
        x_t = normal.rsample()
        action = torch.tanh(x_t)
        
        # Calculate log probability
        log_prob = normal.log_prob(x_t)
        
        # Apply correction for tanh squashing
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        
        return action * self.max_action, log_prob

class SAC:
    def __init__(self, state_dim, action_dim, max_action, 
                 lr_actor=0.0003, lr_critic=0.0003, lr_alpha=0.0003,
                 gamma=0.99, tau=0.005, alpha=0.2, auto_entropy_tuning=True,
                 max_size=1000000, batch_size=256):
        
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.batch_size = batch_size
        self.auto_entropy_tuning = auto_entropy_tuning
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Initialize critic networks
        self.critic1 = SoftQNetwork(state_dim, action_dim).to(device)
        self.critic2 = SoftQNetwork(state_dim, action_dim).to(device)
        self.critic1_target = SoftQNetwork(state_dim, action_dim).to(device)
        self.critic2_target = SoftQNetwork(state_dim, action_dim).to(device)
        
        # Copy parameters
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        
        # Initialize actor
        self.actor = SACPolicy(state_dim, action_dim, max_action).to(device)
        
        # Initialize optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic1_optimizer = optim.Adam(self.critic1.parameters(), lr=lr_critic)
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), lr=lr_critic)
        
        # Initialize replay buffer
        self.memory = ReplayBuffer(max_size, state_dim, action_dim)
        
        # Automatic entropy tuning
        if auto_entropy_tuning:
            self.target_entropy = -torch.prod(torch.Tensor([action_dim]).to(device)).item()
            self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=lr_alpha)
    
    def choose_action(self, state, evaluate=False):
        # Ensure state is properly formatted
        if len(state.shape) == 1:
            state = state.reshape(1, -1)
            
        state = torch.FloatTensor(state).to(device)
        
        action = None
        if evaluate:
            # For evaluation, use the mean action
            with torch.no_grad():
                mean, _ = self.actor(state)
                action = torch.tanh(mean).cpu().data.numpy().flatten()
        else:
            # For training, sample from the policy
            with torch.no_grad():
                action, _ = self.actor.sample(state)
                action = action.cpu().data.numpy().flatten()
        
        # Rescale action from [-1, 1] to [0, 1] for the environment
        rescaled_action = (action + 1) / 2.0
        
        return rescaled_action * self.actor.max_action
    
    def remember(self, state, action, reward, next_state, done):
        # Handle different reward formats
        # if isinstance(reward, list) or isinstance(reward, np.ndarray):
        #     reward = reward[0]  # Extract scalar from list if needed
        
        # Now store the scalar reward
        self.memory.store_transition(state, action, reward, next_state, done)
    
    def learn(self):
        if self.memory.mem_cntr < self.batch_size:
            return
        
        # Sample from replay buffer
        states, actions, rewards, next_states, dones = self.memory.sample_buffer(self.batch_size)
        
        states = torch.FloatTensor(states).to(device)
        actions = torch.FloatTensor(actions).to(device)
        rewards = torch.FloatTensor(rewards).reshape(-1, 1).to(device)
        next_states = torch.FloatTensor(next_states).to(device)
        dones = torch.FloatTensor(dones).reshape(-1, 1).to(device)
        
        with torch.no_grad():
            # Sample next action and its log probability
            next_actions, next_log_probs = self.actor.sample(next_states)
            
            # Compute target Q values
            q1_next = self.critic1_target(next_states, next_actions)
            q2_next = self.critic2_target(next_states, next_actions)
            q_next = torch.min(q1_next, q2_next) - self.alpha * next_log_probs
            q_target = rewards + (1 - dones) * self.gamma * q_next
        
        # Compute current Q values
        q1 = self.critic1(states, actions)
        q2 = self.critic2(states, actions)
        
        # Compute critic loss
        critic1_loss = F.mse_loss(q1, q_target)
        critic2_loss = F.mse_loss(q2, q_target)
        
        # Update critics
        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()
        
        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()
        
        # Compute actor loss
        actions_new, log_probs = self.actor.sample(states)
        q1_new = self.critic1(states, actions_new)
        q2_new = self.critic2(states, actions_new)
        q_new = torch.min(q1_new, q2_new)
        
        actor_loss = (self.alpha * log_probs - q_new).mean()
        
        # Update actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Update alpha if automatic entropy tuning is enabled
        if self.auto_entropy_tuning:
            alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
            
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            
            self.alpha = self.log_alpha.exp()
        
        # Soft update of target networks
        for param, target_param in zip(self.critic1.parameters(), self.critic1_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            
        for param, target_param in zip(self.critic2.parameters(), self.critic2_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)