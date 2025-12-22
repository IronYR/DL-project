import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp
import numpy as np
import gym
import math

# For stable multiprocessing
if mp.get_start_method(allow_none=True) is None:
    mp.set_start_method('spawn')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def normalized_columns_initializer(weights, std=1.0):
    out = torch.randn(weights.size())
    out *= std / torch.sqrt(out.pow(2).sum(1, keepdim=True))
    return out

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        weight_shape = list(m.weight.data.size())
        fan_in = np.prod(weight_shape[1:4])
        fan_out = np.prod(weight_shape[2:4]) * weight_shape[0]
        w_bound = np.sqrt(6. / (fan_in + fan_out))
        m.weight.data.uniform_(-w_bound, w_bound)
        m.bias.data.fill_(0)
    elif classname.find('Linear') != -1:
        weight_shape = list(m.weight.data.size())
        fan_in = weight_shape[1]
        fan_out = weight_shape[0]
        w_bound = np.sqrt(6. / (fan_in + fan_out))
        m.weight.data.uniform_(-w_bound, w_bound)
        m.bias.data.fill_(0)

class ActorCritic(torch.nn.Module):
    def __init__(self, num_inputs, action_space, hidden_size=256):
        super(ActorCritic, self).__init__()
        self.hidden_size = hidden_size
        
        # Fully connected layers
        self.fc1 = nn.Linear(num_inputs, self.hidden_size * 2)
        self.fc2 = nn.Linear(self.hidden_size * 2, self.hidden_size)

        # LSTM for memory
        self.lstm = nn.LSTMCell(self.hidden_size, self.hidden_size)

        # Output dimensions
        num_outputs = action_space

        # Critic network
        self.critic_linear1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.critic_linear2 = nn.Linear(self.hidden_size, 1)

        # Actor network
        self.actor_mu = nn.Linear(self.hidden_size, num_outputs)
        self.actor_sigma = nn.Linear(self.hidden_size, num_outputs)

        # Initialize weights
        nn.init.kaiming_uniform_(self.fc1.weight, a=0.25, mode="fan_in", nonlinearity="leaky_relu")
        nn.init.kaiming_uniform_(self.fc2.weight, a=0.25, mode="fan_out", nonlinearity="leaky_relu")
        nn.init.kaiming_uniform_(self.critic_linear1.weight, a=0.25, mode="fan_out", nonlinearity="leaky_relu")
        nn.init.orthogonal_(self.actor_mu.weight, gain=nn.init.calculate_gain("tanh"))
        nn.init.orthogonal_(self.actor_sigma.weight, gain=0.5)
        nn.init.xavier_uniform_(self.critic_linear2.weight)

        self.train()
    def forward(self, inputs, hx=None):
        x = F.elu(self.fc1(inputs))
        x = F.elu(self.fc2(x))

        if hx is not None:
            hx, cx = self.lstm(x, hx)
            x = hx  # Use LSTM hidden state as output

        # Compute critic and actor values
        value = self.critic_linear1(x)
        value = self.critic_linear2(value)

        mu = torch.tanh(self.actor_mu(x))
        sigma = F.softplus(self.actor_sigma(x)) + 1e-5  # Ensure non-negative std dev

        return value, mu, sigma

    def choose_action(self, state, device, evaluate=False):
        state = torch.from_numpy(state).float().unsqueeze(0).to(device)
        with torch.no_grad():
            value, mu, sigma = self.forward(state)

        if evaluate:
            return mu.cpu().numpy()[0]
        else:
            dist = torch.distributions.Normal(mu, sigma)
            action = dist.sample()
            return action.cpu().numpy()[0]

class SharedAdam(torch.optim.Adam):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.99), eps=1e-8,
                 weight_decay=0):
        super(SharedAdam, self).__init__(params, lr=lr, betas=betas, eps=eps,
                                       weight_decay=weight_decay)
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                state['step'] = torch.zeros(1)
                state['exp_avg'] = torch.zeros_like(p.data)
                state['exp_avg_sq'] = torch.zeros_like(p.data)

                state['step'].share_memory_()
                state['exp_avg'].share_memory_()
                state['exp_avg_sq'].share_memory_()

class Worker(mp.Process):
    def __init__(self, global_model, optimizer, state_dim, action_dim, gamma, t_max, name):
        super(Worker, self).__init__()
        self.name = name
        self.global_model = global_model
        self.optimizer = optimizer
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.t_max = t_max
        self.env = None  # Will be set by train method
        
        # Local model
        self.local_model = ActorCritic(state_dim, action_dim).to(device)
        
        # Memory
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        
    def update_global_model(self, next_state, done):
        R = 0.0
        if not done:
            value, _, _ = self.local_model(torch.FloatTensor(next_state).unsqueeze(0).to(device))
            R = value.cpu().data.numpy()[0, 0]

        self.values.append(torch.FloatTensor([[R]]))
        policy_loss = 0
        value_loss = 0
        gae = torch.zeros(1, 1)
        
        for i in reversed(range(len(self.rewards))):
            R = self.gamma * R + self.rewards[i]
            advantage = R - self.values[i].cpu().data.numpy()[0, 0]
            value_loss += 0.5 * advantage**2

            delta_t = self.rewards[i] + self.gamma * self.values[i+1].cpu().data.numpy()[0, 0] - self.values[i].cpu().data.numpy()[0, 0]
            gae = gae * self.gamma * 1.0 + delta_t
            
            state_tensor = torch.FloatTensor(self.states[i]).unsqueeze(0).to(device)
            action_tensor = torch.FloatTensor(self.actions[i]).to(device)
            _, mu, sigma = self.local_model(state_tensor)
            dist = torch.distributions.Normal(mu, sigma)
            log_prob = dist.log_prob(action_tensor)
            
            entropy = 0.5 + 0.5 * math.log(2 * math.pi) + torch.log(sigma)
            policy_loss -= (log_prob * gae.detach() + 0.01 * entropy).mean()

        self.optimizer.zero_grad()
        total_loss = policy_loss + 0.5 * value_loss
        total_loss.backward()
        
        for local_param, global_param in zip(self.local_model.parameters(), self.global_model.parameters()):
            if global_param.grad is not None:
                break
            global_param._grad = local_param.grad
            
        self.optimizer.step()
        
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        
    def work(self):
        total_step = 1
        while True:
            # Sync with global model
            self.local_model.load_state_dict(self.global_model.state_dict())
            
            # Reset episode
            state, _ = self.env.reset()
            done = False
            episode_reward = 0
            
            # Run episode
            while not done:
                # Get action
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                value, mu, sigma = self.local_model(state_tensor)
                
                # Sample action from a squashed Gaussian policy
                dist = torch.distributions.Normal(mu, sigma)
                x_t = dist.rsample()  # Use rsample for reparameterization trick
                action_tanh = torch.tanh(x_t)
                
                # Rescale action from [-1, 1] to [0, 1]
                action = (action_tanh + 1.0) / 2.0
                action = torch.clamp(action, 0, 1)  # Ensure it's strictly within bounds
                
                log_prob = dist.log_prob(x_t)
                log_prob -= torch.log(1 - action_tanh.pow(2) + 1e-6) # Correction for tanh
                
                # Take action
                action_np = action.cpu().detach().numpy()[0]
                next_state, reward, terminated, truncated, info = self.env.step(action_np)
                done = terminated or truncated
                 
                episode_reward += reward
                
                # Store transition
                self.states.append(state)
                self.actions.append(action)
                self.rewards.append(reward)
                self.values.append(value)
                
                # Update state
                state = next_state
                total_step += 1
                
                # Update global model if needed
                if len(self.states) >= self.t_max or done:
                    self.update_global_model(next_state, done)
            
            if total_step > self.t_max:  # Stop condition
                break

class EnvWrapper:
    def __init__(self, env, state_am):
        self.env = env
        self.state_am = state_am
        self.current_step = 0
        self.current_state = None
        
    def reset(self):
        batter_ini = self.env.reset()
        s = self.env.channel_sequence[0,:].tolist()
        s.append(batter_ini)
        s = np.reshape(s, (1, -1))  # Reshape to match expected dimensions
        self.current_state = s * self.state_am
        self.current_step = 0
        return self.current_state[0]
        
    def step(self, action, state=None, step=None):
        if state is not None:
            self.current_state = state
        if step is not None:
            self.current_step = step
            
        # Apply action in environment
        reward, next_state, action, eh, _, done  = self.env.step(action, self.current_state/self.state_am, self.current_step)
        next_state = next_state * self.state_am
        
        # Update internal state
        self.current_state = next_state
        self.current_step += 1
        
        return reward, next_state, action, eh, _, done
class A3C_Continuous:
    def __init__(self, state_dim, action_dim, max_action,
                 lr_actor=0.0003, lr_critic=0.0003, gamma=0.99,
                 n_workers=4, t_max=5, max_episodes=1000):
        
        self.gamma = gamma
        self.t_max = t_max
        self.max_episodes = max_episodes
        self.n_workers = n_workers
        
        # Global network
        self.global_model = ActorCritic(state_dim, action_dim).to(device)
        self.global_model.share_memory()
        
        # Optimizer
        self.optimizer = SharedAdam(self.global_model.parameters(), lr=lr_actor)
        
        # Initialize workers
        self.workers = []
        for i in range(n_workers):
            worker = Worker(self.global_model, self.optimizer, state_dim, action_dim,
                          gamma, t_max, f"Worker_{i}")
            self.workers.append(worker)
    
    def learn(self):
        # Update policy using stored experience
        if len(self.workers) > 0:
            worker = self.workers[0]  # Use first worker for updates
            if len(worker.states) > 0:
                worker.update_global_model(None, False)
    
    def train(self, env_creator):
        # Modified training approach
        if mp.get_start_method(allow_none=True) != 'spawn':
            mp.set_start_method('spawn', force=True)
            
        processes = []
        for worker in self.workers:
            worker.env = env_creator()
            p = mp.Process(target=worker.work)
            p.start()
            processes.append(p)
        
        # Non-blocking join
        for p in processes:
            p.join(timeout=0.001)
    
    def choose_action(self, state, evaluate=False):
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0).to(device)
            _, mu, _ = self.global_model(state)
            # Rescale action from [-1, 1] to [0, 1]
            rescaled_action = (mu.cpu().numpy() + 1.0) / 2.0
            return rescaled_action.squeeze(0)