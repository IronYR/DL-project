import torch as T
import torch.nn.functional as F
import numpy as np
from models.buffers.buffer import ReplayBuffer
from models.networks.networks import Actor, Critic

'''Twin Delay Deep Deterministic Policy Gradient (TD3) Algorithm'''

device = T.device("cuda" if T.cuda.is_available() else "cpu")
print(device)
class Agent():
    def __init__(self, alpha, beta, input_dims, tau, a_max,
            gamma=0.99, update_actor_interval=2,
            n_actions=2, max_size=1000000, batch_size=100):
        self.gamma = gamma
        self.tau = tau
        self.max_action = a_max
        self.min_action = a_max
        self.memory = ReplayBuffer(max_size, input_dims, n_actions)
        self.batch_size = batch_size
        self.learn_step_cntr = 0
        self.n_actions = n_actions
        self.update_actor_iter = update_actor_interval

        self.actor = Actor(s_dim=input_dims[0], a_dim=n_actions,a_max=a_max)
        self.critic_1 = Critic(s_dim=input_dims[0],a_dim=n_actions)
        self.critic_2 = Critic(s_dim=input_dims[0],a_dim=n_actions)

        self.target_actor = Actor(s_dim=input_dims[0], a_dim=n_actions,a_max=a_max)
        
        self.target_critic_1 = Critic(s_dim=input_dims[0], a_dim=n_actions)
        self.target_critic_2 = Critic(s_dim=input_dims[0], a_dim=n_actions)

        self.actor.optimizer = T.optim.Adam(self.actor.parameters(), lr=alpha)
        self.critic_1.optimizer = T.optim.Adam(self.critic_1.parameters(),
                lr=beta)
        self.critic_2.optimizer = T.optim.Adam(self.critic_2.parameters(),
                lr=beta)
        self.target_actor.optimizer = T.optim.Adam(self.target_actor.parameters(),  
                lr=alpha)
        self.target_critic_1.optimizer = T.optim.Adam(self.target_critic_1.parameters(),
                lr=beta)
        self.target_critic_2.optimizer = T.optim.Adam(self.target_critic_2.parameters(),    
                lr=beta)
        
        self.update_network_parameters(tau=1)

    def choose_action(self, s):
        
        # Ensure the tensor is moved to the correct device
        s = T.FloatTensor(s.reshape(1, -1)).to(device)  # Moving input tensor to the device
        self.actor.to(device)  # Ensure the actor model is on the correct device

        # Get the action from the actor
        a = self.actor(s)

        # Ensure the output tensor is moved to the CPU for conversion to numpy
        a = a.cpu().data.numpy().flatten()
        
        return a



    def remember(self, state, action, reward, new_state, done):
        self.memory.store_transition(state, action, reward, new_state, done)

    def learn(self):
        if self.memory.mem_cntr < self.batch_size:
            return

        # Sample the batch from memory
        state, action, reward, new_state, done = self.memory.sample_buffer(self.batch_size)

        # Ensure all tensors are on the same device as critic_1 (or actor if you prefer)
         # Or use self.actor.device if you prefer to sync with the actor model

        reward = T.tensor(reward, dtype=T.float).to(device)
        done = T.tensor(done, dtype=T.bool).to(device)
        state_ = T.tensor(new_state, dtype=T.float).to(device)
        state = T.tensor(state, dtype=T.float).to(device)
        action = T.tensor(action, dtype=T.float).to(device)

        # Ensure target_actor and target_critic are also on the correct device
        self.target_actor.to(device)
        state_ = state_.to(device)
        target_actions = self.target_actor.forward(state_)
        target_actions=target_actions.to(device)

        q1_ = self.target_critic_1.forward(state_, target_actions)
        q2_ = self.target_critic_2.forward(state_, target_actions)

        q1 = self.critic_1.forward(state, action)
        q2 = self.critic_2.forward(state, action)

        q1_[done] = 0.0
        q2_[done] = 0.0

        q1_ = q1_.view(-1)
        q2_ = q2_.view(-1)

        critic_value_ = T.min(q1_, q2_)

        reward = reward.to(device)
        critic_value_=critic_value_.to(device)
        target = reward + self.gamma * critic_value_
        target = target.view(self.batch_size, 1)

        # Optimize critics
        self.critic_1.optimizer.zero_grad()
        self.critic_2.optimizer.zero_grad()

        target=target.to(device)
        q1=q1.to(device)
        q2=q2.to(device)
        q1_loss = F.mse_loss(target, q1)
        q2_loss = F.mse_loss(target, q2)
        critic_loss = q1_loss + q2_loss
        critic_loss.backward()

        self.critic_1.optimizer.step()
        self.critic_2.optimizer.step()

        self.learn_step_cntr += 1

        if self.learn_step_cntr % self.update_actor_iter != 0:
            return

        # Optimize actor
        self.actor.optimizer.zero_grad()
        actor_q1_loss = self.critic_1.forward(state, self.actor.forward(state))
        actor_loss = -T.mean(actor_q1_loss)
        actor_loss.backward()
        self.actor.optimizer.step()

        # Update network parameters (including target networks)
        self.update_network_parameters()

    def update_network_parameters(self, tau=None):
        if tau is None:
            tau = self.tau

        actor_params = self.actor.named_parameters()
        critic_1_params = self.critic_1.named_parameters()
        critic_2_params = self.critic_2.named_parameters()
        target_actor_params = self.target_actor.named_parameters()
        target_critic_1_params = self.target_critic_1.named_parameters()
        target_critic_2_params = self.target_critic_2.named_parameters()

        critic_1_state_dict = dict(critic_1_params)
        critic_2_state_dict = dict(critic_2_params)
        actor_state_dict = dict(actor_params)
        target_actor_state_dict = dict(target_actor_params)
        target_critic_1_state_dict = dict(target_critic_1_params)
        target_critic_2_state_dict = dict(target_critic_2_params)

        for name in critic_1_state_dict:
            critic_1_state_dict[name] = tau*critic_1_state_dict[name].clone() + \
                    (1-tau)*target_critic_1_state_dict[name].clone()

        for name in critic_2_state_dict:
            critic_2_state_dict[name] = tau*critic_2_state_dict[name].clone() + \
                    (1-tau)*target_critic_2_state_dict[name].clone()

        for name in actor_state_dict:
            actor_state_dict[name] = tau*actor_state_dict[name].clone() + \
                    (1-tau)*target_actor_state_dict[name].clone()

        self.target_critic_1.load_state_dict(critic_1_state_dict)
        self.target_critic_2.load_state_dict(critic_2_state_dict)
        self.target_actor.load_state_dict(actor_state_dict)

    
