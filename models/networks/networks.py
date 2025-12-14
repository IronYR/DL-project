import torch
import torch.nn as nn
import torch.nn.functional as F
torch.manual_seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

'''Actor and Critic Networks  for all the Algorithms'''

#Architecture from experimental details section of the DDPG 
#paper "Continuous control with deep reinforcement learning"
#Lillicrap et. al. 2015
class Actor(nn.Module):
    def __init__(self, s_dim, a_dim, a_max):
        super(Actor, self).__init__()
        self.a_max = a_max
        self.device=device
        
        # Ensure s_dim is an integer
        if isinstance(s_dim, tuple):
            s_dim = s_dim[0]
            
        self.l1 = nn.Linear(s_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, a_dim)
  
    def forward(self, s):
        x = F.relu(self.l1(s))
        x = F.relu(self.l2(x))
        # Using sigmoid to output actions between 0 and 1, then scale by a_max
        x = torch.sigmoid(self.l3(x)) * self.a_max  
        return x 

#Architecture from experimental details section of the DDPG
#paper "Continuous control with deep reinforcement learning"
#Lillicrap et. al. 2015
class Critic(nn.Module):
    def __init__(self, s_dim, a_dim,trainable=True):
        super(Critic, self).__init__()
        self.device=device
        
        # Ensure s_dim is an integer
        if isinstance(s_dim, tuple):
            s_dim = s_dim[0]
            
        self.l1 = nn.Linear(s_dim + a_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, 1)
        


    def forward(self, s, a):
     
        device = self.l1.weight.device
        s = s.to(device)
        a = a.to(device)
        
        x = torch.cat([s, a], 1)
        x = F.relu(self.l1(x))
        x = F.relu(self.l2(x))
        return self.l3(x)

