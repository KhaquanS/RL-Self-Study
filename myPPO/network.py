"""
The actor and critic networks.
These are the backbone of our PPO algorithm.
The actor chooses actions given a state, while the critic estimates the value of that new state (post action).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np 

class FFN(nn.Module):
    def __init__(self, in_dims, hidden_dims, out_dims):
        super(FFN, self).__init__()
        
        self.hidden_dims = hidden_dims
        self.input = nn.Linear(in_dims, self.hidden_dims)
        self.hidden = nn.Linear(self.hidden_dims, self.hidden_dims)
        self.output = nn.Linear(self.hidden_dims, out_dims)

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        
        act1 = F.relu(self.input(x))
        act2 = F.relu(self.hidden(act1))
        out = self.output(act2)
    
        return out
    
    
    

    