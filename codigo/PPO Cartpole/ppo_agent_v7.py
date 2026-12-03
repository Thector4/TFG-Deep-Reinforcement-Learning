import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PPO V7 usando dispositivo: {device}")

class BackboneNetwork(nn.Module):
    def __init__(self, in_features, hidden_dimensions, out_features, dropout=0.0):
        super().__init__()
        self.layer1 = nn.Linear(in_features, hidden_dimensions)
        self.layer2 = nn.Linear(hidden_dimensions, hidden_dimensions)
        self.layer3 = nn.Linear(hidden_dimensions, out_features)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.layer1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.layer3(x)
        return x


class ActorCritic(nn.Module):
    def __init__(self, actor, critic):
        super().__init__()
        self.actor = actor
        self.critic = critic
    
    def forward(self, state):
        action_pred = self.actor(state)
        value_pred = self.critic(state)
        return action_pred, value_pred


class PPOAgent:
    def __init__(self, state_dim, action_dim, hidden_dim=256, dropout=0.0, 
                 lr=0.0005, gamma=0.99, epsilon=0.2, entropy_coefficient=0.01,
                 gae_lambda=0.95):
        
        self.gamma = gamma
        self.epsilon = epsilon
        self.entropy_coefficient = entropy_coefficient
        self.gae_lambda = gae_lambda
        
        actor = BackboneNetwork(state_dim, hidden_dim, action_dim, dropout)
        critic = BackboneNetwork(state_dim, hidden_dim, 1, dropout)
        self.network = ActorCritic(actor, critic).to(device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
    
    def act(self, state, training=True):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        action_pred, value_pred = self.network(state_tensor)
        action_prob = F.softmax(action_pred, dim=-1)
        dist = torch.distributions.Categorical(action_prob)
        
        if training:
            action = dist.sample()
            log_prob = dist.log_prob(action)
            return action.item(), log_prob, value_pred
        else:
            action = torch.argmax(action_prob, dim=-1)
            return action.item(), None, value_pred
    
    def evaluate_actions(self, states, actions):
        action_pred, value_pred = self.network(states)
        action_prob = F.softmax(action_pred, dim=-1)
        dist = torch.distributions.Categorical(action_prob)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy, value_pred.squeeze(-1)
    
    def compute_gae(self, rewards, values, dones):
        advantages = []
        gae = 0
        values = values + [0]
        
        for i in reversed(range(len(rewards))):
            delta = rewards[i] + self.gamma * values[i+1] * (1 - dones[i]) - values[i]
            gae = delta + self.gamma * self.gae_lambda * gae * (1 - dones[i])
            advantages.insert(0, gae)
        return advantages
    
    def save(self, path):
        torch.save(self.network.state_dict(), path)
    
    def load(self, path):
        self.network.load_state_dict(torch.load(path, map_location=device))