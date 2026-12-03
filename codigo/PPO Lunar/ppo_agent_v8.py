import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PPO V8 usando dispositivo: {device}")

class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, dtype=np.float32)
        self.var = np.ones(shape, dtype=np.float32)
        self.count = 1e-4
    
    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)
    
    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        new_var = M2 / total_count
        self.mean = new_mean
        self.var = new_var
        self.count = total_count
    
    def normalize(self, x):
        return (x - self.mean) / np.sqrt(self.var + 1e-8)


class PPONetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(PPONetwork, self).__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)
    
    def forward(self, x):
        x = self.shared(x)
        return self.actor(x), self.critic(x)


class PPOAgent:
    def __init__(self, state_dim, action_dim, lr=0.00025, gamma=0.999, 
                 clip_epsilon=0.2, gae_lambda=0.98, entropy_coef=0.01,
                 ppo_steps=4, batch_size=64):
        
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.ppo_steps = ppo_steps
        self.batch_size = batch_size
        self.initial_lr = lr
        
        self.network = PPONetwork(state_dim, action_dim).to(device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        
        self.obs_rms = RunningMeanStd(shape=(state_dim,))
    
    def normalize_state(self, state):
        return self.obs_rms.normalize(np.array(state))
    
    def update_obs_normalization(self, states):
        self.obs_rms.update(np.array(states))
    
    def act(self, state, training=True):
        state_norm = self.normalize_state(state)
        state_tensor = torch.FloatTensor(state_norm).unsqueeze(0).to(device)
        logits, value = self.network(state_tensor)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        
        if training:
            action = dist.sample()
            log_prob = dist.log_prob(action)
            return action.item(), log_prob.detach(), value.detach()
        else:
            action = torch.argmax(probs, dim=-1)
            return action.item(), None, value.detach()
    
    def compute_gae(self, rewards, values, dones):
        advantages = []
        gae = 0
        values = values + [0]
        for i in reversed(range(len(rewards))):
            delta = rewards[i] + self.gamma * values[i+1] * (1 - dones[i]) - values[i]
            gae = delta + self.gamma * self.gae_lambda * gae * (1 - dones[i])
            advantages.insert(0, gae)
        return advantages
    
    def update_from_batch(self, states, actions, old_log_probs, old_values, 
                          rewards, dones, current_step, total_steps):
        self.update_obs_normalization(states)
        
        states_norm = np.array([self.normalize_state(s) for s in states])
        states_tensor = torch.FloatTensor(states_norm).to(device)
        actions_tensor = torch.LongTensor(actions).to(device)
        old_log_probs_tensor = torch.FloatTensor(old_log_probs).to(device)
        old_values_tensor = torch.FloatTensor(old_values).to(device)
        
        advantages = self.compute_gae(rewards, old_values, dones)
        advantages = torch.FloatTensor(advantages).to(device)
        returns = advantages + old_values_tensor
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        progress = current_step / total_steps
        current_lr = self.initial_lr * (1 - progress)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = current_lr
        
        dataset_size = len(states_tensor)
        indices = np.random.permutation(dataset_size)
        
        for _ in range(self.ppo_steps):
            for start in range(0, dataset_size, self.batch_size):
                end = start + self.batch_size
                batch_idx = indices[start:end]
                
                batch_states = states_tensor[batch_idx]
                batch_actions = actions_tensor[batch_idx]
                batch_old_log_probs = old_log_probs_tensor[batch_idx]
                batch_advantages = advantages[batch_idx]
                batch_returns = returns[batch_idx]
                
                logits, values = self.network(batch_states)
                probs = torch.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()
                
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(values.squeeze(), batch_returns)
                loss = policy_loss + 0.5 * value_loss - self.entropy_coef * entropy
                
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()
    
    def save(self, path):
        torch.save({
            'network': self.network.state_dict(),
            'obs_rms_mean': self.obs_rms.mean,
            'obs_rms_var': self.obs_rms.var,
            'obs_rms_count': self.obs_rms.count,
        }, path)
    
    def load(self, path):
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        self.network.load_state_dict(checkpoint['network'])
        if 'obs_rms_mean' in checkpoint:
            self.obs_rms.mean = checkpoint['obs_rms_mean']
            self.obs_rms.var = checkpoint['obs_rms_var']
            self.obs_rms.count = checkpoint['obs_rms_count']