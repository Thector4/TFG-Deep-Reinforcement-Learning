import gymnasium as gym
import matplotlib.pyplot as plt
import csv
import os
import numpy as np
from datetime import datetime
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from ppo_agent_v7 import PPOAgent, device 

def train_ppo_v8(max_episodios=10000, render=False):
    max_episodios = int(max_episodios)
    
    env_train = gym.make("CartPole-v1")
    env_test = gym.make("CartPole-v1", render_mode="human" if render else "rgb_array")
    
    state_dim = env_train.observation_space.shape[0]
    action_dim = env_train.action_space.n
    
    print(f"Estado: {state_dim} dimensiones")
    print(f"Acciones: {action_dim}")
    print(f"Episodios máximos: {max_episodios}")
    
    HIDDEN_DIM = 256
    DROPOUT = 0.0
    LEARNING_RATE = 0.0006  
    DISCOUNT_FACTOR = 0.99
    EPSILON = 0.2
    ENTROPY_COEFFICIENT = 0.005 
    GAE_LAMBDA = 0.95
    PPO_STEPS = 8
    BATCH_SIZE = 64
    
    agent = PPOAgent(state_dim, action_dim, hidden_dim=HIDDEN_DIM, dropout=DROPOUT,
                     lr=LEARNING_RATE, gamma=DISCOUNT_FACTOR, epsilon=EPSILON,
                     entropy_coefficient=ENTROPY_COEFFICIENT, gae_lambda=GAE_LAMBDA)
    
    os.makedirs("../checkpoints/PPO Cartpole", exist_ok=True)
    os.makedirs("../experimentos/PPO Cartpole", exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"../experimentos/PPO Cartpole/ppo_v8_{timestamp}.csv"
    
    train_rewards = []
    test_rewards = []
    test_episodes = []
    best_avg = 0
    
    with open(csv_filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Episodio', 'Train_Reward', 'Test_Reward', 'Media_100_Test'])
    
    for episode in range(1, max_episodios + 1):
        states = []
        actions = []
        log_probs_old = []
        values = []
        rewards = []
        dones = []
        
        state, _ = env_train.reset()
        episode_reward = 0
        done = False
        step_count = 0
        
        while not done and step_count < 1000:
            action, log_prob, value = agent.act(state, training=True)
            next_state, reward, terminated, truncated, _ = env_train.step(action)
            done = terminated or truncated
            
            states.append(state)
            actions.append(action)
            log_probs_old.append(log_prob)
            values.append(value.squeeze().item() if hasattr(value, 'squeeze') else value)
            rewards.append(reward)
            dones.append(done)
            
            state = next_state
            episode_reward += reward
            step_count += 1
        
        train_rewards.append(episode_reward)
        
        states_tensor = torch.FloatTensor(np.array(states)).to(device)
        actions_tensor = torch.LongTensor(actions).to(device)
        log_probs_old_tensor = torch.stack(log_probs_old).to(device).detach()
        old_values = torch.FloatTensor(values).to(device)
        
        advantages = agent.compute_gae(rewards, old_values.cpu().tolist(), dones)
        advantages = torch.FloatTensor(advantages).to(device)
        returns = advantages + old_values
        
        if advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        if len(states) > 0:
            dataset = TensorDataset(states_tensor, actions_tensor, log_probs_old_tensor, 
                                    advantages, returns)
            dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
            
            for _ in range(PPO_STEPS):
                for batch_states, batch_actions, batch_log_probs_old, batch_advantages, batch_returns in dataloader:
                    
                    log_probs_new, entropy, values_pred = agent.evaluate_actions(batch_states, batch_actions)
                    
                    ratio = (log_probs_new - batch_log_probs_old).exp()
                    surr1 = ratio * batch_advantages
                    surr2 = torch.clamp(ratio, 1 - EPSILON, 1 + EPSILON) * batch_advantages
                    policy_loss = -torch.min(surr1, surr2).mean()
                    
                    value_loss = F.mse_loss(values_pred, batch_returns)
                    entropy_loss = -ENTROPY_COEFFICIENT * entropy.mean()
                    
                    loss = policy_loss + 0.5 * value_loss + entropy_loss
                    
                    agent.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(agent.network.parameters(), 0.5)
                    agent.optimizer.step()
        
        if episode % 10 == 0:
            test_reward = 0
            state, _ = env_test.reset()
            done = False
            test_steps = 0
            
            while not done and test_steps < 500:
                action, _, _ = agent.act(state, training=False)
                state, reward, terminated, truncated, _ = env_test.step(action)
                done = terminated or truncated
                test_reward += reward
                test_steps += 1
            
            test_rewards.append(test_reward)
            test_episodes.append(episode)
            
            media_100 = sum(test_rewards[-100:]) / min(100, len(test_rewards))
            
            with open(csv_filename, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([episode, episode_reward, test_reward, media_100])
            
            print(f"Episodio {episode}/{int(max_episodios)} | "
                  f"Train: {int(episode_reward):3d} | "
                  f"Test: {int(test_reward):3d} | "
                  f"Media 100 Test: {media_100:.1f}")
            
            if media_100 > best_avg:
                best_avg = media_100
                agent.save(f"../checkpoints/PPO Cartpole/ppo_v8_mejor_{timestamp}.pth")
                print(f"NUEVA MEJOR MEDIA 100: {best_avg:.1f} (ep. {episode})")
            
            if media_100 >= 475:
                print(f"\nENTORNO RESUELTO en episodio {episode} (media 100 test: {media_100:.1f})")
                agent.save(f"../checkpoints/PPO Cartpole/ppo_v8_EXITOSO_{timestamp}.pth")
                break
        
        if episode % 100 == 0:
            print(f"Progreso: Episodio {episode}, Train Reward: {episode_reward}")
    
    env_train.close()
    env_test.close()
    
    plt.figure(figsize=(14, 7))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_rewards, alpha=0.5, linewidth=0.6, label='Train Reward', color='blue')
    plt.xlabel('Episodio')
    plt.ylabel('Recompensa')
    plt.title('Entrenamiento PPO V8')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    if test_rewards:
        plt.plot(test_episodes, test_rewards, linewidth=2, label='Test Reward', color='orange', marker='o', markersize=3)
        medias_100_test = []
        for i in range(len(test_rewards)):
            medias_100_test.append(sum(test_rewards[max(0, i-9):i+1]) / min(10, i+1))
        plt.plot(test_episodes, medias_100_test, linewidth=2, label='Media 10 tests', color='red', linestyle='--')
    plt.axhline(y=475, color='g', linestyle='--', label='Solución (475 pts)')
    plt.xlabel('Episodio')
    plt.ylabel('Recompensa Test')
    plt.title('Evaluación PPO V8')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"../experimentos/PPO Cartpole/ppo_v8_{timestamp}_curva.png", dpi=150)
    plt.show()
    
    print("\n" + "="*50)
    print("RESULTADOS PPO V8")
    print("="*50)
    print(f"Datos guardados en: {csv_filename}")
    print(f"Mejor media 100 alcanzada: {best_avg:.1f}")
    print(f"Mejor test reward: {max(test_rewards) if test_rewards else 0}")
    print(f"¿Entorno resuelto? {'SÍ' if best_avg >= 475 else 'NO'}")
    print("="*50)
    
    return train_rewards, test_rewards, test_episodes

if __name__ == "__main__":
    train_ppo_v8(max_episodios=10000, render=True)