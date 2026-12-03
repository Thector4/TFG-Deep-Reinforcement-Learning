import gymnasium as gym
import matplotlib.pyplot as plt
import csv
import os
import numpy as np
from datetime import datetime
from ppo_agent_v8 import PPOAgent

class VecEnv:
    def __init__(self, env_id, num_envs=8):
        self.num_envs = num_envs
        self.envs = [gym.make(env_id) for _ in range(num_envs)]
        self.state_dim = self.envs[0].observation_space.shape[0]
        self.action_dim = self.envs[0].action_space.n
    
    def reset(self):
        states = []
        for env in self.envs:
            state, _ = env.reset()
            states.append(state)
        return np.array(states)
    
    def step(self, actions):
        next_states = []
        rewards = []
        dones = []
        truncs = []
        infos = []
        
        for i, env in enumerate(self.envs):
            next_state, reward, terminated, truncated, info = env.step(actions[i])
            next_states.append(next_state)
            rewards.append(reward)
            dones.append(terminated)
            truncs.append(truncated)
            infos.append(info)
            
            if terminated or truncated:
                next_states[i], _ = env.reset()
        
        return np.array(next_states), np.array(rewards), np.array(dones), np.array(truncs), infos
    
    def close(self):
        for env in self.envs:
            env.close()


def train_ppo_v8(total_timesteps=3_000_000, render=False, num_envs=8):
    vec_env = VecEnv("LunarLander-v3", num_envs=num_envs)
    
    env_test = gym.make("LunarLander-v3", render_mode="human" if render else "rgb_array")
    
    state_dim = vec_env.state_dim
    action_dim = vec_env.action_dim
    
    N_STEPS = 256          
    BATCH_SIZE = 64
    N_EPOCHS = 4           
    LEARNING_RATE = 0.00025
    ENTROPY_COEF = 0.01
    GAMMA = 0.999          
    GAE_LAMBDA = 0.98   
    
    print(f"Estado: {state_dim} dimensiones")
    print(f"Acciones: {action_dim}")
    print(f"Pasos totales: {total_timesteps:,}")
    
    agent = PPOAgent(
        state_dim, action_dim, 
        lr=LEARNING_RATE, gamma=GAMMA, gae_lambda=GAE_LAMBDA,
        entropy_coef=ENTROPY_COEF, ppo_steps=N_EPOCHS, batch_size=BATCH_SIZE
    )
    
    os.makedirs("../checkpoints/PPO Lunar", exist_ok=True)
    os.makedirs("../experimentos/PPO Lunar", exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"../experimentos/PPO Lunar/ppo_v8_{timestamp}.csv"
    
    total_steps = 0
    episode_rewards = []
    episode_count = 0
    test_rewards = []
    test_episodes = []
    best_avg = -float('inf')
    best_test_reward = -float('inf')
    
    current_rewards = np.zeros(num_envs)
    
    with open(csv_filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Step', 'Episode', 'Episode_Reward', 'Test_Reward', 'Media_100_Test'])
    
    states = vec_env.reset()
    
    while total_steps < total_timesteps:
        rollout_states = []
        rollout_actions = []
        rollout_log_probs = []
        rollout_values = []
        rollout_rewards = []
        rollout_dones = []
        
        for _ in range(N_STEPS):
            actions = []
            log_probs = []
            values = []
            
            for state in states:
                action, log_prob, value = agent.act(state, training=True)
                actions.append(action)
                log_probs.append(log_prob.cpu().numpy() if log_prob is not None else 0)
                values.append(value.cpu().numpy().item())
            
            next_states, rewards, dones, truncs, _ = vec_env.step(actions)
            
            for i in range(num_envs):
                rollout_states.append(states[i])
                rollout_actions.append(actions[i])
                rollout_log_probs.append(log_probs[i])
                rollout_values.append(values[i])
                rollout_rewards.append(rewards[i])
                rollout_dones.append(dones[i] or truncs[i])
                
                current_rewards[i] += rewards[i]
                
                if dones[i] or truncs[i]:
                    episode_rewards.append(current_rewards[i])
                    episode_count += 1
                    current_rewards[i] = 0
            
            states = next_states
            total_steps += num_envs
        
        agent.update_from_batch(
            rollout_states, rollout_actions, rollout_log_probs, rollout_values,
            rollout_rewards, rollout_dones, total_steps, total_timesteps
        )
        
        if episode_count % 100 == 0 and episode_count > 0 and len(episode_rewards) > 0:
            test_reward = 0
            state_test, _ = env_test.reset()
            done_test = False
            while not done_test:
                action, _, _ = agent.act(state_test, training=False)
                state_test, reward, terminated, truncated, _ = env_test.step(action)
                done_test = terminated or truncated
                test_reward += reward
            
            test_rewards.append(test_reward)
            test_episodes.append(episode_count)
            
            if test_reward > best_test_reward:
                best_test_reward = test_reward
                agent.save(f"../checkpoints/PPO Lunar/ppo_v8_mejor_test.pth")
                print(f"MEJOR TEST REWARD: {best_test_reward:.2f} (ep. {episode_count})")
            
            media_100 = sum(episode_rewards[-100:]) / min(100, len(episode_rewards))
            
            with open(csv_filename, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([total_steps, episode_count, episode_rewards[-1], test_reward, media_100])
            
            print(f"Episodios: {episode_count:6d} | Steps: {total_steps:9d} | "
                  f"Reward: {episode_rewards[-1]:7.2f} | "
                  f"Media 100: {media_100:.2f} | Test: {test_reward:7.2f}")
            
            if media_100 > best_avg:
                best_avg = media_100
                agent.save(f"../checkpoints/PPO Lunar/ppo_v8_mejor_media.pth")
                print(f" NUEVA MEJOR MEDIA 100: {best_avg:.2f}")
            
            if media_100 >= 200:
                print(f"\nENTORNO RESUELTO en episodio {episode_count} (media 100: {media_100:.2f})")
                agent.save(f"../checkpoints/PPO Lunar/ppo_v8_EXITOSO.pth")
                break
        
        if total_steps % 1000000 == 0:
            agent.save(f"../checkpoints/PPO Lunar/ppo_v8_checkpoint_{total_steps}.pth")
            print(f"Checkpoint - Steps: {total_steps}")
    
    vec_env.close()
    env_test.close()
    
    plt.figure(figsize=(14, 7))
    
    plt.subplot(1, 2, 1)
    plt.plot(episode_rewards, alpha=0.5, linewidth=0.6, label='Train Reward', color='blue')
    plt.xlabel('Episodio')
    plt.ylabel('Recompensa')
    plt.title('Entrenamiento PPO V8 (Configuración Definitiva)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    if test_rewards:
        plt.plot(test_episodes, test_rewards, linewidth=2, label='Test Reward', color='orange', marker='o', markersize=3)
        medias_10_test = []
        for i in range(len(test_rewards)):
            medias_10_test.append(sum(test_rewards[max(0, i-9):i+1]) / min(10, i+1))
        plt.plot(test_episodes, medias_10_test, linewidth=2, label='Media 10 tests', color='red', linestyle='--')
    plt.axhline(y=200, color='g', linestyle='--', label='Solución (200 pts)')
    plt.xlabel('Episodio (cada 100)')
    plt.ylabel('Recompensa Test')
    plt.title('Evaluación PPO V8')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"../experimentos/PPO Lunar/ppo_v8_curva.png", dpi=150)
    plt.show()
    
    print("\n" + "="*50)
    print("RESULTADOS PPO V8")
    print("="*50)
    print(f"Datos guardados en: {csv_filename}")
    print(f"Mejor media 100 alcanzada: {best_avg:.2f}")
    print(f"Mejor test reward: {best_test_reward:.2f}")
    print(f"¿Entorno resuelto? {'SÍ' if best_avg >= 200 else 'NO'}")
    print("="*50)
    
    return episode_rewards, test_rewards, test_episodes

if __name__ == "__main__":
    train_ppo_v8(total_timesteps=3_000_000, render=True, num_envs=8)