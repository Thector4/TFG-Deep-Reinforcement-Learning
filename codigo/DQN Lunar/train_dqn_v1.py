import gymnasium as gym
import matplotlib.pyplot as plt
import csv
import os
from datetime import datetime
from dqn_agent_v1 import DQNAgent

def train_dqn_lunar(episodios=2000, render=False):
    env = gym.make("LunarLander-v3", render_mode="human" if render else "rgb_array")
    
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    
    print(f"Estado: {state_size} dimensiones")
    print(f"Acciones: {action_size}")
    print(f"Episodios máximos: {episodios}")
    
    agent = DQNAgent(state_size, action_size)
    rewards_history = []
    best_reward = -float('inf')
    
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("experimentos", exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"experimentos/dqn_lunar_{timestamp}.csv"
    
    with open(csv_filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Episodio', 'Recompensa', 'Epsilon', 'Media_100'])
    
    for episode in range(episodios):
        state, _ = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            agent.replay(batch_size=64)
        
        rewards_history.append(total_reward)
        
        if episode % 10 == 0:
            agent.update_target_network()
        
        avg_reward = sum(rewards_history[-100:]) / min(100, len(rewards_history))
        
        with open(csv_filename, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([episode+1, total_reward, agent.epsilon, avg_reward])
        
        if episode % 20 == 0:
            print(f"Episodio {episode+1:4d}/{episodios} | "
                  f"Recompensa: {total_reward:7.2f} | "
                  f"ε: {agent.epsilon:.4f} | "
                  f"Media 100: {avg_reward:.2f}")
        
        if total_reward > best_reward:
            best_reward = total_reward
            agent.save("checkpoints/dqn_lunar_mejor.pth")
        
        if avg_reward >= 200:
            print(f"\nENTORNO RESUELTO en episodio {episode+1} (media 100: {avg_reward:.2f})")
            agent.save("checkpoints/dqn_lunar_EXITOSO.pth")
            break
    
    env.close()
    
    plt.figure(figsize=(12, 6))
    plt.plot(rewards_history, alpha=0.5, linewidth=0.6, label='Recompensa por episodio', color='gray')
    
    medias_100 = []
    for i in range(len(rewards_history)):
        medias_100.append(sum(rewards_history[max(0, i-99):i+1]) / min(100, i+1))
    plt.plot(medias_100, linewidth=2, label='Media 100', color='orange')
    
    plt.axhline(y=200, color='g', linestyle='--', label='Solución (200 pts)')
    plt.xlabel('Episodio')
    plt.ylabel('Recompensa')
    plt.title('DQN en LunarLander-v3')
    plt.legend()
    plt.savefig(f"experimentos/dqn_lunar_{timestamp}_curva.png", dpi=150)
    plt.show()
    
    print("\n" + "="*50)
    print("RESULTADOS DQN LUNARLANDER")
    print("="*50)
    print(f"Datos guardados en: {csv_filename}")
    print(f"Mejor recompensa: {best_reward:.2f}")
    print(f"Mejor media 100: {max(medias_100):.2f}")
    print(f"¿Entorno resuelto? {'SÍ' if max(medias_100) >= 200 else 'NO'}")
    print("="*50)
    
    return rewards_history

if __name__ == "__main__":
    train_dqn_lunar(episodios=2000, render=True)