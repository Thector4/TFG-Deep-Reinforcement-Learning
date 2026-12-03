import gymnasium as gym
import matplotlib.pyplot as plt
import csv
import os
from datetime import datetime
from dqn_agent_v6 import DQNAgentV6

def train_dqn_v6(max_episodios=1500, render=False):
    
    env = gym.make("CartPole-v1", render_mode="human" if render else "rgb_array")
    
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    
    print(f"Estado: {state_size} dimensiones")
    print(f"Acciones: {action_size} (0: izquierda, 1: derecha)")
    print(f"Episodios máximos: {max_episodios}")
    
    agent = DQNAgentV6(state_size, action_size)
    rewards_history = []
    best_reward = 0
    best_avg = 0
    
    os.makedirs("experimentos", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"experimentos/dqn_v6_{timestamp}.csv"
    
    with open(csv_filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Episodio', 'Recompensa', 'Epsilon', 'Media_100'])
    
    for episode in range(max_episodios):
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
        
        agent.decay_epsilon()
        
        avg_reward = sum(rewards_history[-100:]) / min(100, len(rewards_history))
        
        with open(csv_filename, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([episode+1, int(total_reward), agent.epsilon, avg_reward])
        
        if episode % 20 == 0:
            print(f"Episodio {episode+1:4d}/{max_episodios} | "
                  f"Recompensa: {int(total_reward):3d} | "
                  f"ε: {agent.epsilon:.4f} | "
                  f"Media 100: {avg_reward:.1f}")
        
        if total_reward > best_reward:
            best_reward = total_reward
            agent.save("checkpoints/dqn_v6_mejor.pth")
        
        if avg_reward > best_avg:
            best_avg = avg_reward
            agent.save("checkpoints/dqn_v6_mejor_media.pth")
            print(f"   Nueva mejor media 100: {best_avg:.1f} (ep. {episode+1})")
        
        if avg_reward >= 475:
            print(f"\n" + "="*70)
            print(f"¡ENTORNO RESUELTO en el episodio {episode+1}!")
            print(f"   Recompensa media últimos 100 episodios: {avg_reward:.1f}")
            print("="*70)
            agent.save("checkpoints/dqn_v6_EXITOSO.pth")
            break
    
    env.close()
    
    plt.figure(figsize=(14, 7))
    plt.plot(rewards_history, alpha=0.4, linewidth=0.6, label='Recompensa por episodio', color='gray')
    
    import pandas as pd
    serie = pd.Series(rewards_history)
    media_50 = serie.rolling(window=50).mean()
    media_100 = serie.rolling(window=100).mean()
    
    plt.plot(media_50, linewidth=2, label='Media móvil 50 episodios', color='blue')
    plt.plot(media_100, linewidth=2, label='Media móvil 100 episodios', color='orange')
    
    plt.axhline(y=475, color='g', linestyle='--', linewidth=2, label='Solución (475 pts)')
    if best_avg > 0:
        plt.axhline(y=best_avg, color='r', linestyle=':', linewidth=2, label=f'Mejor media 100: {best_avg:.1f}')
    
    plt.xlabel('Episodio', fontsize=12)
    plt.ylabel('Recompensa', fontsize=12)
    plt.title('Curva de aprendizaje - DQN V6 en CartPole-v1', fontsize=14)
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'experimentos/dqn_v6_{timestamp}_curva.png', dpi=150)
    plt.show()
    
    print("\n" + "="*50)
    print("RESULTADOS FINALES V6")
    print("="*50)
    print(f"Datos guardados en: {csv_filename}")
    print(f"Mejor recompensa episódica: {best_reward}")
    print(f"Mejor media 100 alcanzada: {best_avg:.1f}")
    print(f"Epsilon final: {agent.epsilon:.4f}")
    print(f"¿Entorno resuelto? {'SÍ' if best_avg >= 475 else 'NO'}")
    print("="*50)
    
    return rewards_history

if __name__ == "__main__":
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("experimentos", exist_ok=True)
    train_dqn_v6(max_episodios=1500, render=True)