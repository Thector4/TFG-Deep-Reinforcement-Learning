import gymnasium as gym
import sys
import os

sys.path.append(os.path.join("DQN Cartpole"))
from dqn_agent_v6 import DQNAgentV6

def demostrar_dqn(modelo_path, episodios=5):
    env = gym.make("CartPole-v1", render_mode="human")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = DQNAgentV6(state_dim, action_dim)
    agent.load(modelo_path)
    agent.epsilon = 0.0
    
    print(f"\nDemostración DQN entrenado")
    print(f"   Modelo: {modelo_path}")
    input("   Presiona Enter para comenzar...")
    
    for ep in range(episodios):
        state, _ = env.reset()
        total = 0
        steps = 0
        done = False
        
        while not done:
            action = agent.act(state, training=False)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += reward
            steps += 1
        
        print(f"Episodio {ep+1}: {steps} pasos (recompensa: {total})")
    
    env.close()
    print("\n Demostración finalizada")

if __name__ == "__main__":
    modelo = "checkpoints/DQN Cartpole/dqn_v6_EXITOSO.pth"
    demostrar_dqn(modelo, episodios=5)