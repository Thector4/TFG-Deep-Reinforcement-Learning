import sys
import os
import gymnasium as gym

sys.path.append(os.path.join("PPO Cartpole"))
from ppo_agent_v7 import PPOAgent

def demostrar_ppo(modelo_path, episodios=5):
    env = gym.make("CartPole-v1", render_mode="human")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = PPOAgent(state_dim, action_dim, hidden_dim=256, dropout=0.0,
                     lr=0.0003, gamma=0.99, epsilon=0.2,
                     entropy_coefficient=0.002, gae_lambda=0.95)
    agent.load(modelo_path)
    
    print(f"\nDemostración PPO entrenado")
    print(f"   Modelo: {modelo_path}")
    input("   Presiona Enter para comenzar...")
    
    for ep in range(episodios):
        state, _ = env.reset()
        total = 0
        steps = 0
        done = False
        
        while not done:
            action, _, _ = agent.act(state, training=False)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += reward
            steps += 1
        
        print(f"Episodio {ep+1}: {steps} pasos (recompensa: {total})")
    
    env.close()

if __name__ == "__main__":
    modelo = "checkpoints/PPO Cartpole/ppo_v8_EXITOSO_20260503_124747.pth"
    demostrar_ppo(modelo, episodios=5)