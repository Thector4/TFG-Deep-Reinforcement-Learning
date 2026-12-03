import gymnasium as gym
import sys
import os

sys.path.append(os.path.join("DQN Lunar"))
from dqn_agent_v1 import DQNAgent

def demostrar_dqn(modelo_path, episodios=5):
    env = gym.make("LunarLander-v3", render_mode="human")
    state_size = env.observation_space.shape[0] 
    action_size = env.action_space.n              
    
    agent = DQNAgent(state_size, action_size)
    agent.load(modelo_path)
    agent.epsilon = 0.0 
    
    print(f"\nDemostración DQN en LunarLander")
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
        
        print(f"Episodio {ep+1}: {steps} pasos (recompensa: {total:.2f})")
    
    env.close()
    print("\n✅ Demostración finalizada")

if __name__ == "__main__":
    modelo = "checkpoints/DQN Lunar/dqn_lunar_EXITOSO.pth"
    demostrar_dqn(modelo, episodios=5)