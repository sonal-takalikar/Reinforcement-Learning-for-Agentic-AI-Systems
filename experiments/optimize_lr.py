import numpy as np
import matplotlib.pyplot as plt
from src.dewey.envs.student_env import StudentEnv
from src.dewey.agents.ada import AdaAgent
import torch

def train_agent(lr, episodes=1000):
    print(f"Training with LR={lr}...")
    env = StudentEnv()
    agent = AdaAgent(learning_rate=lr)
    rewards = []
    
    for ep in range(episodes):
        state, _ = env.reset()
        ep_reward = 0
        done = False
        while not done:
            action_idx, _ = agent.decide_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action_idx)
            agent.learn(reward)
            state = next_state
            ep_reward += reward
            done = terminated or truncated
        agent.end_episode()
        rewards.append(ep_reward)
    return rewards

def main():
    lrs = [0.005, 0.01, 0.02, 0.05]
    results = {}
    
    plt.figure(figsize=(12, 6))
    
    for lr in lrs:
        rewards = train_agent(lr, episodes=800)
        # Smooth
        window = 50
        smooth = np.convolve(rewards, np.ones(window)/window, mode='valid')
        plt.plot(smooth, label=f'LR={lr}')
        results[lr] = np.mean(rewards[-100:]) # Final avg performance
        
    plt.title("Learning Rate Optimization")
    plt.xlabel("Episodes")
    plt.ylabel("Average Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("lr_optimization.png")
    
    print("\nFinal Performance (Last 100 Eps):")
    for lr, score in results.items():
        print(f"LR {lr}: {score:.2f}")

if __name__ == "__main__":
    main()
