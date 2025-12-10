import numpy as np
import matplotlib.pyplot as plt
from src.dewey.envs.student_env import StudentEnv
from src.dewey.agents.ada import AdaAgent
import torch

class RandomAgent:
    def decide_action(self, state):
        return np.random.randint(0, 4), "RANDOM"

class HeuristicAgent:
    """Always explains, unless engagement is very low."""
    def decide_action(self, state):
        # State: [Know, Eng, Diff]
        if state[1] < 0.3:
            return 2, "GIVE_ANSWER" # Relief
        return 0, "EXPLAIN" # Explaining is generally good

def evaluate(agent, env, episodes=100):
    rewards = []
    for _ in range(episodes):
        state, _ = env.reset()
        ep_reward = 0
        done = False
        while not done:
            action_idx, _ = agent.decide_action(state)
            state, reward, terminated, truncated, _ = env.step(action_idx)
            ep_reward += reward
            done = terminated or truncated
        rewards.append(ep_reward)
    return np.mean(rewards), np.std(rewards)

def main():
    env = StudentEnv()
    
    # 1. Random Baseline
    random_agent = RandomAgent()
    rand_mean, rand_std = evaluate(random_agent, env, episodes=500)
    print(f"Random Agent: {rand_mean:.2f} +/- {rand_std:.2f}")
    
    # 2. Heuristic Baseline
    heuristic_agent = HeuristicAgent()
    heur_mean, heur_std = evaluate(heuristic_agent, env, episodes=500)
    print(f"Heuristic Agent: {heur_mean:.2f} +/- {heur_std:.2f}")
    
    # 3. Trained Ada
    ada = AdaAgent()
    # Train Ada freshly (or load if we had a saved one, but let's show learning curve vs baselines)
    print("Training Ada for Comparison...")
    ada_rewards = []
    
    # Training Loop
    episodes = 1000
    for ep in range(episodes):
        state, _ = env.reset()
        ep_reward = 0
        done = False
        while not done:
            action_idx, _ = ada.decide_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action_idx)
            ada.learn(reward)
            state = next_state
            ep_reward += reward
            done = terminated or truncated
        ada.end_episode()
        ada_rewards.append(ep_reward)
        
    ada.save("ada_model.pth")
    
    # Smoothing Ada curve
    window = 50
    ada_smooth = np.convolve(ada_rewards, np.ones(window)/window, mode='valid')
    
    # Plotting
    plt.figure(figsize=(10, 6))
    
    # Baselines (Horizontal lines)
    plt.axhline(y=rand_mean, color='r', linestyle='--', label=f'Random Baseline ({rand_mean:.1f})')
    plt.axhline(y=heur_mean, color='g', linestyle='--', label=f'Heuristic Baseline ({heur_mean:.1f})')
    
    # Ada
    plt.plot(ada_smooth, color='b', label='Ada (RL Agent)')
    
    plt.title("Comparative Analysis: Ada vs Baselines")
    plt.xlabel("Training Episodes")
    plt.ylabel("Average Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("comparison_plot.png")
    print("Saved comparison_plot.png")

if __name__ == "__main__":
    main()
