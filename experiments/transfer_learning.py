import numpy as np
import matplotlib.pyplot as plt
from src.dewey.envs.student_env import StudentEnv
from src.dewey.agents.ada import AdaAgent
import torch

def train_phase(agent, env, episodes, phase_name):
    print(f"Starting Phase: {phase_name}")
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
    # Phase 1: Train on Standard Student
    env_std = StudentEnv(difficulty_mode="standard")
    ada = AdaAgent(learning_rate=0.005)
    
    rewards_p1 = train_phase(ada, env_std, episodes=800, phase_name="Standard Training")
    
    # Phase 2: Transfer to Hard Student (Zero-shot then adapt)
    env_hard = StudentEnv(difficulty_mode="hard")
    
    rewards_p2 = train_phase(ada, env_hard, episodes=800, phase_name="Transfer to Hard Student")
    
    # Prepare Plot
    all_rewards = rewards_p1 + rewards_p2
    
    # Smoothing
    window = 50
    smooth_rewards = np.convolve(all_rewards, np.ones(window)/window, mode='valid')
    
    plt.figure(figsize=(12, 6))
    plt.plot(smooth_rewards)
    
    # Mark the transition
    transition_pt = 800 - window + 1
    plt.axvline(x=transition_pt, color='r', linestyle='--', label='Environment Change (Standard -> Hard)')
    
    plt.title("Transfer Learning: Adaptation to Difficult Student")
    plt.xlabel("Episodes")
    plt.ylabel("Reward")
    plt.legend()
    plt.savefig("transfer_learning_plot.png")
    print("Saved transfer_learning_plot.png")

if __name__ == "__main__":
    main()
