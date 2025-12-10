import numpy as np
import matplotlib.pyplot as plt
from src.dewey.envs.student_env import StudentEnv
from src.dewey.agents.ada import AdaAgent
import torch
import os

def run_training(num_episodes=2000):
    env = StudentEnv()
    agent = AdaAgent(learning_rate=0.005)
    
    rewards_history = []
    
    # Store "Pre-training" demo
    print("Capturing Pre-Training Behavior...")
    pre_train_log = run_demo_episode(env, agent, "Pre-Training")
    
    print(f"Starting Training for {num_episodes} episodes...")
    
    for ep in range(num_episodes):
        state, _ = env.reset()
        ep_reward = 0
        done = False
        
        while not done:
            # Decide action
            action_idx, _ = agent.decide_action(state)
            
            # Take action
            next_state, reward, terminated, truncated, _ = env.step(action_idx)
            done = terminated or truncated
            
            # Store reward
            agent.learn(reward)
            
            state = next_state
            ep_reward += reward
            
        # Update Policy
        agent.end_episode()
        rewards_history.append(ep_reward)
        
        if (ep + 1) % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            print(f"Episode {ep+1}/{num_episodes} - Avg Reward: {avg_reward:.2f}")
            
    # Store "Post-training" demo
    print("Capturing Post-Training Behavior...")
    post_train_log = run_demo_episode(env, agent, "Post-Training")
    
    # Save Plot
    plt.figure(figsize=(10, 5))
    plt.plot(rolling_average(rewards_history, window=50))
    plt.title("Ada Learning Curve (Moving Average)")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.savefig("learning_curve.png")
    print("Saved learning_curve.png")
    
    return pre_train_log, post_train_log

def rolling_average(data, window):
    return np.convolve(data, np.ones(window)/window, mode='valid')

def run_demo_episode(env, agent, title):
    state, _ = env.reset()
    done = False
    log = [f"--- {title} ---"]
    total_reward = 0
    
    steps = 0
    while not done and steps < 10: # Limit logs
        steps += 1
        action_idx, action_name = agent.decide_action(state)
        # We need to temporarily turn off exploration for demo? 
        # Actually REINFORCE is stochastic, so we just sample. 
        # A trained agent should have high prob for good actions.
        
        next_state, reward, terminated, truncated, _ = env.step(action_idx)
        done = terminated or truncated
        
        log.append(f"State: [Know: {state[0]:.2f}, Eng: {state[1]:.2f}, Diff: {state[2]:.2f}] -> Action: {action_name} -> Reward: {reward:.2f}")
        total_reward += reward
        state = next_state
        
    log.append(f"Total Reward: {total_reward:.2f}")
    return "\n".join(log)

if __name__ == "__main__":
    pre_log, post_log = run_training()
    
    with open("training_report.txt", "w") as f:
        f.write(pre_log + "\n\n")
        f.write(post_log + "\n")
        
    print("Saved training_report.txt")
