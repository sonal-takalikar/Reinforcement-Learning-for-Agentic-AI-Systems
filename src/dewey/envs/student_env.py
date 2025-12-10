import gymnasium as gym
from gymnasium import spaces
import numpy as np

class StudentEnv(gym.Env):
    """
    Simulates a student learning Calculus with Ada (the agent).
    
    State Space (Box(3,)):
        [0]: Student Knowledge Level (0.0 - 1.0)
        [1]: Student Engagement/Motivation (0.0 - 1.0)
        [2]: Current Topic Difficulty (0.0 - 1.0)
        
    Action Space (Discrete(4)):
        0: EXPLAIN_CONCEPT (Standard explanation)
        1: GIVE_HINT (Socratic method, low immediate help, high long term gain if engaged)
        2: GIVE_ANSWER (Direct solve, boosts immediate correct, hurts long term retention)
        3: QUIZ (Check understanding, difficult for student)
        
    Reward:
        Change in Knowledge + Engagement Bonus
    """
    
    def __init__(self, difficulty_mode="standard"):
        super(StudentEnv, self).__init__()
        
        self.difficulty_mode = difficulty_mode
        # Actions: Explain, Hint, Answer, Quiz
        self.action_space = spaces.Discrete(4)
        
        # Observation: Knowledge, Engagement, Topic Difficulty
        self.observation_space = spaces.Box(low=0, high=1, shape=(3,), dtype=np.float32)
        
        self.state = None
        self.steps_taken = 0
        self.max_steps = 50 

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Initialize student based on difficulty
        if self.difficulty_mode == "hard":
            # Hard student: Lower initial knowledge, lower initial engagement, harder topics
            k_init = np.random.uniform(0.0, 0.1)
            e_init = np.random.uniform(0.3, 0.6)
            d_init = np.random.uniform(0.6, 0.9)
        else:
            # Standard student
            k_init = np.random.uniform(0.1, 0.3)
            e_init = np.random.uniform(0.5, 0.9) 
            d_init = np.random.uniform(0.3, 0.8)
            
        self.state = np.array([k_init, e_init, d_init], dtype=np.float32)
        
        self.steps_taken = 0
        return self.state, {}

    def step(self, action):
        self.steps_taken += 1
        knowledge, engagement, difficulty = self.state
        
        reward = 0
        
        # Dynamics Modifiers based on profile
        frustration_mult = 2.0 if self.difficulty_mode == "hard" else 1.0
        learning_mult = 0.5 if self.difficulty_mode == "hard" else 1.0
        
        # 0: EXPLAIN_CONCEPT
        if action == 0:
            # Good for general learning, small engagement boost
            k_gain = 0.05 * engagement * (1.0 - difficulty * 0.5) * learning_mult
            e_gain = 0.02
        
        # 1: GIVE_HINT (Socratic)
        elif action == 1:
            # High learning gain IF engagement is high. Frustrating if knowledge is low.
            if knowledge > difficulty * 0.5 and engagement > 0.4:
                k_gain = 0.10 * learning_mult # High gain!
                e_gain = 0.05
            else:
                k_gain = 0.01
                e_gain = -0.10 * frustration_mult # Frustration
        
        # 2: GIVE_ANSWER
        elif action == 2:
            # No learning, but maybe saves excitement if stuck?
            k_gain = 0.0
            e_gain = 0.05 # Relief (Hard students like answers more?)
            
        # 3: QUIZ
        elif action == 3:
            # Tests knowledge. 
            success_prob = knowledge / (difficulty + 0.1)
            is_success = np.random.random() < success_prob
            
            if is_success:
                k_gain = 0.05 * learning_mult # Reinforcement
                e_gain = 0.10 # Confidence boost
                reward += 1.0 # Bonus reward for success
            else:
                k_gain = 0.01
                e_gain = -0.15 * frustration_mult # Failure hurts motivation
                reward -= 0.5

        # Update State
        knowledge = np.clip(knowledge + k_gain, 0, 1)
        engagement = np.clip(engagement + e_gain, 0, 1)
        
        # Topic difficulty drifts slightly or changes
        if np.random.random() < 0.2:
            difficulty = np.random.uniform(0.3, 0.8) # New sub-topic
            
        self.state = np.array([knowledge, engagement, difficulty], dtype=np.float32)
        
        # Main Reward Structure
        # We want to maximize knowledge gain while keeping engagement high
        reward += k_gain * 10.0 + engagement * 0.5
        
        terminated = False
        if knowledge > 0.95 or engagement < 0.1 or self.steps_taken >= self.max_steps:
            terminated = True
            
        return self.state, reward, terminated, False, {}

    def render(self):
        print(f"Step {self.steps_taken}: K={self.state[0]:.2f}, E={self.state[1]:.2f}, Diff={self.state[2]:.2f}")
