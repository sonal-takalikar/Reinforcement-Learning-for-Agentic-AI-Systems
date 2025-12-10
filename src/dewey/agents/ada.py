import numpy as np
from src.rl.policy_gradient import PolicyGradientAgent

class DeweyAgent:
    """Base class for Dewey Agents."""
    def __init__(self, name, role):
        self.name = name
        self.role = role
    
    def act(self, observation):
        raise NotImplementedError

class AdaAgent(DeweyAgent):
    """
    Ada: Calculus Tutorial Agent.
    Uses Reinforcement Learning to optimize teaching interactions.
    """
    def __init__(self, learning_rate=0.002):
        super().__init__("Ada", "Calculus Tutor")
        
        # State: [Knowledge, Engagement, Difficulty] -> 3 dimensions
        # Actions: [Explain, Hint, Solve, Quiz] -> 4 dimensions
        self.rl_brain = PolicyGradientAgent(state_dim=3, action_dim=4, lr=learning_rate)
        
        self.action_map = {
            0: "EXPLAIN_CONCEPT",
            1: "GIVE_HINT",
            2: "GIVE_ANSWER",
            3: "QUIZ_STUDENT"
        }
    
    def decide_action(self, student_state):
        """
        Takes in the student state (numpy array) and returns 
        (action_index, action_name).
        
        ETHICAL GUARDRAILS:
        If student engagement is critically low (< 0.2), we MUST intervene 
        to prevent burnout, regardless of what the RL model thinks.
        We will force a "Relief" action (Give Answer) to lower stress.
        """
        knowledge, engagement, difficulty = student_state
        
        # --- Ethical Guardrail ---
        if engagement < 0.2:
            # Override RL: Safety Intervention
            return 2, "GIVE_ANSWER (SAFETY INTERVENTION)"
        # -------------------------
        
        action_idx = self.rl_brain.select_action(student_state)
        return action_idx, self.action_map[action_idx]
    
    def learn(self, reward):
        """
        Passes reward to RL brain.
        """
        self.rl_brain.store_reward(reward)
        
    def end_episode(self):
        """
        Triggers policy update at end of episode.
        """
        self.rl_brain.update_policy()
        
    def save(self, path):
        self.rl_brain.save_model(path)
        
    def load(self, path):
        self.rl_brain.load_model(path)
