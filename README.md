# Reinforcement Learning for Agentic AI Systems: Ada (Dewey Framework)

![Status](https://img.shields.io/badge/Status-Complete-success)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![Framework](https://img.shields.io/badge/Framework-Dewey-orange)

## 📌 Project Overview
This project implements **Ada**, an "Adaptive Tutorial Agent" based on the Humanitarians.AI **Dewey Framework**. Unlike standard rule-based educational chatbots, Ada utilizes **Reinforcement Learning (Policy Gradients / REINFORCE)** to learn optimal teaching strategies through trial-and-error interactions with a simulated student environment.

The agent aims to balance two competing objectives:
1.  **Maximize Knowledge Gain**: Ensuring the student actually learns the material.
2.  **Maintain Engagement**: Preventing the student from becoming frustrated and quitting.

---

## 🚀 Key Features
*   **Reinforcement Learning Brain**: Implements the REINFORCE algorithm (Monte Carlo Policy Gradient) from scratch using PyTorch. learned to optimize a complex reward function.
*   **Custom Gymnasium Environment**: `StudentEnv` simulates realistic student dynamics, including frustration, learning curves, and topic difficulty.
*   **Ethical Guardrails**: Includes a hard-coded safety layer that overrides the AI Model if student engagement drops below a critical threshold (Burnout Protection).
*   **Transfer Learning**: Demonstrated capability to adapt from "Standard" students to "Difficult" students without retraining from scratch.

---

## 📂 Project Structure
```
.
├── PROJECT_EXPLANATION.md   # Non-technical explanation script (for video)
├── README.md                # This file
├── TECHNICAL_REPORT.md      # Full Technical Report (Markdown)
├── Technical_Report.docx    # Full Technical Report (MS Word)
├── comparison_plot.png      # Plot: Ada vs Baselines
├── learning_curve.png       # Plot: Training Performance
├── transfer_learning_plot.png # Plot: Adaptation to Hard Students
├── requirements.txt         # Dependencies
├── src/
│   ├── dewey/
│   │   ├── agents/
│   │   │   └── ada.py       # Ada Agent (Controller + Guardrails)
│   │   └── envs/
│   │       └── student_env.py # Student Simulation (Gymnasium)
│   └── rl/
│       └── policy_gradient.py # REINFORCE Algorithm Implementation
└── experiments/
    ├── train_ada.py         # Main Training Script
    ├── compare_baselines.py # Baseline Comparison Script
    ├── optimize_lr.py       # Hyperparameter Tuning Script
    └── transfer_learning.py # Transfer Learning Script
```

---

## 🛠️ Installation

1.  **Clone/Download** this repository.
2.  **Create a Virtual Environment** (Recommended):
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```
3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

---

## ⚡ How to Run

### 1. Train the Agent (Standard)
To train Ada from scratch for 2000 episodes:
```bash
python -m experiments.train_ada
```
*Output*: Generates `learning_curve.png` and `training_report.txt`.

### 2. Run Comparative Analysis
To see how Ada compares against "Random" and "Heuristic" baselines:
```bash
python -m experiments.compare_baselines
```
*Output*: Generates `comparison_plot.png`.

### 3. Run Transfer Learning Experiment
To test Ada's adaptation to "Difficult" students:
```bash
python -m experiments.transfer_learning
```
*Output*: Generates `transfer_learning_plot.png`.

---

## 📊 Results Summary

### Learning Performance
The agent successfully learned to avoid "Frustration Traps" (giving hints when the student isn't ready) and maximized the use of clear explanations.
![Learning Curve](learning_curve.png)

### Comparative Analysis
| Agent Type | Avg Prediction | Efficiency |
| :--- | :--- | :--- |
| Random Bot | ~15.7 | Low |
| Heuristic Bot | ~18.5 | Medium |
| **Ada (RL)** | **~33.7** | **High** |

**Conclusion**: The RL approach provided a **~80% improvement** over the heuristic baseline by dynamically adjusting to specific student states rather than following a rigid rule.

---

## ⚖️ Ethical Considerations
Educational AI carries the risk of prioritizing metrics (test scores) over student well-being (mental health).
*   **Risk**: An agent might learn that "Stress = High Performance" and relentlessly quiz a student.
*   **Solution**: We implemented **Engagement Guardrails**. If `Engagement < 0.2`, the agent engages a "Relief Protocol" (giving the answer to reduce load), ignoring the RL policy's desire to quiz.

---

## 📝 Credits
*   **Author**: Sonal Takalikar
*   **Course**: Reinforcement Learning for Agentic AI Systems
*   **Date**: December 2025
*   **Framework Reference**: [Humanitarians.AI/Dewey](https://github.com/Humanitariansai/Dewey)
