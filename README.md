# MountainCar — Q-Learning & Reinforcement Learning

An Advanced Machine Learning project (ESPRIT, 4DAS): teach an agent to drive an under-powered car up a hill using only trial and error.

## The problem

A car sits in a valley and must reach the flag on the right hill. Its engine is too weak to climb directly, so it has to **swing back first to build momentum**. The reward is −1 per step, with no positive signal until the goal is reached.

| | |
|---|---|
| Environment | Gymnasium `MountainCar-v0` (and `MountainCarContinuous-v0` for TD3) |
| Observation | position, velocity |
| Actions | push left, do nothing, push right |
| Episode limit | 200 steps |

## Goals

Four axes, each business objective paired with a data science objective:

| Axis | Business objective | Data science objective |
|---|---|---|
| 01 | **Reproduction**: verify the paper's results | **Paper's model**: same settings, results compared |
| 02 | **Improvement**: succeed more often, learn faster | **Optimisation**: discretization, hyperparameters, exploration |
| 03 | **New approaches**: study other methods | **Deep RL**: DQN, PPO; TD3 for continuous actions |
| 04 | **Comparison**: choose the best solution | **Evaluation**: performance, convergence, stability, cost |

Broken down step by step (BO *k* maps to DSO *k*):

| Stage | # | Business objective (BO) | Data science objective (DSO) |
|---|---|---|---|
| **Reproduce the paper** | 1 | Analyse the influence of future rewards | Analyse the discount factor (γ) |
| | 2 | Analyse the influence of exploration | Analyse epsilon (ε) |
| | 3 | Analyse the influence of learning speed | Analyse the learning rate (α) |
| | 4 | Analyse the influence of how exploration evolves | Analyse the decay rate |
| **Improve the agent** | 5 | Improve learning efficiency | Optimise the learning rate |
| | 6 | Better account for future consequences | Optimise the discount factor |
| **Raise the difficulty** | 7 | Improve exploration capacity | Optimise epsilon |
| | 8 | Improve the progressive learning strategy | Optimise the decay rate |
| | 9 | Explore new intelligent learning methods | Develop Deep Reinforcement Learning models |
| **Decide** | 10 | Simulate a new environment | Evaluate and compare the solutions |

Success means an average reward ≥ −110 and a success rate ≥ 90 % at evaluation (ε = 0), reported as mean ± standard deviation over several seeds.

## Reference

*Modelling a Reinforcement Learning Agent for Mountain Car Problem Using Q-Learning With Tabular Discretization*, MysuruCon 2022 — [10.1109/mysurucon55714.2022.9972352](https://doi.org/10.1109/mysurucon55714.2022.9972352)

## Contents

- [`MountainCar_RL_QLearning.ipynb`](MountainCar_RL_QLearning.ipynb) — notebook (currently: Business Understanding, Data Acquisition, reproduction of the paper's results, a DQN baseline and its hyperparameter search)
  - Section 3 reproduces experiments 1, 2, 3 and 5 of the paper's Table II, each against the base configuration, with 20 seeds per configuration (≈ 45 min on CPU)
  - Section 4 trains a Deep Q-Network with the RL-Baselines3-Zoo settings on 3 seeds (300,000 steps each) and scores the best network on 1,000 test episodes (≈ 15 min on CPU, needs PyTorch)
  - Section 5 searches the DQN hyperparameters with Optuna (20 trials) and retrains the best settings on the same seeds and test episodes (≈ 1 h 45 on CPU, needs Optuna)
- `results_exp1_2_3_5/` — created by section 3 (git-ignored): training curves, scores per seed, figures and the summary table
- `results_dqn/` — created by sections 4 and 5 (git-ignored): best networks, checkpoints, training and evaluation traces, Optuna study, test scores per seed
- `data/` — created when the notebook runs (git-ignored): random and heuristic transitions, episode summaries, and the paper's Table II. Fixed seeds regenerate the data exactly.

## Method

Follows the Team Data Science Process (TDSP): Business Understanding → Data Understanding → Modeling → Deployment → Customer Acceptance.
