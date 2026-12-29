<div align="center">

# MountainCar: from Q-Learning to Deep RL

**Teaching an under-powered car to climb a hill by trial and error:<br>reproducing a published Q-Learning study, then going further with deep reinforcement learning.**

<img src="https://gymnasium.farama.org/_images/mountain_car.gif" alt="The MountainCar environment: a small car swings back and forth in a valley to reach the flag on the right hill" width="520">

<sub>The <code>MountainCar-v0</code> environment. Animation: <a href="https://gymnasium.farama.org/environments/classic_control/mountain_car/">Gymnasium documentation</a>, Farama Foundation.</sub>

[![Test and deploy](https://github.com/YoussefAbbes/notebook-dynamika-Q-Learning/actions/workflows/deploy.yml/badge.svg?branch=deployment)](https://github.com/YoussefAbbes/notebook-dynamika-Q-Learning/actions/workflows/deploy.yml)

[**Notebook**](MountainCar_RL_QLearning.ipynb) · [**Live page**](https://mountaincar.dynamikahost.homesvr.cloud) · [**Pipeline code**](https://github.com/YoussefAbbes/notebook-dynamika-Q-Learning/tree/deployment) · [**Reference paper**](https://doi.org/10.1109/MysuruCon55714.2022.9972352)

*Advanced Machine Learning project · ESPRIT · 4DAS · Project 3: Q-Learning*

</div>

---

## Highlights

| | Finding |
|:-:|---|
| 🏆 | **PPO scores best on the original hill: −97.70 ± 0.03**, with 100 % success and about 4 minutes per training on a CPU. The best drives found by a wide search score −97.61. |
| 🧠 | **Networks learn from far less experience than tables:** 0.3–0.5 million steps per training, against 28–138 million for the Q-tables. |
| 🔁 | **The paper's curves are reproducible (within about 7 points), but its headline −108 is not an end result.** It appears on none of the paper's own curves. We reach it only as the *best moment* of a training. |
| 🎯 | **A tie-breaking detail may explain the paper's −200 for γ = 0.55.** If nearly equal Q-values count as ties, the agent drives at random and never reaches the flag. |
| ⚖️ | **With equal budgets, tuning does not improve the best Q-table.** It does make short trainings end about 14 points higher. |
| 🗺️ | **On unseen 2D tracks, only PPO beats a hand-written rule on average.** After training on varied tracks, it needs 1.185× the steps of a near-perfect driver, down from 1.533×. |
| 🚦 | **A live pipeline** watches the model in service, raises an alarm when the tracks change, and promotes a new model only if it is measurably better. |

## Contents

- [The problem](#the-problem)
- [Objectives](#objectives)
- [Method](#method)
- [Results](#results)
  - [Final ranking](#final-ranking)
  - [BO1: Q-Learning baseline](#bo1-q-learning-baseline)
  - [BO2: reproducing the paper](#bo2-reproducing-the-paper)
  - [BO3: improving the tables](#bo3-improving-the-tables)
  - [BO4: deep reinforcement learning](#bo4-deep-reinforcement-learning)
  - [Stability](#stability)
  - [What the agents learned](#what-the-agents-learned)
- [Beyond the objectives](#beyond-the-objectives)
- [Deployment](#deployment)
- [Customer acceptance](#customer-acceptance)
- [Installation and usage](#installation-and-usage)
- [Repository structure](#repository-structure)
- [Limits and next steps](#limits-and-next-steps)
- [References](#references)

---

## The problem

A car sits in a valley and must reach the flag on the right hill. **Its engine is too weak to climb directly**, so it must first drive *away* from the goal to build momentum.

The reward is −1 per step, with no positive signal before the flag. That makes exploration the hard part: over 100 episodes, a random driver reached the flag **0 times**.

```mermaid
flowchart LR
    A["<b>Agent</b><br/>chooses a push"] -- "action: left, none or right" --> E["<b>Environment</b><br/>physics of the hill"]
    E -- "position, velocity, reward −1" --> A
    E --> F(["Flag reached, or 200 steps"])
```

The task is a Markov Decision Process:

| | Meaning | In `MountainCar-v0` |
|:-:|---|---|
| S | states | position from −1.2 to 0.6, velocity from −0.07 to 0.07 |
| A | actions | push left · no force · push right |
| P | transitions | deterministic physics of the hill |
| R | reward | −1 per step until the flag (position ≥ 0.5) |
| γ | discount | 0.99 in the baseline |

An episode stops after 200 steps. That limit is a **truncation**, not an arrival, so learning continues to bootstrap there. Gymnasium calls the task **solved at a mean reward of −110**.

## Objectives

| | Business objective | Data science objective | Notebook |
|:-:|---|---|:-:|
| **BO1** | Establish a baseline for MountainCar | Train and evaluate a Q-Learning agent | §3.2 |
| **BO2** | Assess the reproducibility of published results | Reproduce and compare the paper's experiments | §3.3 |
| **BO3** | Improve tabular learning performance | Optimize Q-Learning and evaluate SARSA variants | §3.4 |
| **BO4** | Explore the effectiveness of deep RL | Train and compare DQN-based methods and PPO | §3.5 |

Models are judged on three criteria, without exploration (ε = 0) and over several training seeds:

- **Mean reward:** closer to 0 is better; −110 or better counts as solved.
- **Success rate:** share of episodes that reach the flag within 200 steps.
- **Mean steps:** length of an episode, here equal to minus the reward.

---

## Method

The project follows the **Team Data Science Process (TDSP)**.

```mermaid
flowchart LR
    B["<b>1. Business<br/>understanding</b>"] --> D["<b>2. Data</b><br/>100 random episodes<br/>12 × 12 grid"]
    D --> M["<b>3. Modeling</b><br/>BO1 to BO4<br/>10 methods, 38 models"]
    M --> P["<b>4. Deployment</b><br/>live pipeline"]
    P --> C["<b>5. Customer<br/>acceptance</b>"]
```

### Data

There is no dataset to download: **the agent creates its data by driving**. Each step gives one transition *(state, action, reward, next state)*. We first collect 100 random episodes (20,000 steps) and run six quality checks.

Tabular agents then read the state through a 12 × 12 grid: 144 cells and 432 Q-values. The tuned Q-Learning agent uses a 16 × 16 grid. Neural agents read position and velocity directly.

### The ten methods

All tabular methods share one update rule and differ only in their **target**:

$$Q(s,a) \leftarrow Q(s,a) + \alpha \left[ \text{target} - Q(s,a) \right]$$

| Method | Target, or main idea | Type |
|---|---|---|
| **Q-Learning** (paper settings, and tuned) | r + γ · best Q-value in the next state | table, off-policy |
| **SARSA** | r + γ · Q-value of the action actually taken next | table, on-policy |
| **Expected SARSA** | r + γ · average Q-value under the current policy | table, on-policy |
| **DQN** (published settings, and tuned) | a network replaces the table; past steps are replayed | network, off-policy |
| **Double DQN** | reduces over-estimated Q-values | network, off-policy |
| **Double DQN + PER** | replays surprising steps more often | network, off-policy |
| **Dueling Double DQN + PER + N-step** | separates the value of a state from that of an action, and uses several rewards at once | network, off-policy |
| **PPO** | learns the policy directly, with small, clipped updates | network, on-policy |

### Evaluation protocol

Every model in the final ranking is scored on the same 1,000 test starts, which are **never used for training, tuning or model selection**.

```mermaid
flowchart LR
    T["<b>Training</b><br/>random starts"] --> V["<b>Validation</b><br/>50 to 200 fixed starts<br/>choose the best version"]
    V --> S["<b>Test</b><br/>1,000 fixed starts<br/>final score only"]
```

| Use | Starts | Purpose |
|---|---|---|
| Training | random between −0.6 and −0.4 | learning |
| Tuning, tabular methods | 50 starts (seeds from 900,000) | hyperparameter search |
| Tuning, Dueling and PPO | the first 50 validation starts | hyperparameter search |
| Validation | 50 to 200 starts (seeds from 1,500,000) | choosing the best version of each training |
| **Test** | **1,000 starts** (seeds from 2,000,000) | **final score only** |

BO2 follows the paper instead: it does not select a best version, and scores each final policy on its own 100 starts.

Several methods get worse late in training, so we report both the **best version** (highest validation score) and the **last version**.

> [!NOTE]
> The physics is re-implemented with **Numba**, so 1,000,000 tabular episodes take about 1.3 minutes. The compiled physics is compared with Gymnasium, and saved Q-tables are replayed to confirm their scores.

---

## Results

### Final ranking

**10 methods, 38 trained models, the same 1,000 test starts.** The chart shows how many extra steps each method needs, on average, compared with the best drives found by a wide search (97.61 steps).

```mermaid
---
config:
  xyChart:
    width: 860
    height: 440
  themeVariables:
    xyChart:
      plotColorPalette: "#2a78d6"
---
xychart-beta horizontal
    title "Extra steps above the best drives found (lower is better)"
    x-axis ["PPO: 0.09", "Dueling + PER + N-step: 0.66", "DQN optimized: 0.67", "Double DQN: 1.30", "Q-Learning (paper): 4.80", "Double DQN + PER: 9.85", "DQN (published): 10.66", "SARSA: 11.88", "Q-Learning optimized: 12.22", "Expected SARSA: 16.15"]
    y-axis "Extra steps per episode" 0 --> 18
    bar [0.09, 0.66, 0.67, 1.30, 4.80, 9.85, 10.66, 11.88, 12.22, 16.15]
```

| # | Method | Trainings | Mean test reward | SD between trainings | Worst training | Flag reached | Experience (M steps) | Time per training |
|:-:|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 🥇 | **PPO** | 3 | **−97.70** | **0.03** | −97.72 | 100 % | 0.40 | 4.1 min |
| 🥈 | Dueling Double DQN + PER + N-step | 3 | −98.27 | 0.82 | −99.22 | 100 % | 0.50 | 19.6 min |
| 🥉 | DQN optimized | 3 | −98.28 | 0.46 | −98.76 | 100 % | 0.30 | 8.2 min |
| 4 | Double DQN | 3 | −98.91 | 0.47 | −99.44 | 100 % | 0.30 | 8.6 min |
| 5 | Q-Learning (paper settings) | 5 | −102.41 | 1.93 | −105.42 | 99.9 % | 137.50 | 1.3 min |
| 6 | Double DQN + PER | 3 | −107.46 | 15.73 | −125.62 | 97.1 % | 0.30 | 9.4 min |
| 7 | DQN (published settings) | 3 | −108.27 | 9.20 | −118.71 | 100 % | 0.30 | 8.0 min |
| 8 | SARSA | 5 | −109.49 | 13.91 | −133.62 | 100 % | 28.41 | 1.8 min |
| 9 | Q-Learning optimized | 5 | −109.83 | 9.13 | −124.07 | 100 % | 30.04 | 2.0 min |
| 10 | Expected SARSA | 5 | −113.76 | 15.48 | −140.25 | 99.6 % | 29.49 | 1.7 min |

**How to read it:**

- **The top four cannot be separated** with 3 seeds each.
- **Q-Learning with the paper settings is 5th thanks to a larger budget:** 1,000,000 episodes and 100 saved versions, against 200,000 episodes and 10 versions for the other tables.
- **Double DQN + PER is held back by one training** that stalled at −125.62. Its two others reach about −98.

### BO1: Q-Learning baseline

12 × 12 grid, α = 0.008, γ = 0.99, ε = 0.01. We read the paper's "decay = 100" as an exponential decay of α, from 0.008 down to 0.0001, over 100,000 episodes. Five seeds train for 1,000,000 episodes each.

| Seed | Best version (episode) | Best, validation | Last, validation | Best, **test** | Success |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 42 | 60,000 | −102.30 | −151.28 | −101.50 | 100 % |
| 43 | 80,000 | −102.26 | −139.66 | −103.25 | 99.7 % |
| 44 | 190,000 | −106.22 | −149.46 | −105.42 | 100 % |
| 45 | 950,000 | −101.62 | −102.46 | −100.98 | 100 % |
| 46 | 970,000 | −102.06 | −104.06 | −100.92 | 100 % |

**Result: −102.41 ± 1.93 on test**, but the last versions drift to **−129.38 ± 24.26** on validation.

> [!IMPORTANT]
> This −102.41 is **not comparable** with the paper's −108. The budget is different, the decay is our own reading, and we keep the best of 100 versions.

### BO2: reproducing the paper

The paper reports five Q-Learning settings, but not its decay formula, its scoring rule or its number of seeds. We ran **20 trainings of 450,000 episodes per setting** and stated every assumption.

| Setting | Paper, Table II | Paper, end of curve (by eye) | **Ours, last 50,000 episodes** | Gap to the curve |
|---|:-:|:-:|:-:|:-:|
| Base (experiment 4) | −108 | −143 | **−141.4 ± 5.9** | +1.6 |
| Experiment 1: γ = 0.55 | −200 | −195 | **−195.7 ± 2.7** | −0.7 |
| Experiment 2: ε = 0.10 | −166 | −166 | **−159.0 ± 1.1** | +7.0 |
| Experiment 3: α = 0.05 | −164 | −147 | **−150.7 ± 2.0** | −3.7 |
| Experiment 5: decay = 10 | −109 | −136 | **−139.9 ± 5.2** | −3.9 |

- ✅ **The curves match within about 7 points.**
- ❌ **Table II's −108 and −109 appear on none of the paper's curves.** We reach them only as the *best 100 episodes in a row* (−108.9 and −109.4 after 50,000 episodes).
- 🔍 **Experiment 1 may come down to tie-breaking.** With γ = 0.55, distant Q-values differ by about 0.000006. With `np.isclose` they become ties, the agent drives at random, and the score falls to exactly −200.
- 📐 **The grid matters less than the settings.** A 19 × 15 grid raises the scores by 1.7 to 10.2 points.
- 🎲 **One seed proves little.** The final policy of the base setting ranges from −174.2 to −102.6 across 20 seeds.

<details>
<summary><b>Our assumptions</b></summary>

<br>

| Element | Our choice | Status |
|---|---|---|
| Grid and length | 12 × 12, 450,000 episodes | stated in the paper / read from figures 3 to 7 |
| Decay | `max(floor, min(1, 1 − log₁₀((t + 1) / decay)))` | assumed |
| Ties between actions | random choice (10⁻¹²); `np.isclose` also tested | assumed |
| Score | last 50,000 training episodes, plus the final policy on 100 starts | assumed |

</details>

### BO3: improving the tables

We compared six grids (3 seeds each), then tuned eight parameters with Optuna for Q-Learning, SARSA and Expected SARSA. To judge the tuning fairly, we ran an **equal-conditions comparison** of 240 trainings with the same seeds, starts and budget.

| Episodes | Method | Seeds | Best version | Last version |
|:-:|---|:-:|:-:|:-:|
| 200,000 | Q-Learning, paper settings | 40 | −107.7 ± 8.2 | −135.8 ± 24.6 |
| 200,000 | Q-Learning, tuned | 40 | −108.4 ± 5.4 | **−121.9 ± 16.3** |
| 200,000 | SARSA, tuned | 40 | −107.9 ± 9.0 | **−121.8 ± 14.1** |
| 200,000 | Expected SARSA, tuned | 40 | −112.9 ± 10.8 | −129.8 ± 18.7 |
| 1,000,000 | Q-Learning, paper settings | 20 | −103.1 ± 2.6 | −131.0 ± 25.1 |
| 1,000,000 | Q-Learning, tuned | 20 | −102.7 ± 1.3 | −128.6 ± 18.5 |
| 1,000,000 | SARSA, tuned | 20 | −106.8 ± 7.1 | −117.5 ± 13.4 |
| 1,000,000 | Expected SARSA, tuned | 20 | −106.2 ± 5.8 | −134.1 ± 24.8 |

**Result: tuning does not improve the best version.** At 200,000 episodes, it does raise the *last* version of Q-Learning and SARSA by about 14 points (the 95 % intervals exclude zero). At 1,000,000 episodes, no gain is clear.

### BO4: deep reinforcement learning

Five DQN variants and PPO, three seeds each.

| Method | Mean test reward | Steps per training | Time per training | Hardware | Tuning trials (completed / started) | Tuning time |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| DQN (RL Zoo settings) | −108.27 | 300,000 | 8.0 min | GPU | none | none |
| DQN optimized | −98.28 | 300,000 | 8.2 min | GPU | 17 / 20 | 166 min |
| Double DQN | −98.91 | 300,000 | 8.6 min | GPU | same study | same study |
| Double DQN + PER | −107.46 | 300,000 | 9.4 min | GPU | same study | same study |
| Dueling Double DQN + PER + N-step | −98.27 | 500,000 | 19.6 min | GPU | 10 / 12 | 109 min |
| **PPO** | **−97.70** | 400,000 | **4.1 min** | **CPU** | 7 / 15 | **11 min** |

**Result: tuning takes DQN from −108.27 to −98.28.** PPO, Dueling and tuned DQN are nearly tied; PPO is the cheapest and the most regular of the three.

### Stability

How many points does each method lose between its best version and the end of training?

```mermaid
---
config:
  xyChart:
    width: 860
    height: 440
  themeVariables:
    xyChart:
      plotColorPalette: "#2a78d6"
---
xychart-beta horizontal
    title "Validation points lost by the end of training (lower is better)"
    x-axis ["PPO: 0.02", "Dueling + PER + N-step: 0.46", "Double DQN: 3.41", "DQN optimized: 3.50", "SARSA: 8.84", "Double DQN + PER: 13.65", "DQN (published): 14.94", "Expected SARSA: 16.91", "Q-Learning (paper): 26.49", "Q-Learning optimized: 36.63"]
    y-axis "Points lost" 0 --> 40
    bar [0.02, 0.46, 3.41, 3.50, 8.84, 13.65, 14.94, 16.91, 26.49, 36.63]
```

PPO can simply be stopped at the end of its training. A Q-table must be saved regularly, because its last version can be far worse than its best.

<details>
<summary><b>Speed and stability in numbers</b></summary>

<br>

| Method | Trainings that reach −110 | First time at −110 (M steps) | Later checks at −110 or better | Best version | Last version |
|---|:-:|:-:|:-:|:-:|:-:|
| PPO | 3 of 3 | 0.083 | 92.5 % | −99.51 | −99.53 |
| Dueling Double DQN + PER + N-step | 3 of 3 | 0.133 | 97.8 % | −100.23 | −100.69 |
| Double DQN | 3 of 3 | 0.192 | 83.3 % | −100.70 | −104.11 |
| DQN optimized | 3 of 3 | 0.200 | 88.9 % | −100.22 | −103.72 |
| Double DQN + PER | 2 of 3 | 0.188 | 83.3 % | −110.62 | −124.27 |
| DQN (published settings) | 2 of 3 | 0.213 | 0.0 % | −107.94 | −122.88 |
| SARSA | 3 of 5 | 7.064 | 46.8 % | −111.22 | −120.06 |
| Q-Learning (paper settings) | 5 of 5 | 14.251 | 28.6 % | −102.89 | −129.38 |
| Q-Learning optimized | 2 of 5 | 19.426 | 37.5 % | −111.79 | −148.41 |
| Expected SARSA | 3 of 5 | 20.506 | 37.5 % | −115.59 | −132.50 |

**Compare the first times with care.** Networks are checked every 25,000 steps, but tables only every 10,000 or 20,000 episodes (more than a million steps). Part of the gap comes from that spacing. The averages cover only the trainings that reach −110.

</details>

### What the agents learned

With only two inputs, the **whole policy can be drawn** (notebook, §3.6.6). We compared the five baseline Q-tables with the three PPO agents:

- **Same basis.** They mostly push the way the car already moves. That simple rule alone scores −119.40.
- **Better timing.** On the right slope, when the car rolls slowly to the right, all 8 agents push *left* first to get a longer swing.
- **Velocity matters most.** When we scramble the velocity they read, no agent ever reaches the flag. When we scramble the position, they lose about 62 steps (Q-tables) and 48 steps (PPO).

> [!TIP]
> The notebook contains all 27 figures, including learning curves, policy maps and the shapes of the tracks: [open it on GitHub](MountainCar_RL_QLearning.ipynb).

---

## Beyond the objectives

### Unseen 2D tracks

Every model is tested, without retraining, on **six new kinds of tracks** with 20 tracks each: stepping up, steep faces, mud hollows, ice climbs, headwind and gauntlet. The reference is a near-perfect planner.

```mermaid
---
config:
  xyChart:
    width: 860
    height: 300
  themeVariables:
    xyChart:
      plotColorPalette: "#2a78d6"
---
xychart-beta horizontal
    title "Extra steps compared with a near-perfect driver, in % (lower is better)"
    x-axis ["Simple rule, no learning: 60.9%", "PPO, original hill only: 53.3%", "PPO, +2M steps on original hill: 49.3%", "PPO, +2M steps on varied tracks: 18.5%"]
    y-axis "Extra steps (%)" 0 --> 70
    bar [60.9, 53.3, 49.3, 18.5]
```

| Model | Six new kinds | Last flag reached | Original hill (steps) |
|---|:-:|:-:|:-:|
| Simple rule, no learning | 1.609× | 100 % | 119.4 |
| **PPO**, original hill only | 1.533× | 100 % | **97.7** |
| PPO, + 2 M steps on the original hill | 1.493× | 100 % | 99.0 |
| **PPO**, + 2 M steps on varied tracks | **1.185×** | 100 % | 119.9 |
| DQN optimized, original hill only | 3.678× | 57.8 % | 98.3 |
| DQN optimized, + 2 M steps on the original hill | 1.361× | 100 % | 122.6 |
| DQN optimized, + 2 M steps on varied tracks | 1.351× | 97.9 % | 131.0 |

- **PPO really generalizes:** it also improves on headwind and gauntlet, two kinds held out of its training (1.65× to 1.27×).
- **There is a price:** it becomes slower on the original hill, from about 98 to 120 steps.
- **DQN shows no clear benefit** from varied tracks: 1.351×, against 1.361× after the same extra training on the original hill.
- **A good rank on the hill does not transfer.** Dueling, 2nd on the hill, ranges from 1.26× to 5.10× across its three seeds.

### A 3D world

A PPO car drives over a landscape towards a flag on a hilltop. We tested whether six small **terrain maps** (16 × 16) help it. The rule was fixed **before** the runs: maps must add at least 10 points on average and win on 3 of 3 seeds.

| Level | Best simple rule | Without maps | With maps | Verdict |
|---|:-:|:-:|:-:|:-:|
| Foothills (50 M decisions) | 65 % | 88.36 % | 93.14 % (+4.78, 2 of 3 seeds) | rule not met |
| Frozen Craters (100 M decisions) | 39 % | 57.67 % | 61.28 % (+3.61, 2 of 3 seeds) | rule not met |

PPO works in 3D and beats the simple rules. A small gain from the maps is possible, but 3 seeds are too few to show it. These are validation scores.

---

## Deployment

A **champion / challenger pipeline** keeps the best PPO model in service.

```mermaid
flowchart LR
    M["<b>Monitor</b><br/>40 new episodes<br/>with the champion"] --> A{"More than 1.30×<br/>the best route?"}
    A -- "no" --> K(["Champion stays"])
    A -- "yes: alarm" --> C["<b>Candidate</b><br/>new training, or a<br/>model trained earlier"]
    C --> V{"Better on the<br/>validation tracks?"}
    V -- "no" --> K
    V -- "yes" --> N(["<b>New champion</b>"])
```

We changed the tracks ourselves to test the whole loop:

| Step | Model | Steps / best route | Decision |
|---|---|:-:|:-:|
| Monitor, original hill | first champion | 1.00× | quiet |
| Monitor, varied tracks | first champion | 1.35× | 🚨 alarm |
| Check a candidate | short training, 20,000 steps | 1.474× (champion: 1.474×) | ❌ refused |
| Check a candidate | trained earlier on varied tracks, 2 M steps | 1.146× (champion: 1.474×) | ✅ promoted |
| Monitor, varied tracks | new champion | 1.17× | quiet |

For this change of tracks, a check of 40 episodes raises the alarm in **97.8 %** of 10,000 random draws. A paid training never starts automatically. The check covers the varied tracks only, so it does not measure the loss on the original hill.

| Tool | Role |
|---|---|
| **Prefect** | runs the flows: monitor, retrain, check |
| **MLflow** | stores every run and model version |
| **Streamlit** | shows the [live page](https://mountaincar.dynamikahost.homesvr.cloud) |
| **Docker Compose** | packages everything |
| **GitHub Actions** | tests each push to `deployment`, deploys it, and goes back to the previous version if a check fails |

---

## Customer acceptance

| Objective | Measured | Verdict |
|---|---|---|
| **BO1** Q-Learning baseline | −102.41 ± 1.93, flag reached 99.9 % | ✅ **Reached** for the best version; the last version is not stable |
| **BO2** Reproducibility | 5 of 5 experiments repeated, curves within 7.0 points | ✅ **Reached:** the curves are reproducible; −108 and −109 only as a best moment |
| **BO3** Better tabular learning | Q-Learning −109.83 · SARSA −109.49 · Expected SARSA −113.76 | 🟡 **Partly:** no better best score, but better endings for short trainings |
| **BO4** Deep RL | PPO −97.70 · Dueling −98.27 · DQN optimized −98.28, all with 100 % flags | ✅ **Reached:** better scores with far less experience |

> **Recommendation:** use **PPO** on the original hill, for its score, its regularity and its CPU speed. Use **PPO trained on varied tracks** when the tracks change.

---

## Installation and usage

### 1. Check what you need

> [!WARNING]
> The notebook needs a results folder, `MountainCar_Complete_Training_Project_Optimized_v2/`, which is **not stored on GitHub** because of its size. Without it, the notebook stops at its *Configuration* cell, in both run modes. You can still read the notebook with all its outputs, or run the live pipeline (step 5), which needs no extra file.

| File or folder | Role | Where to put it |
|---|---|---|
| `MountainCar_RL_QLearning.ipynb` | the whole project, from business understanding to acceptance | anywhere |
| `mc_engine.py` | physics, training loops and tuning, imported by the notebook | next to the notebook |
| `MountainCar_Complete_Training_Project_Optimized_v2/` | saved models, metrics, curves and tables | next to the notebook, or in *My Drive* on Google Colab |

A CPU is enough. A GPU only speeds up the DQN trainings.

### 2. Install

Python 3.10 or newer; the project was developed with Python 3.12.

```bash
git clone https://github.com/YoussefAbbes/notebook-dynamika-Q-Learning.git
cd notebook-dynamika-Q-Learning

python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate

pip install "gymnasium[classic-control]" stable-baselines3 optuna numba torch pandas matplotlib scipy tqdm jupyter
```

For a GPU, first install the [PyTorch build that matches your CUDA version](https://pytorch.org/get-started/locally/).

### 3. Run the notebook

**On your machine**

1. Put `mc_engine.py` and the results folder next to the notebook.
2. Run `jupyter notebook MountainCar_RL_QLearning.ipynb`.
3. Choose *Kernel → Restart & Run All*.

**On Google Colab**

1. Copy the results folder into *My Drive*, with `mc_engine.py` inside it.
2. Open the notebook in Colab and choose a CPU runtime (High-RAM is the fastest).
3. Choose *Runtime → Run all* and accept the Google Drive request.

### 4. Choose a run mode

Set `RUN_MODE` in the *Configuration* cell.

| `RUN_MODE` | What it does | Duration |
|---|---|---|
| `"load"` *(default)* | loads the long trainings of BO1, BO3 and BO4; computes BO2 and the 240 equal-conditions trainings live | about 6 min on a High-RAM Colab CPU |
| `"train"` | trains sections 3.2 to 3.5 again in a new folder, `MountainCar_Retrained/` | several hours |

In `"train"` mode, the tabular, Dueling and PPO searches run again, but the DQN search does not: its best settings are fixed in `mc_engine.py`. The 2D, 3D and deployment sections always read saved results.

### 5. Run the live pipeline

Requires Docker and about 3 GB of memory.

```bash
git checkout deployment
docker compose -f Project/pipeline/docker-compose.yml up -d --build
```

| Service | Address |
|---|---|
| Streamlit page | <http://localhost:8501> |
| MLflow | <http://localhost:5000> |
| Prefect | <http://localhost:4200> |

Play the demo:

```bash
docker exec mountaincar-flows-1 python rl_pipeline.py reset
docker exec mountaincar-flows-1 python rl_pipeline.py monitor --world original   # 1.00×, quiet
docker exec mountaincar-flows-1 python rl_pipeline.py loop --world varied        # 1.35×, alarm, new champion
```

### Troubleshooting

| Message | What to do |
|---|---|
| `Saved results not found` | Put the results folder next to the notebook (on Colab: in *My Drive*). |
| `No ext_*.csv files` | The results folder is incomplete: it must contain `tables/ext_*.csv`. |
| `Engine file "mc_engine.py" not found` | Put `mc_engine.py` next to the notebook, or inside the results folder. |
| `No module named 'torch'` | Run `pip install torch`. |

---

## Repository structure

```text
main
├── MountainCar_RL_QLearning.ipynb   the full notebook, with its outputs
├── mc_engine.py                     physics, training loops, replay memories, tuning
└── README.md

deployment
├── Project/pipeline/                Prefect flows, Streamlit page, Docker files, tests
├── Project/worlds/                  2D tracks, planner, evaluation, training, 3D results
├── Project/MountainCar_…_v2/        final metrics of the 38 models
└── .github/workflows/deploy.yml     tests, deployment, health check, step back
```

---

## Limits and next steps

**Limits**

- **Small samples and unequal budgets.** There are 3 deep seeds and 5 tabular seeds (20 in BO2). Only the equal-conditions comparison of BO3 gives every method the same budget.
- **Best version against last version.** Q-tables drift by the end of training.
- **Two readings of one parameter.** BO1 and BO2 interpret the paper's "decay = 100" differently.
- **Scope.** The paper's curves are read by eye, 3D scores are validation scores, and all tests are variants of MountainCar.

**Next steps**

- Keep the speed on the original hill while training on varied tracks.
- Reduce the variance between seeds.
- Test **TD3** on `MountainCarContinuous-v0`, which has continuous actions.

---

## References

1. Chavali et al. (2022). *Modelling a Reinforcement Learning Agent for Mountain Car Problem Using Q-Learning with Tabular Discretization.* IEEE MysuruCon. [doi:10.1109/MysuruCon55714.2022.9972352](https://doi.org/10.1109/MysuruCon55714.2022.9972352)
2. Towers et al. (2024). *Gymnasium.* [arXiv:2407.17032](https://arxiv.org/abs/2407.17032)
3. Akiba et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework.* KDD.
4. Raffin et al. (2021). *Stable-Baselines3.* JMLR. Raffin (2020). *RL Baselines3 Zoo.*
5. Sutton & Barto (2018). *Reinforcement Learning: An Introduction.* Watkins & Dayan (1992). *Q-Learning.*
6. Mnih et al. (2015), DQN · van Hasselt et al. (2015), Double DQN · Schaul et al. (2015), PER · Wang et al. (2015), Dueling · Schulman et al. (2017), PPO.
