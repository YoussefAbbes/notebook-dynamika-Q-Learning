# RL Simulation Studio

A lightweight Streamlit application for evaluating and comparing **pre-trained** MountainCar-v0 agents.

**This application does not train agents.** It only loads saved Q-tables / neural-network weights / the PPO model with its matching VecNormalize statistics, then evaluates deterministic policies.

## Dashboard features

- Watch a live MountainCar-v0 episode rendered by Gymnasium using any saved policy.
- Compare selected agents on shared evaluation seeds and export per-episode results as CSV.
- Switch between dark and classic light themes; saved training parameters remain read-only.
- Configure competition and single-episode replay independently; results identify the evaluated environment.
- Browse model reference rewards, success rates and step counts in visual cards without exposing artifact paths.
- PPO replay and evaluation both use the matching VecNormalize statistics.

## Included agents

The nine models of the final notebook (V2 trainings, fixed code). For each method: the training with the best validation score, so the choice never uses the test starts.

- PPO: Notebook V2, seed 20261303 of 3, chosen on validation
- Dueling Double DQN + PER + N-step: Notebook V2, seed 20261301 of 3, chosen on validation
- DQN optimized (Optuna): Notebook V2, seed 20261301 of 3, chosen on validation
- Double DQN: Notebook V2, seed 20261301 of 3, chosen on validation
- Q-Learning (paper settings): Notebook V2, seed 45 of 5, chosen on validation
- Double DQN + PER: Notebook V2, seed 20261303 of 3, chosen on validation
- Q-Learning optimized (Optuna): Notebook V2, seed 20261302 of 5, chosen on validation
- SARSA: Notebook V2, seed 20261305 of 5, chosen on validation
- Expected SARSA: Notebook V2, seed 20261302 of 5, chosen on validation

The registry in `assets/configurations/agents.json` records the model source, training parameters and historical reference metrics.

## Run locally (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, run the commands in Command Prompt instead or use the interpreter directly: `.venv\Scripts\python.exe -m pip install -r requirements.txt`.

## Run locally (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Deploy free

Push this folder to a GitHub repository and deploy it with Streamlit Community Cloud. The included selected model artifacts are small enough to keep in the repository; do not upload the complete research archives. Check the free hosting resource limits before publishing, especially for PPO.

## Important scientific notes

- All selected agents are evaluated on the same deterministic sequence of test seeds.
- Each Q-table is played with its own grid (12x12, or 16x16 for the tuned Q-Learning). Equal values are decided at random, as in training.
- DQN, Double DQN and PER use the same MLP architecture from the BO4 notebook (2 → 256 → 256 → 3).
- PPO must be paired with its matching `VecNormalize` statistics.
- Training hyperparameters shown in the UI are read-only metadata. Changing them cannot modify a fixed pre-trained policy.
- The historical reference scores in the registry are not substituted for new evaluation results.
