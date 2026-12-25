# MountainCar: live pipeline

A reinforcement-learning model drives a car through a valley. This branch watches it, notices when the tracks change, and replaces the model only when a new one is measurably better.

**The loop.** Monitor (40 new episodes) → alarm when the car needs more than 1.30 times the steps of the best route → candidate model → check on separate validation tracks → new champion, or refused.

## Run it
```
docker compose -f Project/pipeline/docker-compose.yml up -d --build
```
Page: http://localhost:8501 · MLflow: http://localhost:5000 · Prefect: http://localhost:4200. About 3 GB of memory.

Play the demo:
```
docker exec mountaincar-flows-1 python rl_pipeline.py reset
docker exec mountaincar-flows-1 python rl_pipeline.py monitor --world original     # 1.00, quiet
docker exec mountaincar-flows-1 python rl_pipeline.py loop --world varied          # 1.35, alarm, new champion
```

## What happens on a push to the `deployment` branch
1. GitHub runs the tests of the tracks and of the pipeline.
2. If they pass, the project server builds the new version, restarts, and checks the page and the champion. If that fails, it goes back to the previous version.

## Folders
| Folder | Content |
|---|---|
| `Project/pipeline` | the flows (`rl_pipeline.py`), the page (`app.py`: `live.py`, `studio/`, `worlds.py`), Docker files, tests |
| `Project/worlds` | the 2D tracks, their planner, the evaluation and the training script, results of the trained models |
| `Project/MountainCar_.../experiments` | final scores of the 38 models of the notebook, imported into MLflow |

Trainings on a rented GPU or CPU are never started automatically.
