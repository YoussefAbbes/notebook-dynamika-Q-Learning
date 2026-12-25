# One image for the live page and the pipeline. Build from the Project folder:  docker compose -f pipeline/docker-compose.yml build
FROM python:3.12-slim
WORKDIR /app/pipeline
# torch first and alone: a change in requirements.txt does not download it again; finished downloads are kept for the next try
RUN --mount=type=cache,target=/root/.cache/pip pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pipeline/requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt
COPY worlds/track2d.py worlds/eval2d.py worlds/train2d.py /app/worlds/
COPY worlds/results2d_train /app/worlds/results2d_train
COPY worlds/results3d/l4 /app/worlds/results3d/l4
COPY MountainCar_Complete_Training_Project_Optimized_v2/experiments /app/MountainCar_Complete_Training_Project_Optimized_v2/experiments
COPY pipeline/ .
# no usage statistics to the makers of MLflow, Prefect or Streamlit
ENV PIPELINE_DATA=/data PYTHONUNBUFFERED=1 DO_NOT_TRACK=1 MLFLOW_DISABLE_TELEMETRY=true PREFECT_SERVER_ANALYTICS_ENABLED=false
RUN useradd -m rl && mkdir -p /data && chown -R rl /data /app/pipeline
USER rl
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
