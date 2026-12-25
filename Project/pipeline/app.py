"""The live page.  streamlit run app.py      Reads monitor.csv and MLflow, starts nothing: training and checks are run by Prefect."""
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "studio"))                 # the simulation studio of our teammate, with the V2 models

st.navigation([st.Page("live.py", title="Live", icon=":material/monitor_heart:", default=True), st.Page("studio/app.py", title="Simulation studio", icon=":material/directions_car:", url_path="studio"), st.Page("worlds.py", title="Worlds", icon=":material/landscape:", url_path="worlds")], position="top").run()
