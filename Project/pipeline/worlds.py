"""Worlds: our trained models drive the 2D tracks and the 3D worlds. The viewer is one packed file, built by worlds/viewer/build.mjs."""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="MountainCar, worlds", layout="wide")
# the frame takes what the bar at the top and the text leave of the window: the page itself never scrolls
st.html("""<style>
[data-testid="stMainBlockContainer"] { padding: 4rem .75rem .5rem; height: 100dvh }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] { height: 100%; gap: .5rem }
[data-testid="stElementContainer"]:has(> iframe) { flex: 1; min-height: 420px }
iframe { display: block; height: 100%; border-radius: 8px }
@media (max-width: 760px) { [data-testid="stMainBlockContainer"] { padding: 3.5rem 0 0 } [data-testid="stCaptionContainer"] { padding: 0 .75rem } [data-testid="stCaptionContainer"] p { font-size: 13px; line-height: 1.35 } iframe { border-radius: 0 } }
</style>""")
st.caption("**The engine is weaker than gravity on steep slopes, so the car must swing back to gain speed.** Recorded drives of our trained models, next to a planner that knows the whole terrain. "
           "Of the tracks and maps shown here, only the original hill was used for training. One drive is an example, not a score; the scores are in the notebook.")
st.iframe(Path(__file__).with_name("worlds_page") / "index.html", height=700, alt="Recorded drives on 2D tracks and in 3D worlds")
