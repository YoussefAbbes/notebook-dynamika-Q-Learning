import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

import rl_pipeline as p

INK, MUT, LINE, OLD, NEW, BAD = "#ffffff", "#8d8d8d", "#2b2b2b", "#5b9bf5", "#e8743f", "#f2c14e"
st.set_page_config(page_title="MountainCar, live", layout="wide")
LOOK = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=MUT, size=13), margin=dict(l=10, r=10, t=10, b=10), hoverlabel=dict(bgcolor="#101010", font_color=INK))


@st.cache_data(ttl=20)
def state():
    c = p.client()
    v = c.get_model_version_by_alias(p.MODEL, "champion")
    versions = sorted(c.search_model_versions(f"name='{p.MODEL}'"), key=lambda m: int(m.version))
    rows = []
    for m in versions:
        r = c.get_run(m.run_id)
        rows.append(dict(version=int(m.version), when=pd.to_datetime(r.info.start_time, unit="ms"), trained=r.data.params.get("mode", "first model"),
                         score=r.data.metrics.get("vs_planner"), decision=r.data.params.get("decision", "accepted"), reason=r.data.params.get("reasons", "PPO trained on the original hill only")))
    return int(v.version), v.run_id, pd.DataFrame(rows)


@st.cache_data(ttl=20)
def checks():
    f = p.DATA / "monitor.csv"
    if not f.exists():
        return pd.DataFrame()
    d = pd.read_csv(f)
    return d.groupby(np.arange(len(d)) // p.EPISODES).agg(time=("time", "last"), version=("version", "last"), world=("world", "last"), ratio=("vs_planner", "mean"), finished=("finished", "mean"), steps=("steps", "mean"), episodes=("steps", "size"))


@st.cache_data(show_spinner="The champion is driving…")
@torch.no_grad()
def drive(run_id, level, seed):
    t = p.make_track(level, seed)
    _, folder = p.champion(p.client())
    x0 = [np.mean(t.starts[0])]
    run = p.rollout(t, p.load(folder), "clipped", x0)
    xs = run["x"][:, 0]
    line = np.linspace(-1.2, t.flags[-1] + .15, 500)
    return line, t.height(line), xs, t.height(xs), int(run["steps"][0]), bool(run["reached"][0]), [float(f) for f in t.flags], t.height(np.array(t.flags))


champion, run_id, versions = state()
d = checks()
st.title("MountainCar, live")
st.write("The car drives, the monitor watches it on new tracks, and when the world changes a new model has to earn its place.")
if d.empty:
    st.info("No check yet. Start one with `python rl_pipeline.py monitor`.")
    st.stop()
last = d.iloc[-1]
alarm = last.ratio > p.ALARM
a, b, c, e = st.columns(4)
a.metric("Champion", f"version {champion}")
b.metric("Steps / best route", f"{last.ratio:.2f}", help="Last check. Steps of the champion divided by the best possible steps, average of the check. 1 is perfect.")
c.metric("Finished", f"{last.finished:.0%}")
e.metric("State", "Alarm" if alarm else "All good", help=f"Alarm above {p.ALARM:.2f}")

st.subheader("Every check")
fig = go.Figure(layout=LOOK | dict(height=340, xaxis=dict(title="Check", dtick=1, gridcolor="rgba(0,0,0,0)"), legend=dict(orientation="h", y=1.12, x=0),
                                   yaxis=dict(title="Steps / best possible steps", gridcolor=LINE, range=[.95, max(1.7, d.ratio.max() + .1)])))
fig.add_scatter(x=d.index + 1, y=d.ratio, mode="lines", line=dict(color=LINE, width=2), showlegend=False, hoverinfo="skip")
for v, g in d.groupby("version"):
    fig.add_scatter(x=g.index + 1, y=g.ratio, mode="markers+text", name=f"champion version {v}", marker=dict(size=13, color=OLD if v == versions.version.min() else NEW), text=[f"{r:.2f}" for r in g.ratio], textposition="top center",
                    textfont=dict(color=INK), customdata=g[["world", "finished", "episodes"]], hovertemplate="%{y:.3f} × best route<br>%{customdata[0]} world<br>finished %{customdata[1]:.0%} of %{customdata[2]}<extra></extra>")
fig.add_hline(y=p.ALARM, line=dict(color=BAD, dash="dash", width=1.5), annotation_text=f"alarm above {p.ALARM:.2f}", annotation_font_color=BAD, annotation_position="top left")
st.plotly_chart(fig, use_container_width=True, config=dict(displayModeBar=False))
st.caption(f"Each point: {p.EPISODES} new episodes, on tracks no model was trained or chosen on. World: " + " → ".join(d.world.loc[d.world.ne(d.world.shift())]) + ".")

left, right = st.columns([1, 1.25], gap="large")
with left:
    st.subheader("Models and decisions")
    how = dict(stored="trained earlier, 2 million steps", local="short training on the spot")
    for v in versions.iloc[::-1].itertuples():
        mark = " · **champion**" if v.version == champion else ""
        st.markdown(f"**Version {v.version}, {v.decision}**{mark}  \n{v.score:.3f} × best route · {how.get(v.trained, v.trained)}  \n:gray[{v.reason.replace('; ', ' · ')}]")
    st.caption(f"A new model must be at least {p.MARGIN} better on 80 validation tracks, finish as often, and lose at most {p.LEVEL_LOSS} on any kind of track. ")
with right:
    st.subheader("Watch the champion")
    names = {lv["name"]: i for i, lv in enumerate(p.LEVELS[:5])}
    x, y = st.columns(2)
    level = names[x.selectbox("Track", list(names), index=1)]
    seed = y.number_input("Variant", 20_000, 20_399, 20_000)
    line, height, xs, ys, steps, reached, fx, fy = drive(run_id, level, int(seed))
    pick = np.unique(np.linspace(0, len(xs) - 1, 120).astype(int))
    fig = go.Figure(layout=LOOK | dict(height=330, showlegend=False, xaxis=dict(visible=False, range=[line[0] - .15, line[-1]]), yaxis=dict(visible=False, range=[height.min() - .12, height.max() + .35])))
    fig.add_scatter(x=line, y=height, mode="lines", line=dict(color=INK, width=2), hoverinfo="skip")
    fig.add_scatter(x=fx, y=fy + .12, mode="text", text=["⚑"] * len(fx), textfont=dict(size=24, color=BAD), hoverinfo="skip")
    fig.add_scatter(x=[xs[0]], y=[ys[0] + .05], mode="markers", marker=dict(size=17, color=NEW), hoverinfo="skip")
    fig.frames = [go.Frame(data=[go.Scatter(x=[xs[i]], y=[ys[i] + .05])], traces=[2], name=str(i)) for i in pick]
    fig.update_layout(updatemenus=[dict(type="buttons", direction="left", x=0, y=1.08, xanchor="left", showactive=False, bgcolor=NEW, bordercolor=NEW, font=dict(color="#000000"), buttons=[
        dict(label="▶ Drive", method="animate", args=[None, dict(frame=dict(duration=40, redraw=False), transition=dict(duration=0), fromcurrent=False)])])])
    st.plotly_chart(fig, use_container_width=True, config=dict(displayModeBar=False), key=f"{run_id}{level}{seed}")
    st.caption(f"{'Reached the last flag' if reached else 'Did not reach the last flag'} in {steps} steps.")
