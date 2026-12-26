from __future__ import annotations

import time
from html import escape
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from core.engine import evaluate_agent, load_registry, watch_agent_episode

ROOT = Path(__file__).resolve().parent
st.set_page_config(
    page_title="RL Simulation Studio",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

style_path = ROOT / "assets" / "styles.css"
st.markdown(f"<style>{style_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

theme_spacer, theme_control = st.columns([8, 1])
with theme_control:
    classic_mode = st.toggle(
        "Classic mode",
        help="Switch between the dark dashboard and a light, classic appearance.",
        key="classic_mode",
    )
if classic_mode:
    st.markdown(
        """
        <style>
        .stApp {
          --page: #f2f5fa;
          --panel: #ffffff;
          --panel-raised: #f8fafc;
          --border: rgba(37, 55, 80, .14);
          --muted: #64748b;
          --text: #192435;
          background: #f2f5fa;
          color: #192435;
        }
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp label,
        .stApp [data-testid="stMarkdownContainer"] p { color: #243248; }
        .stApp .hero {
          border-color: #d7e3f2;
          background: radial-gradient(ellipse at 83% 18%, #d8f6f1, transparent 34%),
                      linear-gradient(120deg, #ffffff, #edf4fb);
          box-shadow: 0 16px 42px rgba(37, 55, 80, .09);
        }
        .stApp .hero h1, .stApp .model-name, .stApp .stat-value { color: #17263b; }
        .stApp .hero-copy, .stApp .hero-foot, .stApp .model-meta { color: #52647a; }
        .stApp .stat-card, .stApp .model-card, .stApp [data-testid="stMetric"] {
          border-color: #dce4ef;
          background: #ffffff;
        }
        .stApp .results-context {
          border-color: #dce4ef;
          background: #ffffff;
        }
        .stApp .model-icon {
          border-color: #c5eeea;
          background: #e8faf7;
          color: #087d78;
        }
        .stApp .model-score strong { color: #087d78; }
        .stApp [data-testid="stMetricLabel"], .stApp [data-testid="stCaptionContainer"] {
          color: #64748b;
        }
        .stApp [data-baseweb="select"] > div, .stApp [data-baseweb="input"] > div {
          border-color: #d0d9e6;
          background: #ffffff;
        }
        .stApp [data-testid="stExpander"] {
          border-color: #dce4ef;
          background: #ffffff;
        }
        .stApp [data-testid="stVerticalBlockBorderWrapper"] {
          border-color: #dce4ef !important;
          background: #ffffff;
          box-shadow: 0 12px 30px rgba(37, 55, 80, .07);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

registry = load_registry()
agents = registry["agents"]
agent_keys = list(agents)
default_agents = [key for key in ("ppo", "dqn", "q_reference") if key in agents]

st.markdown(
    """
    <section class="hero">
      <div class="badge-row">
        <span class="badge">PRE-TRAINED MODELS</span>
        <span class="badge">EVALUATION ONLY</span>
      </div>
      <div class="eyebrow">MountainCar-v0 · Reinforcement Learning Lab</div>
      <h1>RL Simulation Studio</h1>
      <div class="hero-copy">
        Replay saved policies, inspect the live environment and compare agent
        performance on a shared set of evaluation seeds.
      </div>
      <div class="hero-foot">
        <span>● No training or weight updates</span>
        <span>● Real Gymnasium simulation</span>
        <span>● Reproducible evaluation</span>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

overview = st.columns(4)
overview_stats = [
    ("Environment", "MountainCar-v0"),
    ("Observation space", "2 dimensions"),
    ("Action space", "3 actions"),
    ("Available agents", str(len(agents))),
]
for column, (label, value) in zip(overview, overview_stats):
    column.markdown(
        f'<div class="stat-card"><div class="stat-label">{label}</div>'
        f'<div class="stat-value">{value}</div></div>',
        unsafe_allow_html=True,
    )

st.markdown('<div class="section-kicker">Simulation workspace</div>', unsafe_allow_html=True)
setup_col, watch_col = st.columns([0.88, 1.35], gap="large")

with setup_col, st.container(border=True):
    st.markdown("#### Competition setup")
    st.markdown(
        '<div class="workspace-context"><span>COMPETITION</span>'
        '<b>MountainCar-v0</b><span>Evaluation only</span></div>',
        unsafe_allow_html=True,
    )
    selected_agents = st.multiselect(
        "Agents to evaluate",
        options=agent_keys,
        default=default_agents,
        format_func=lambda key: agents[key]["name"],
        help="Each selected fixed policy is evaluated on the same sequence of seeds.",
    )
    episodes = st.slider(
        "Evaluation episodes per agent",
        min_value=10,
        max_value=300,
        value=100,
        step=10,
    )
    seed_base = st.number_input(
        "Competition seed (first episode)",
        min_value=0,
        max_value=2_000_000_000,
        value=2_100_000,
        step=1,
    )
    st.caption("Evaluation only · episode count never starts a training run.")
    run_clicked = st.button(
        "⚡  Run Competition",
        type="primary",
        use_container_width=True,
        disabled=not selected_agents,
    )
    with st.expander("Read-only training configurations"):
        st.caption("Reference metadata only; it cannot change the saved policies.")
        for key in selected_agents:
            spec = agents[key]
            st.markdown(f"**{spec['name']}** · {spec['source']}")
            st.json(spec.get("training_parameters", {}), expanded=False)

with watch_col, st.container(border=True):
    st.markdown("#### Live MountainCar replay")
    st.markdown(
        '<div class="workspace-context replay-context"><span>INDIVIDUAL REPLAY</span>'
        '<b>MountainCar-v0</b><span>One episode · live render</span></div>',
        unsafe_allow_html=True,
    )
    st.caption("Replay controls are independent of the competition settings.")
    watch_agent = st.selectbox(
        "Policy to watch",
        options=agent_keys,
        format_func=lambda key: agents[key]["name"],
        key="watch_agent",
    )
    watch_seed = st.number_input(
        "Replay seed",
        min_value=0,
        max_value=2_000_000_000,
        value=int(seed_base),
        step=1,
        key="watch_seed",
    )
    frame_delay = st.slider(
        "Frame delay",
        min_value=0.0,
        max_value=0.15,
        value=0.025,
        step=0.005,
        help="Set to zero to run the replay as fast as frames can be displayed.",
    )
    watch_clicked = st.button("▶  Watch Episode", use_container_width=True)
    image_slot = st.empty()
    live_metrics = st.columns(4)
    metric_slots = [column.empty() for column in live_metrics]
    status_slot = st.empty()
    progress_slot = st.empty()

if run_clicked:
    competition_results = []
    evaluation_errors = []
    st.markdown('<div class="section-kicker">Evaluation progress</div>', unsafe_allow_html=True)
    for key in selected_agents:
        spec = agents[key]
        with st.container():
            st.markdown(f"**{spec['name']}**")
            progress = st.progress(0, text="Loading saved policy…")
            status = st.empty()
            try:
                def update_progress(done: int, total: int) -> None:
                    progress.progress(done / total, text=f"Episode {done:,} / {total:,}")

                result = evaluate_agent(
                    key,
                    int(episodes),
                    int(seed_base),
                    update_progress,
                    registry,
                )
                competition_results.append(result)
                progress.progress(1.0, text="Evaluation complete")
                status.success(
                    f"Mean reward {result['mean_reward']:.2f} · "
                    f"success {result['success_rate']:.1%}"
                )
            except Exception as exc:
                progress.empty()
                status.error(f"Could not evaluate {spec['name']}: {exc}")
                evaluation_errors.append({"agent": spec["name"], "error": str(exc)})

    st.session_state["last_results"] = competition_results
    st.session_state["last_errors"] = evaluation_errors
    st.session_state["last_run_config"] = {
        "episodes": int(episodes),
        "seed_base": int(seed_base),
        "agents": selected_agents,
    }

if watch_clicked:
    status_slot.info(f"Running the saved {agents[watch_agent]['name']} policy…")

    def update_frame(state: dict) -> None:
        image_slot.image(state["frame"], channels="RGB", use_container_width=True)
        metric_slots[0].metric("Current position", f"{state['position']:.4f}")
        metric_slots[1].metric("Current velocity", f"{state['velocity']:.4f}")
        metric_slots[2].metric(
            "Current reward",
            f"{state['reward']:.0f}",
            f"episode total {state['total_reward']:.0f}",
        )
        metric_slots[3].metric("Current step", f"{state['step']} / 200")
        progress_slot.progress(min(state["step"] / 200, 1.0), text="Episode progress")
        if state["terminated"]:
            status_slot.success("Goal reached")
        elif state["truncated"]:
            status_slot.warning("Episode ended · goal not reached")
        else:
            status_slot.info("Episode running")
        if frame_delay:
            time.sleep(frame_delay)

    try:
        watched_episode = watch_agent_episode(
            watch_agent,
            int(watch_seed),
            update_frame,
            registry,
        )
        if watched_episode["success"]:
            status_slot.success(
                f"Goal reached · {watched_episode['steps']} steps · "
                f"reward {watched_episode['total_reward']:.0f}"
            )
        else:
            status_slot.warning(
                f"Goal not reached · {watched_episode['steps']} steps · "
                f"reward {watched_episode['total_reward']:.0f}"
            )
    except Exception as exc:
        status_slot.error(f"Episode visualization failed: {exc}")

results = st.session_state.get("last_results", [])
if results:
    st.markdown('<div class="section-kicker">Competition results</div>', unsafe_allow_html=True)
    run_cfg = st.session_state.get("last_run_config", {})
    st.markdown(
        f'<div class="results-context"><span class="context-label">ENVIRONMENT</span>'
        f'<strong>{escape(registry["environment"])}</strong>'
        f'<span>{len(results)} agents</span>'
        f'<span>{run_cfg.get("episodes", 0)} evaluation episodes each</span></div>',
        unsafe_allow_html=True,
    )
    results_table = pd.DataFrame(
        [
            {
                "Agent": result["algorithm"],
                "Average reward": result["mean_reward"],
                "Reward deviation": result["std_reward"],
                "Success rate": result["success_rate"],
                "Average steps": result["mean_steps"],
                "Best episode": result["best_reward"],
                "Lowest episode": result["worst_reward"],
            }
            for result in results
        ]
    ).sort_values("Average reward", ascending=False)

    best = results_table.iloc[0]
    kpi_columns = st.columns(4)
    kpi_columns[0].metric("Best agent", best["Agent"], f"{best['Average reward']:.1f} avg reward")
    kpi_columns[1].metric("Average reward", f"{results_table['Average reward'].mean():.2f}")
    kpi_columns[2].metric("Success rate", f"{results_table['Success rate'].mean():.1%}")
    kpi_columns[3].metric("Average steps", f"{results_table['Average steps'].mean():.1f}")

    ranking_col, charts_col = st.columns([0.75, 1.7], gap="large")
    with ranking_col:
        st.markdown("#### Agent ranking")
        ranking = results_table[["Agent", "Average reward", "Success rate", "Average steps"]].copy()
        ranking.insert(0, "Rank", range(1, len(ranking) + 1))
        st.dataframe(
            ranking,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Average reward": st.column_config.NumberColumn(format="%.2f"),
                "Success rate": st.column_config.NumberColumn(format="percent"),
                "Average steps": st.column_config.NumberColumn(format="%.1f"),
            },
        )
        st.caption(
            f"{run_cfg.get('episodes')} test episodes · "
            f"shared seed sequence from {run_cfg.get('seed_base')}"
        )
        episode_rows = []
        for result in results:
            for index, reward in enumerate(result["episode_rewards"], start=1):
                episode_rows.append(
                    {
                        "Agent": result["algorithm"],
                        "Episode": index,
                        "Reward": reward,
                        "Steps": result["episode_steps"][index - 1],
                        "Success": bool(result["episode_successes"][index - 1]),
                    }
                )
        csv_data = pd.DataFrame(episode_rows).to_csv(index=False).encode("utf-8")
        st.download_button(
            "↓  Export episode results (CSV)",
            data=csv_data,
            file_name="rl_simulation_episode_results.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with charts_col:
        reward_chart, success_chart = st.columns(2)
        with reward_chart:
            figure = px.bar(
                results_table,
                x="Agent",
                y="Average reward",
                color="Agent",
                title="Average reward per agent",
                color_discrete_sequence=["#45d6d0", "#5da9ff", "#70e0a1", "#a78bfa", "#f6bd60", "#fb7185", "#38bdf8"],
            )
            figure.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Reward")
            figure.update_xaxes(tickangle=-20)
            st.plotly_chart(figure, use_container_width=True)
        with success_chart:
            figure = px.bar(
                results_table,
                x="Agent",
                y="Success rate",
                color="Agent",
                title="Success rate per agent",
                color_discrete_sequence=["#45d6d0", "#5da9ff", "#70e0a1", "#a78bfa", "#f6bd60", "#fb7185", "#38bdf8"],
            )
            figure.update_yaxes(range=[0, 1], tickformat=".0%")
            figure.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Success")
            figure.update_xaxes(tickangle=-20)
            st.plotly_chart(figure, use_container_width=True)

        episode_frame = pd.DataFrame(episode_rows)
        distribution_col, evolution_col = st.columns(2)
        with distribution_col:
            figure = px.box(
                episode_frame,
                x="Agent",
                y="Reward",
                color="Agent",
                title="Reward distribution",
                points="outliers",
            )
            figure.update_layout(showlegend=False, xaxis_title=None)
            figure.update_xaxes(tickangle=-20)
            st.plotly_chart(figure, use_container_width=True)
        with evolution_col:
            figure = px.line(
                episode_frame,
                x="Episode",
                y="Reward",
                color="Agent",
                title="Reward evolution by episode",
                color_discrete_sequence=["#45d6d0", "#5da9ff", "#70e0a1", "#a78bfa", "#f6bd60", "#fb7185", "#38bdf8"],
            )
            figure.update_layout(xaxis_title="Evaluation episode", yaxis_title="Reward")
            st.plotly_chart(figure, use_container_width=True)

    comparison = px.scatter(
        results_table,
        x="Average steps",
        y="Average reward",
        color="Agent",
        size="Success rate",
        hover_name="Agent",
        title="Agent comparison · reward, steps and success rate",
        color_discrete_sequence=["#45d6d0", "#5da9ff", "#70e0a1", "#a78bfa", "#f6bd60", "#fb7185", "#38bdf8"],
    )
    comparison.update_layout(xaxis_title="Average steps (lower is better)", yaxis_title="Average reward (higher is better)")
    st.plotly_chart(comparison, use_container_width=True)

errors = st.session_state.get("last_errors", [])
if errors:
    with st.expander("Evaluation errors"):
        st.json(errors)

st.markdown('<div class="section-kicker">Model library</div>', unsafe_allow_html=True)
st.caption("Large number: average of all trainings of the method, as in the notebook. "
           "Best model: the training chosen on validation starts; it is the one that drives on this page. All on 1,000 test starts.")
model_columns = st.columns(3)
for index, (key, spec) in enumerate(agents.items()):
    reference = spec.get("reference_metrics", {})
    reference_reward = reference.get("reference_mean_reward")
    reference_text = f"{reference_reward:.2f}" if reference_reward is not None else "Not recorded"
    reference_success = reference.get("reference_success_rate")
    success_text = f"{reference_success:.0%}" if reference_success is not None else "—"
    reference_steps = reference.get("reference_mean_steps")
    steps_text = f"{reference_steps:.1f}" if reference_steps is not None else "—"
    trainings = spec["all_trainings"]
    model_type = spec["model_type"]
    model_badge = {
        "q_table": "Q",
        "dqn": "NN",
        "ppo": "π",
    }.get(model_type, "RL")
    architecture = (
        f"{spec['n_bins']} × {spec['n_bins']} discretized states"
        if model_type == "q_table"
        else "VecNormalize paired" if model_type == "ppo" else "Saved neural policy"
    )
    model_columns[index % len(model_columns)].markdown(
        f'<div class="model-card">'
        f'<div class="model-card-head"><span class="model-icon">{model_badge}</span>'
        f'<span class="model-family">{escape(spec["family"])}</span>'
        f'<span class="model-ready">PRE-TRAINED</span></div>'
        f'<div class="model-name">{escape(spec["name"])}</div>'
        f'<div class="model-score"><strong>{trainings["mean_reward"]:.2f}</strong>'
        f'<span>± {trainings["std_reward"]:.2f} · AVERAGE OF {trainings["count"]} TRAININGS</span></div>'
        f'<div class="model-stats"><span>BEST MODEL, USED HERE<b>{reference_text}</b></span></div>'
        f'<div class="model-stats"><span>SUCCESS RATE<b>{success_text}</b></span>'
        f'<span>AVG STEPS<b>{steps_text}</b></span></div>'
        f'<div class="model-meta">{escape(architecture)}</div></div>',
        unsafe_allow_html=True,
    )
    if index % len(model_columns) == len(model_columns) - 1:
        model_columns = st.columns(3)

st.caption(
    "RL Simulation Studio · MountainCar-v0 · saved policies only · "
    "all displayed competition metrics are recalculated from actual evaluation episodes."
)
