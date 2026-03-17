import io
import math
from contextlib import redirect_stdout
from datetime import datetime

import plotly.graph_objects as go
import streamlit as st

from paper_gap_agent import run_paper_gap_pipeline


TREND_COLORS = {
    "growing": "#1f9d55",
    "stable": "#1f77b4",
    "declining": "#d62728",
    "insufficient data": "#9467bd",
    "unknown": "#7f7f7f",
}


def _build_subtopic_rows(subtopics: dict, trends: dict) -> list[dict]:
    rows: list[dict] = []
    for name, stats in subtopics.items():
        paper_count = int(stats.get("paper_count", 0))
        avg_citations = float(stats.get("avg_citations", 0))
        total_citations = int(stats.get("total_citations", 0))
        trend = trends.get(name, {}).get("trend", "unknown")
        gap_score = avg_citations / max(1, paper_count)
        rows.append(
            {
                "subtopic": name,
                "paper_count": paper_count,
                "avg_citations": avg_citations,
                "total_citations": total_citations,
                "trend": trend,
                "gap_score": gap_score,
            }
        )
    return sorted(rows, key=lambda r: r["paper_count"], reverse=True)


def _build_trend_rows(trends: dict) -> list[dict]:
    rows: list[dict] = []
    for subtopic, data in trends.items():
        counts = data.get("counts_by_year", {})
        for year_str, count in counts.items():
            rows.append(
                {
                    "subtopic": subtopic,
                    "year": int(year_str),
                    "count": int(count),
                }
            )
    return sorted(rows, key=lambda r: (r["subtopic"], r["year"]))


def render_bar_chart(subtopic_rows: list[dict]) -> None:
    fig = go.Figure(
        data=[
            go.Bar(
                x=[r["subtopic"] for r in subtopic_rows],
                y=[r["paper_count"] for r in subtopic_rows],
                marker=dict(
                    color=[r["avg_citations"] for r in subtopic_rows],
                    colorscale="Viridis",
                    colorbar=dict(title="Avg citations"),
                ),
                hovertemplate=(
                    "Subtopic: %{x}<br>"
                    "Paper count: %{y}<br>"
                    "Avg citations: %{marker.color:.1f}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title="Subtopic Coverage (Bar)",
        xaxis_title="Subtopic",
        yaxis_title="Number of papers",
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_trend_chart(trend_rows: list[dict], subtopic_rows: list[dict]) -> None:
    fig = go.Figure()
    shown = {r["subtopic"] for r in subtopic_rows}
    for subtopic in shown:
        points = [r for r in trend_rows if r["subtopic"] == subtopic]
        if not points:
            continue
        fig.add_trace(
            go.Scatter(
                x=[p["year"] for p in points],
                y=[p["count"] for p in points],
                mode="lines+markers",
                name=subtopic,
                line=dict(
                    color=TREND_COLORS.get(
                        next(
                            (s["trend"] for s in subtopic_rows if s["subtopic"] == subtopic),
                            "unknown",
                        ),
                        "#7f7f7f",
                    )
                ),
            )
        )
    fig.update_layout(
        title="Publication Trends by Subtopic (Line Chart)",
        xaxis_title="Year",
        yaxis_title="Publications",
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_gap_scatter(subtopic_rows: list[dict]) -> None:
    max_total = max((r["total_citations"] for r in subtopic_rows), default=1)
    sizes = [12 + (r["total_citations"] / max_total) * 42 for r in subtopic_rows]
    fig = go.Figure(
        data=[
            go.Scatter(
                x=[r["paper_count"] for r in subtopic_rows],
                y=[r["avg_citations"] for r in subtopic_rows],
                mode="markers+text",
                text=[r["subtopic"] for r in subtopic_rows],
                textposition="top center",
                marker=dict(
                    size=sizes,
                    color=[TREND_COLORS.get(r["trend"], "#7f7f7f") for r in subtopic_rows],
                    line=dict(color="#222", width=1),
                ),
                hovertemplate=(
                    "Subtopic: %{text}<br>"
                    "Coverage (papers): %{x}<br>"
                    "Importance (avg citations): %{y}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title="Coverage vs Importance (Gap Scatter)",
        xaxis_title="Coverage: paper count",
        yaxis_title="Importance: avg citations",
        height=440,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_solar_gap_map(topic: str, subtopic_rows: list[dict]) -> None:
    if not subtopic_rows:
        return

    ranked = sorted(subtopic_rows, key=lambda r: r["gap_score"], reverse=True)
    max_gap = max((r["gap_score"] for r in ranked), default=1.0)

    orbit_lines: list[tuple[float, float]] = []
    planet_x: list[float] = []
    planet_y: list[float] = []
    planet_size: list[float] = []
    planet_color: list[str] = []
    planet_text: list[str] = []

    n = len(ranked)
    for i, row in enumerate(ranked):
        angle = (2 * math.pi * i) / max(1, n)
        norm_gap = row["gap_score"] / max_gap if max_gap else 0.0
        radius = 1.2 + (1.0 - norm_gap) * 2.6
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)

        orbit_lines.append((x, y))
        planet_x.append(x)
        planet_y.append(y)
        planet_size.append(14 + min(38, row["avg_citations"] / 8))
        planet_color.append(TREND_COLORS.get(row["trend"], "#7f7f7f"))
        planet_text.append(
            (
                f"{row['subtopic']}<br>"
                f"Gap score: {row['gap_score']:.2f}<br>"
                f"Papers: {row['paper_count']}<br>"
                f"Avg citations: {row['avg_citations']:.1f}"
            )
        )

    fig = go.Figure()
    for x, y in orbit_lines:
        fig.add_trace(
            go.Scatter(
                x=[0.0, x],
                y=[0.0, y],
                mode="lines",
                line=dict(color="#8892a0", width=1),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[0],
            mode="markers+text",
            text=[topic],
            textposition="bottom center",
            marker=dict(size=46, color="#f4b400", line=dict(color="#8f6500", width=2)),
            name="Sun (field)",
            hovertemplate="Field: %{text}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=planet_x,
            y=planet_y,
            mode="markers",
            marker=dict(size=planet_size, color=planet_color, line=dict(color="#1f2937", width=1)),
            text=planet_text,
            hovertemplate="%{text}<extra></extra>",
            name="Subtopics (planets)",
        )
    )
    fig.update_layout(
        title="Sun-Planets Gap System (closer orbit = stronger gap score)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
        height=520,
        showlegend=False,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


st.set_page_config(page_title="PaperGap UI", layout="wide")

st.title("PaperGap: Research Gap Identification")
st.caption(
    "Run OpenAlex + NVIDIA Nemotron analysis and generate research gap reports."
)

with st.sidebar:
    st.header("Run Settings")
    topic = st.text_input(
        "Research topic",
        value="federated learning in healthcare",
        help="Example: transformer models for protein folding",
    )
    year_from = st.number_input("Start year", min_value=1990, max_value=2100, value=2023)
    year_to = st.number_input("End year", min_value=1990, max_value=2100, value=2026)

    run_clicked = st.button("Run Analysis", type="primary", use_container_width=True)

st.markdown("---")

if run_clicked:
    if year_from > year_to:
        st.error("Start year must be less than or equal to end year.")
        st.stop()

    with st.spinner("Running pipeline (OpenAlex fetch + Nemotron reasoning)..."):
        logs_buffer = io.StringIO()
        try:
            with redirect_stdout(logs_buffer):
                run_result = run_paper_gap_pipeline(topic, int(year_from), int(year_to))
        except Exception as exc:
            st.error(f"Run failed: {exc}")
            st.text_area("Logs", value=logs_buffer.getvalue(), height=240)
            st.stop()

    report_md = run_result["report_body"]
    subtopic_rows = _build_subtopic_rows(run_result["subtopics"], run_result["trends"])
    trend_rows = _build_trend_rows(run_result["trends"])

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.success(f"Completed at {timestamp}")

    metrics = st.columns(3)
    metrics[0].metric("Papers analyzed", f"{len(run_result['papers'])}")
    metrics[1].metric("Subtopics", f"{len(subtopic_rows)}")
    growing = sum(1 for r in subtopic_rows if r["trend"] == "growing")
    metrics[2].metric("Growing subtopics", f"{growing}")

    if subtopic_rows:
        top_gap = max(subtopic_rows, key=lambda r: r["gap_score"])
        st.info(
            "Top gap signal: "
            f"{top_gap['subtopic']} "
            f"(gap score {top_gap['gap_score']:.2f}, trend: {top_gap['trend']})"
        )
    else:
        st.info("Top gap signal: n/a")

    tab_visuals, tab_report, tab_logs = st.tabs([
        "Visual Reports",
        "Narrative Report",
        "Execution Logs",
    ])

    with tab_visuals:
        st.subheader("Visual Analytics Dashboard")
        render_bar_chart(subtopic_rows)
        render_trend_chart(trend_rows, subtopic_rows)
        render_gap_scatter(subtopic_rows)
        render_solar_gap_map(topic, subtopic_rows)

        st.subheader("Subtopic Data")
        st.dataframe(subtopic_rows, use_container_width=True)

    with tab_report:
        left, right = st.columns([3, 1])
        with left:
            st.subheader("Research Gap Report")
            st.markdown(report_md if report_md else "(No report body returned)")
        with right:
            st.subheader("Export")
            st.download_button(
                label="Download Markdown",
                data=report_md.encode("utf-8"),
                file_name=f"papergap_report_{topic.replace(' ', '_')[:40]}.md",
                mime="text/markdown",
                use_container_width=True,
            )
            st.caption(f"Saved file: {run_result['out_path']}")

    with tab_logs:
        st.text(logs_buffer.getvalue())
else:
    st.info("Set your topic and years in the sidebar, then click 'Run Analysis'.")
