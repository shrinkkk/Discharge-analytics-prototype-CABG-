"""
charts.py — Plotly chart builders for the dashboard.

All chart functions return a plotly.graph_objects.Figure.
No Streamlit imports — charts are pure Plotly, rendered by the caller.
"""

import plotly.graph_objects as go
import pandas as pd
from config import COLORS

# ── Shared layout ────────────────────────────────────────────────────────────
BASE_LAYOUT = dict(
    height=200,
    margin=dict(l=40, r=16, t=10, b=30),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(size=11, color="#52514e"),
    xaxis=dict(gridcolor="#f0efec", showgrid=False),
    yaxis=dict(gridcolor="#f0efec", gridwidth=1),
    hovermode="x unified",
)


def _resolve_colors(color_keys: list[str]) -> list[str]:
    """Convert color key names (e.g., 'blue') to hex values."""
    return [COLORS.get(c, c) for c in color_keys]


# ═══════════════════════════════════════════════════════════════════════════════
# LINE CHART (vitals, labs, scores)
# ═══════════════════════════════════════════════════════════════════════════════

def make_line_chart(
    df: pd.DataFrame,
    x_col: str,
    y_cols: list[str],
    color_keys: list[str],
    y_range: list | None = None,
    normal_band: list | None = None,
    names: list[str] | None = None,
    percentile_bands: pd.DataFrame | None = None,
) -> go.Figure:
    """
    Build a line chart for one or more metrics.

    Args:
        df: Vitals DataFrame.
        x_col: Column for x-axis (usually "post_op_day").
        y_cols: Column(s) to plot.
        color_keys: Color key(s) from config.COLORS (e.g., ["blue", "teal"]).
        y_range: [min, max] for y-axis.
        normal_band: [low, high] to shade the normal range.
        names: Display names for legend (multi-line charts).
        percentile_bands: DataFrame with columns [post_op_day, p25, p50, p75]
                          to show age-group comparison bands.

    Returns:
        Plotly Figure.
    """
    colors = _resolve_colors(color_keys)
    fig = go.Figure()

    # Normal range shading
    if normal_band:
        fig.add_hrect(
            y0=normal_band[0], y1=normal_band[1],
            fillcolor="rgba(29,158,117,0.06)", line_width=0,
            annotation_text="Normal", annotation_position="top right",
            annotation_font=dict(size=10, color="#0f6e56"),
        )

    # Age-group percentile bands (if provided)
    if percentile_bands is not None and not percentile_bands.empty:
        fig.add_trace(go.Scatter(
            x=percentile_bands["post_op_day"],
            y=percentile_bands["p75"],
            mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=percentile_bands["post_op_day"],
            y=percentile_bands["p25"],
            mode="lines", line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(42,120,214,0.08)",
            name="Age group 25th–75th %ile",
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=percentile_bands["post_op_day"],
            y=percentile_bands["p50"],
            mode="lines",
            line=dict(color="rgba(42,120,214,0.3)", width=1, dash="dash"),
            name="Age group median",
            hoverinfo="skip",
        ))

    # Patient's actual data
    for i, col in enumerate(y_cols):
        name = names[i] if names else col
        fig.add_trace(go.Scatter(
            x=df[x_col], y=df[col],
            mode="lines+markers",
            name=name,
            line=dict(color=colors[i], width=2.5),
            marker=dict(size=5),
        ))

    # Layout
    layout = {**BASE_LAYOUT}
    if y_range:
        layout["yaxis"] = {**layout["yaxis"], "range": y_range}
    if len(y_cols) > 1 or percentile_bands is not None:
        layout["legend"] = dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="left", x=0, font=dict(size=10),
        )
    else:
        layout["showlegend"] = False

    fig.update_layout(**layout)
    return fig
