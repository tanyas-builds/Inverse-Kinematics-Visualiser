"""
Plotly 3D visualization of a serial manipulator: renders the arm as a
polyline through its joint origins, draws the end-effector's coordinate
frame (and the target's, when an orientation is being matched), and builds
an animated figure that interpolates in joint space between a start and end
configuration.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from src.kinematics import ArmModel, forward_kinematics

LINK_COLOR = "#3B6E8F"
JOINT_COLOR = "#1F2937"
EE_COLOR = "#E4572E"
TARGET_COLOR = "#2A9D8F"
BASE_COLOR = "#6B7280"
# Conventional RGB = xyz colouring for coordinate-frame axes.
FRAME_AXIS_COLORS = ("#D62828", "#2A9D4B", "#1D4ED8")


def _arm_trace(origins: np.ndarray) -> go.Scatter3d:
    return go.Scatter3d(
        x=origins[:, 0], y=origins[:, 1], z=origins[:, 2],
        mode="lines+markers",
        line=dict(color=LINK_COLOR, width=10),
        marker=dict(size=6, color=JOINT_COLOR),
        name="arm",
        showlegend=False,
    )


def _ee_trace(origins: np.ndarray, size: int = 8) -> go.Scatter3d:
    ee = origins[-1]
    return go.Scatter3d(
        x=[ee[0]], y=[ee[1]], z=[ee[2]],
        mode="markers",
        marker=dict(size=size, color=EE_COLOR, symbol="diamond"),
        name="end effector",
    )


def _target_trace(target: np.ndarray, size: int = 9) -> go.Scatter3d:
    return go.Scatter3d(
        x=[target[0]], y=[target[1]], z=[target[2]],
        mode="markers",
        marker=dict(size=size, color=TARGET_COLOR, symbol="x"),
        name="target",
    )


def _base_trace() -> go.Scatter3d:
    return go.Scatter3d(
        x=[0], y=[0], z=[0],
        mode="markers",
        marker=dict(size=7, color=BASE_COLOR, symbol="square"),
        name="base",
    )


def _frame_traces(
    origin: np.ndarray, rotation: np.ndarray, length: float, dashed: bool,
) -> list[go.Scatter3d]:
    """Three short lines along the columns of `rotation` (the frame's x, y,
    z axes), coloured red/green/blue. Solid for the end-effector, dashed
    for the target, so you can see at a glance how far apart they are."""
    traces = []
    for axis, color in enumerate(FRAME_AXIS_COLORS):
        tip = origin + length * rotation[:, axis]
        traces.append(go.Scatter3d(
            x=[origin[0], tip[0]], y=[origin[1], tip[1]], z=[origin[2], tip[2]],
            mode="lines",
            line=dict(color=color, width=7, dash="dash" if dashed else "solid"),
            showlegend=False,
            hoverinfo="skip",
        ))
    return traces


def _scene_traces(
    arm: ArmModel, q: np.ndarray, target: np.ndarray, target_rotation: np.ndarray | None,
) -> list[go.Scatter3d]:
    """Every trace for one frame, always in the same order and count —
    Plotly animation frames are matched to the base figure's traces by
    position, so a frame with a different trace count breaks playback."""
    fk = forward_kinematics(arm, q)
    origins = fk["origins"]
    frame_len = 0.18 * arm.max_reach()  # long enough to read past the markers
    # With a target frame drawn, the frames themselves show where the
    # end-effector and target are; full-size markers would hide them.
    marker_size = 4 if target_rotation is not None else None
    traces = [
        _arm_trace(origins),
        _ee_trace(origins, size=marker_size or 8),
        _target_trace(target, size=marker_size or 9),
        _base_trace(),
    ]
    traces += _frame_traces(origins[-1], fk["ee_rotation"], frame_len, dashed=False)
    if target_rotation is not None:
        traces += _frame_traces(target, target_rotation, frame_len, dashed=True)
    return traces


def _axis_range(arm: ArmModel, target: np.ndarray) -> list[float]:
    reach = arm.max_reach()
    span = max(reach, float(np.max(np.abs(target))) * 1.2, 0.1)
    return [-span * 1.1, span * 1.1]


def build_animation_figure(
    arm: ArmModel,
    q_start: np.ndarray,
    q_end: np.ndarray,
    target: np.ndarray,
    n_frames: int = 30,
    target_rotation: np.ndarray | None = None,
) -> go.Figure:
    """An animated figure interpolating joint-by-joint from q_start to q_end,
    with the target and base drawn as static reference points throughout.
    Pass `target_rotation` to also draw the target's coordinate frame."""
    alphas = np.linspace(0.0, 1.0, n_frames)
    frames = []
    for i, alpha in enumerate(alphas):
        q = q_start + alpha * (q_end - q_start)
        frames.append(go.Frame(data=_scene_traces(arm, q, target, target_rotation), name=str(i)))

    fig = go.Figure(data=_scene_traces(arm, q_start, target, target_rotation), frames=frames)

    axis_range = _axis_range(arm, target)
    fig.update_layout(
        scene=dict(
            xaxis=dict(range=axis_range, title="x (m)"),
            yaxis=dict(range=axis_range, title="y (m)"),
            zaxis=dict(range=[min(0.0, axis_range[0]), axis_range[1]], title="z (m)"),
            aspectmode="cube",
        ),
        margin=dict(l=0, r=0, t=30, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01),
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            y=1, x=0, xanchor="left", yanchor="top",
            buttons=[
                dict(label="Play", method="animate", args=[None, {
                    "frame": {"duration": 40, "redraw": True},
                    "fromcurrent": True, "transition": {"duration": 0},
                }]),
                dict(label="Pause", method="animate", args=[[None], {
                    "frame": {"duration": 0, "redraw": False},
                    "mode": "immediate",
                }]),
            ],
        )],
        sliders=[dict(
            steps=[dict(
                method="animate",
                args=[[str(i)], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
                label="",
            ) for i in range(n_frames)],
            x=0.1, y=0, len=0.85,
        )],
    )
    return fig


def build_static_figure(
    arm: ArmModel, q: np.ndarray, target: np.ndarray, target_rotation: np.ndarray | None = None,
) -> go.Figure:
    """A single-frame figure — the arm where it is, with the target marker
    (and target frame, if given) at the live slider values."""
    fig = go.Figure(data=_scene_traces(arm, q, target, target_rotation))
    axis_range = _axis_range(arm, target)
    fig.update_layout(
        scene=dict(
            xaxis=dict(range=axis_range, title="x (m)"),
            yaxis=dict(range=axis_range, title="y (m)"),
            zaxis=dict(range=[min(0.0, axis_range[0]), axis_range[1]], title="z (m)"),
            aspectmode="cube",
        ),
        margin=dict(l=0, r=0, t=30, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01),
    )
    return fig
