"""
Inverse Kinematics Visualizer — interactive Streamlit app.

Pick a target end-effector position (and, optionally, orientation), solve
for the joint angles that reach it (damped least-squares IK, warm-started
from the arm's current pose), and watch it animate there. Runs entirely in the browser via Streamlit + Plotly
— no ROS2 / simulator install required to view it.
"""
import numpy as np
import streamlit as st

from src.kinematics import (
    ARM_PRESETS,
    forward_kinematics,
    rotation_to_rpy,
    rpy_to_rotation,
    solve_ik,
    workspace_bounds,
)
from src.visualization import build_animation_figure, build_static_figure

st.set_page_config(page_title="IK Visualizer", layout="wide")

PRESET_LABELS = {
    "ur3_6dof": "6-DOF arm (UR3-like)",
    "planar_3dof": "3-DOF planar arm",
}

# Degenerate-axis threshold (meters): an axis narrower than this across the
# sampled workspace (e.g. z for the planar arm, which is confined to a
# single plane) is treated as fixed rather than rendered as a slider —
# letting the user drag a slider for an axis the arm structurally cannot
# move along is exactly what produced "I can't find a working target"
# in practice.
_FIXED_AXIS_TOL = 1e-3
# Same idea for orientation (radians): roll or pitch that never changes
# across the sampled workspace (both are always 0 for the planar arm, which
# can only turn about z) gets a fixed readout instead of a slider.
_FIXED_ANGLE_TOL = 1e-3


@st.cache_data(show_spinner=False)
def _cached_workspace_bounds(preset_key: str):
    """Sampling the workspace does a few hundred forward-kinematics calls —
    cheap, but not free enough to redo on every Streamlit rerun (every
    widget interaction reruns the whole script). Cached per preset so it
    only runs once per preset switch."""
    arm = ARM_PRESETS[preset_key]()
    lo, hi = workspace_bounds(arm)
    return lo, hi


@st.cache_data(show_spinner=False)
def _cached_fixed_rpy(preset_key: str):
    """Which of roll/pitch/yaw this arm can't change at all, and the value
    they're stuck at (None for axes that do vary). Sampled, like the
    position bounds, rather than special-cased per preset."""
    arm = ARM_PRESETS[preset_key]()
    rng = np.random.default_rng(20260909)
    qs = rng.uniform(arm.joint_limits[:, 0], arm.joint_limits[:, 1], size=(300, arm.n_joints))
    rpys = np.array([rotation_to_rpy(forward_kinematics(arm, q)["ee_rotation"]) for q in qs])
    fixed = []
    for i in range(3):
        spread = np.ptp(rpys[:, i])
        fixed.append(float(np.median(rpys[:, i])) if spread < _FIXED_ANGLE_TOL else None)
    return fixed


def _random_reachable_pose(arm, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A random *valid* joint configuration's end-effector position and
    roll/pitch/yaw (degrees) — used by the "Jump to reachable point" button
    so finding a target that actually works doesn't require trial and error
    against slider bounds that are, at best, a loose approximation of the
    true (non-convex) workspace. Position and orientation come from the
    same configuration, so the pair is reachable together, not just
    separately."""
    q = rng.uniform(arm.joint_limits[:, 0], arm.joint_limits[:, 1])
    fk = forward_kinematics(arm, q)
    return fk["ee_position"], np.degrees(rotation_to_rpy(fk["ee_rotation"]))


def _init_state_for_preset(preset_key: str):
    arm = ARM_PRESETS[preset_key]()
    st.session_state.preset_key = preset_key
    st.session_state.q_current = np.zeros(arm.n_joints)
    # A fixed seed (not np.random.default_rng() with no seed) so the default
    # target is reproducible across reruns/preset switches rather than
    # jumping around — but still a guaranteed-reachable point (see
    # _random_reachable_target), not derived from the loose max_reach()
    # formula, which could place the default itself outside the real
    # workspace.
    st.session_state.target, st.session_state.target_rpy = _random_reachable_pose(
        arm, np.random.default_rng(42)
    )
    st.session_state.last_result = None
    st.session_state.figure = build_static_figure(arm, st.session_state.q_current, st.session_state.target)


if "preset_key" not in st.session_state:
    _init_state_for_preset("ur3_6dof")

st.title("Inverse Kinematics Visualizer")
st.caption(
    "General N-DOF serial-manipulator IK demo — damped least-squares IK for position "
    "or full pose (position + orientation), warm-started from the arm's current pose "
    "for smooth motion."
)

with st.sidebar:
    st.header("Arm")
    preset_key = st.radio(
        "Preset",
        options=list(PRESET_LABELS.keys()),
        format_func=lambda k: PRESET_LABELS[k],
        index=list(PRESET_LABELS.keys()).index(st.session_state.preset_key),
    )
    if preset_key != st.session_state.preset_key:
        _init_state_for_preset(preset_key)
        st.rerun()

    arm = ARM_PRESETS[st.session_state.preset_key]()
    reach = arm.max_reach()
    lo, hi = _cached_workspace_bounds(st.session_state.preset_key)

    st.header("Target position")

    axis_labels = ("x (m)", "y (m)", "z (m)")
    tvals = []
    for i, label in enumerate(axis_labels):
        if hi[i] - lo[i] < _FIXED_AXIS_TOL:
            # This axis is (effectively) fixed across the whole sampled
            # workspace — e.g. z for the planar arm, which only moves in
            # one plane. Rendering a slider here would let the user "pick"
            # a value that is structurally unreachable no matter what the
            # solver does; show the fixed value instead.
            fixed_val = float((lo[i] + hi[i]) / 2.0)
            st.caption(f"{label}: fixed at {fixed_val:.3f} (this arm can't move along this axis)")
            tvals.append(fixed_val)
        else:
            current = float(np.clip(st.session_state.target[i], lo[i], hi[i]))
            tvals.append(st.slider(label, float(lo[i]), float(hi[i]), current, step=0.01))
    target = np.array(tvals)

    st.header("Target orientation")
    match_orientation = st.toggle(
        "Also match orientation",
        value=st.session_state.get("match_orientation", False),
        help="Off: only the end-effector position is matched (orientation is whatever "
             "the solution happens to give). On: position and orientation are both matched.",
    )
    st.session_state.match_orientation = match_orientation
    target_rotation = None
    if match_orientation:
        fixed_rpy = _cached_fixed_rpy(st.session_state.preset_key)
        angle_specs = (("roll (°)", -180.0, 180.0), ("pitch (°)", -90.0, 90.0), ("yaw (°)", -180.0, 180.0))
        rpy_vals = []
        for i, (label, a_lo, a_hi) in enumerate(angle_specs):
            if fixed_rpy[i] is not None:
                fixed_deg = float(np.degrees(fixed_rpy[i]))
                st.caption(f"{label}: fixed at {fixed_deg:.0f} (this arm can't rotate about this axis)")
                rpy_vals.append(fixed_deg)
            else:
                current = float(np.clip(st.session_state.target_rpy[i], a_lo, a_hi))
                rpy_vals.append(st.slider(label, a_lo, a_hi, current, step=1.0))
        st.session_state.target_rpy = np.array(rpy_vals)
        target_rotation = rpy_to_rotation(*np.radians(rpy_vals))
        if st.button("Use arm's current orientation", use_container_width=True):
            ee_rot = forward_kinematics(arm, st.session_state.q_current)["ee_rotation"]
            st.session_state.target_rpy = np.degrees(rotation_to_rpy(ee_rot))
            st.rerun()
        st.caption("Roll/pitch/yaw are Z-Y-X Euler angles in the world frame. On the plot, "
                   "x/y/z axes are red/green/blue: solid = end-effector, dashed = target.")

    st.divider()
    solve_clicked = st.button("Solve & animate", type="primary", use_container_width=True)
    if st.button("🎯 Jump to a reachable point", use_container_width=True):
        rng = np.random.default_rng()
        st.session_state.target, st.session_state.target_rpy = _random_reachable_pose(arm, rng)
        st.rerun()
    reset_clicked = st.button("Reset arm to home", use_container_width=True)

    st.divider()
    st.caption(
        f"Slider ranges above are sampled from {arm.n_joints}-joint forward kinematics "
        f"(not a formula), so most positions you can pick are reachable — but the true "
        f"workspace is a non-convex shape, not a box, so some still won't be — and with "
        f"orientation matching on, far fewer position + orientation combinations are "
        f"reachable than positions alone. Use "
        f"**Jump to a reachable point** for a target that's guaranteed to solve. "
        f"(Naive sum-of-link-lengths upper bound, for reference: {reach:.3f} m.)"
    )

if reset_clicked:
    q_home = np.zeros(arm.n_joints)
    st.session_state.figure = build_animation_figure(
        arm, st.session_state.q_current, q_home, target, target_rotation=target_rotation
    )
    st.session_state.q_current = q_home
    st.session_state.last_result = None
    st.session_state.target = target

elif solve_clicked:
    with st.spinner("Solving…"):
        result = solve_ik(arm, target, q_init=st.session_state.q_current, target_rotation=target_rotation)
    st.session_state.figure = build_animation_figure(
        arm, st.session_state.q_current, result["q"], target, target_rotation=target_rotation
    )
    st.session_state.q_current = result["q"]
    st.session_state.last_result = result
    st.session_state.target = target

else:
    # Neither button was clicked this run — most commonly, the user just
    # dragged a target slider (or clicked "Jump to a reachable point",
    # which updates the target and reruns without going through Solve).
    # Redraw a static frame with the arm exactly where it already is but
    # the target marker at the *live* slider position, so a target change
    # is visibly reflected immediately. This is cheap (one forward-
    # kinematics call, not a 30-frame animation + IK solve), so it's not
    # worth gating behind an equality check. Without it, the plot only
    # ever updates on Solve/Reset, so moving a slider looks like it does
    # nothing at all — the number changes, the picture doesn't, and the
    # control reads as broken.
    st.session_state.figure = build_static_figure(
        arm, st.session_state.q_current, target, target_rotation=target_rotation
    )
    st.session_state.target = target

col_plot, col_info = st.columns([3, 1])

with col_plot:
    st.plotly_chart(st.session_state.figure, use_container_width=True, theme=None)

with col_info:
    st.subheader("Joint angles")
    q_display = np.degrees(st.session_state.q_current)
    for name, val in zip(arm.joint_names, q_display):
        st.metric(name, f"{val:.1f}°")

    st.subheader("Solver status")
    result = st.session_state.last_result
    if result is None:
        st.info("Set a target and click **Solve & animate**.")
    elif result["converged"]:
        st.success(f"Converged in {result['iterations']} iterations")
        st.caption(f"Final position error: {result['final_error']*1000:.3f} mm")
        if result["orientation_error"] is not None:
            st.caption(f"Final orientation error: {np.degrees(result['orientation_error']):.3f}°")
    else:
        st.error("Target likely unreachable")
        orient_note = (
            f" and {np.degrees(result['orientation_error']):.1f}° orientation error"
            if result["orientation_error"] is not None else ""
        )
        st.caption(
            f"Final position error: {result['final_error']*1000:.1f} mm{orient_note} after "
            f"{result['iterations']} iterations — arm was moved to its closest attempt. "
            f"Try **Jump to a reachable point** in the sidebar for a target that's "
            f"guaranteed to solve."
        )

st.divider()
with st.expander("How this works / scope notes"):
    st.markdown(
        """
- **Forward kinematics** uses standard Denavit-Hartenberg parameters. The
  6-DOF preset uses published UR3 DH parameters as a realistic example arm
  (chosen because it's the same class of hardware behind the trajectory-planning
  research this portfolio is built around) — it is a kinematic model, not a
  claim of controlling a physical UR3.
- **Inverse kinematics** uses damped least squares, warm-started from the
  arm's current configuration so nearby target moves produce nearby joint
  moves. If the warm start doesn't converge (can happen near singularities),
  it falls back to random restarts before reporting the target unreachable.
- **Position or full pose.** By default only end-effector *position* is
  matched (3-row position Jacobian). Turn on **Also match orientation** to
  match position *and* orientation (6-row geometric Jacobian). Orientation
  error is the axis-angle between target and actual frames, not a
  difference of Euler angles, which would wrap at ±180° and break down at
  gimbal lock; the roll/pitch/yaw sliders are only a way to enter a target.
- **Redundancy.** For a position-only target the 6-DOF arm has 3 spare
  degrees of freedom, so infinitely many joint solutions reach a given
  point — the solver returns the one nearest the arm's current pose. For a
  full pose there's no slack left: only a handful of isolated solutions
  (elbow up/down, wrist flipped, …), and occasionally all of them sit near
  joint limits where a local solver can miss them. It says so rather than
  pretending.
- **Slider ranges are sampled, not guessed.** The simplest bound (sum of
  link lengths) wildly overstates what's actually reachable — it assumes
  every link can line up straight, which real joint limits and DH offsets
  usually forbid. These sliders are instead fit to several hundred actual
  forward-kinematics samples, so most positions you pick are reachable —
  but the true workspace is a non-convex shape, not a box, so some slider
  positions still won't be. That's expected, not a bug: use **Jump to a
  reachable point** for a target that's guaranteed to solve.
"""
    )
