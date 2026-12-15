# IK Visualizer

An interactive, browser-based inverse kinematics demo for a serial robotic
manipulator. Set a target end-effector position (and optionally its
orientation), the solver finds joint angles that reach it, and the arm
animates there — no ROS2, Gazebo, or
simulator install required to try it.

![Demo: solving for a target position on the 6-DOF arm](assets/demo.png)

## Why this exists

This is a portfolio piece built alongside a jerk-constrained trajectory
planning thesis (differentiable optimal-time planning on a 6-DOF arm,
validated on UR3/myCobot hardware). That work is deep but not accessible —
it needs MATLAB, a specific hardware setup, and domain background to
appreciate. This project asks a different question: can the same underlying
kinematics be made *immediately* graspable to someone with no robotics
background, in a browser, in one click?

It's deliberately scoped smaller than the thesis work. It solves for
end-effector position, or full 6-DOF pose (position + orientation) when
asked — see [Scope and honesty notes](#scope-and-honesty-notes) below for
what that does and doesn't guarantee.

## What it does

- Two arm presets: a 6-DOF arm using published UR3 DH parameters (the same
  class of hardware as the thesis work), and a simpler 3-DOF planar arm.
- Drag sliders to set a target (x, y, z), click **Solve & animate**, and
  watch the arm move from its current configuration to one that reaches the
  target — solved with damped least-squares (Levenberg-Marquardt-style)
  numerical IK, warm-started from the current pose so the motion is smooth
  rather than a jump cut.
- Toggle **Also match orientation** to set a target roll/pitch/yaw as well.
  The solver then matches full pose using the 6-row geometric Jacobian and
  an axis-angle orientation error, and the plot draws the end-effector's
  and target's coordinate frames (x/y/z = red/green/blue; solid =
  end-effector, dashed = target) so you can see them line up.
- Live joint-angle readout in degrees, and solver diagnostics (converged /
  not, final position and orientation error, iteration count) — an unreachable target is
  reported as unreachable, not silently faked.

## Running it locally

```bash
git clone <this-repo-url>
cd Inverse-Kinematics-Visualizer
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`).

## Deploying it as a shareable link

The whole point of a Streamlit app over a ROS2/RViz demo is that it's
shareable without asking anyone to install anything. The free path:

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
   GitHub, and click "New app."
3. Point it at this repo, branch `main`, main file `app.py`.
4. Deploy — you get a public URL you can drop straight into a resume, a
   LinkedIn post, or an email to a recruiter.

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

The tests aren't a formal verification suite — they're the checks that
matter for a demo like this: forward kinematics produces valid rotation
matrices, IK solutions actually satisfy the target when you re-run FK on
them (not just "the solver said it converged"), warm-starting keeps small
target moves from causing large joint jumps, and an intentionally
unreachable target is correctly reported as a failure rather than silently
approximated. For full-pose IK they also check the geometric Jacobian
against finite differences of forward kinematics, the orientation error
against an independent axis-angle construction (including the near-180°
case), and that a reachable position paired with an impossible orientation
is reported as a failure, not a half-success.

## Project structure

```
Inverse-Kinematics-Visualizer/
├── app.py                    # Streamlit UI
├── src/
│   ├── kinematics.py         # FK (DH parameters) + position / full-pose IK (damped least squares)
│   └── visualization.py      # Plotly 3D figure + frame-based animation
├── tests/
│   └── test_kinematics.py
├── assets/
│   └── demo.png
├── requirements.txt
└── requirements-dev.txt
```

## Scope and honesty notes

A few deliberate simplifications, stated up front rather than discovered by
a reviewer reading the code:

- **Position by default, full pose on request.** Position-only IK matches
  (x, y, z); orientation is whatever falls out of the chosen configuration.
  Full-pose IK also matches orientation, measured as the axis-angle between
  target and actual frames (not a difference of Euler angles, which wraps
  at ±180° and breaks down at gimbal lock). A weight (metres per radian)
  balances the two errors inside each solver step, but convergence is
  checked on each in its own units: 0.1 mm and about 0.06°.
- **Full-pose IK is local, not exhaustive.** A UR3 pose has a handful of
  isolated joint solutions (elbow up/down, wrist flipped, …). The solver
  warm-starts from the current pose, then tries 20 random restarts; on
  random reachable poses that finds a solution about 97% of the time. The
  misses are poses whose solutions all sit near joint limits — they're
  reported as not converged, never faked. An analytic UR3 solver would
  find all of them, but wouldn't generalise to the other preset.
- **Redundancy.** For a position-only target the 6-DOF arm has 3 spare
  degrees of freedom, so infinitely many joint configurations reach a given
  point; the solver returns whichever is nearest the arm's current pose.
  Using that slack deliberately — joint-limit-aware null-space projection,
  e.g. keeping joints away from their limits — isn't implemented yet. It
  needs redundancy to work with, so it applies to position-only mode or a
  7-DOF arm, not full-pose IK on this 6-DOF one.
- **UR3 DH parameters, not a UR3 controller.** The 6-DOF preset uses
  published UR3 kinematic parameters as a realistic example arm. This is a
  kinematics visualization, not a driver for physical UR3 hardware.
- **Slider ranges are sampled, not guaranteed.** `max_reach()` (sum of link
  lengths) badly overstates the workspace, so the position sliders are
  instead sized by `workspace_bounds()`, which samples forward kinematics.
  The true workspace is a non-convex shape, not a box, so some slider
  positions are still unreachable — and far fewer position + orientation
  combinations are. The solver's convergence check is the real source of
  truth on reachability, which is why the UI surfaces it explicitly rather
  than just drawing the arm wherever the solver landed.

## Related work

- [Differentiable Jerk-Constrained Optimal-Time Trajectory Planning](https://github.com/tanyas-builds/Differentiable-Jerk-Constrained-Optimal-Time-Trajectory-Planning-for-Robotic-Systems) — the thesis repo this project
  sits alongside: differentiable optimal-time trajectory planning with jerk
  constraints, validated on physical UR3/myCobot hardware.
- [Moveit2-jerk-bridge](https://github.com/tanyas-builds/Moveit2-jerk-bridge) — compares MoveIt2's default
  planner timing against the same jerk-limiting idea, on a simulated Panda arm.
