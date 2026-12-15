"""
Forward and inverse kinematics for a general N-DOF serial revolute manipulator.

Convention: standard (Denavit-Hartenberg) parameters, one row per joint:
    (a_i, alpha_i, d_i, theta_offset_i)

Forward kinematics composes, for each joint i:
    T_i = Rz(theta_i) * Tz(d_i) * Tx(a_i) * Rx(alpha_i)

where theta_i = theta_offset_i + q_i (q_i is the commanded joint angle).

IK is solved numerically with damped least squares (Levenberg-Marquardt
style), in one of two modes:

  * Position-only (default): match the end-effector (x, y, z) using the
    3-row position Jacobian. Orientation is whatever falls out of the
    chosen configuration. Robust, and on the 6-DOF arm it leaves 3 degrees
    of redundancy, so many joint configurations reach any given point.
  * Full pose: pass `target_rotation` to also match end-effector
    orientation, using the 6-row geometric Jacobian. Orientation error is
    measured with the axis-angle (log map) of R_target @ R_current.T,
    not by subtracting Euler angles, which wraps and goes singular. Metres
    and radians are put on a common scale by `orientation_weight` (a
    characteristic length, m/rad) for the step itself, but convergence is
    judged on each error separately, in its own units.

Both modes warm-start from the arm's current pose so the animation moves
smoothly rather than jumping to a distant solution.

Not yet handled: joint-limit-aware null-space projection. On this 6-DOF arm
full-pose IK has no redundancy left to project into (6 joints, 6
constraints); it becomes meaningful for position-only mode or a 7-DOF arm,
which will follow in further iterations of this code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class ArmModel:
    """A serial revolute manipulator defined by DH parameters."""

    name: str
    dh_params: np.ndarray  # shape (N, 4): columns are [a, alpha, d, theta_offset]
    joint_limits: np.ndarray  # shape (N, 2): [lower, upper] in radians
    joint_names: list[str] = field(default_factory=list)

    @property
    def n_joints(self) -> int:
        return self.dh_params.shape[0]

    def max_reach(self) -> float:
        """Sum of link lengths — a loose geometric upper bound on workspace
        radius. Kept for display/context, but it assumes every link can
        align collinearly, which joint limits and the specific DH offsets
        (e.g. an offset wrist) usually make impossible in practice — it
        overstates the true reachable region, sometimes substantially. Use
        `workspace_bounds()` instead when you need slider/plot ranges that
        are actually mostly inside the real workspace."""
        a = self.dh_params[:, 0]
        d = self.dh_params[:, 2]
        return float(np.sum(np.abs(a)) + np.sum(np.abs(d)))


def workspace_bounds(
    arm: ArmModel, n_samples: int = 1500, seed: int = 20260909, padding: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Approximate per-axis reachable bounds by sampling `n_samples` random
    valid joint configurations and reading off their end-effector positions.

    This exists because `ArmModel.max_reach()` (sum of link lengths) is a
    very loose upper bound: it assumes the arm can fully straighten in any
    direction, which real joint limits and DH offsets (e.g. an offset wrist)
    usually forbid. For the bundled UR3-like arm, `max_reach()` overstates
    the true reachable radius by roughly 20-50% depending on direction —
    which, fed into a uniform cube of target slider positions, means most
    slider positions a user can pick are not actually reachable at all. This
    returns a much tighter (lo, hi) box fit to the arm's *actual* sampled
    workspace, with a small padding fraction added so the box doesn't clip
    exactly at the sampled extremes. A fixed `seed` keeps the result (and
    therefore slider ranges) stable across reruns rather than jittering.

    Not exact (random sampling of joint space is not guaranteed to find the
    true extremes, and the real reachable set is generally a non-convex
    blob, not a box — some points inside this box are still unreachable),
    but far closer to reality than `max_reach()`'s formula, and good enough
    to size an interactive demo's controls sensibly.
    """
    rng = np.random.default_rng(seed)
    qs = rng.uniform(arm.joint_limits[:, 0], arm.joint_limits[:, 1], size=(n_samples, arm.n_joints))
    pts = np.array([forward_kinematics(arm, q)["ee_position"] for q in qs])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    pad = np.maximum((hi - lo) * padding, 1e-6)
    return lo - pad, hi + pad


def _dh_transform(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0],
    ])


def forward_kinematics(arm: ArmModel, q: np.ndarray) -> dict:
    """Compute every joint-frame transform for configuration q.

    Returns a dict with:
      - 'origins': (N+1, 3) array of joint origin positions in world frame,
        origins[0] is the base, origins[-1] is the end-effector.
      - 'z_axes': (N, 3) array, z_axes[i] is the rotation axis of joint i+1
        expressed in the world frame *before* that joint acts (needed for
        the Jacobian).
      - 'ee_position': (3,) end-effector position.
      - 'ee_rotation': (3, 3) end-effector rotation matrix.
    """
    n = arm.n_joints
    t = np.eye(4)
    origins = np.zeros((n + 1, 3))
    z_axes = np.zeros((n, 3))
    origins[0] = t[:3, 3]
    for i in range(n):
        a, alpha, d, theta_offset = arm.dh_params[i]
        z_axes[i] = t[:3, 2]  # joint i's axis, before this joint's own rotation
        theta = theta_offset + q[i]
        t = t @ _dh_transform(a, alpha, d, theta)
        origins[i + 1] = t[:3, 3]
    return {
        "origins": origins,
        "z_axes": z_axes,
        "ee_position": t[:3, 3].copy(),
        "ee_rotation": t[:3, :3].copy(),
    }


def _position_jacobian(arm: ArmModel, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fk = forward_kinematics(arm, q)
    origins, z_axes = fk["origins"], fk["z_axes"]
    ee = origins[-1]
    n = arm.n_joints
    jac = np.zeros((3, n))
    for i in range(n):
        jac[:, i] = np.cross(z_axes[i], ee - origins[i])
    return jac, ee


def _geometric_jacobian(arm: ArmModel, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full 6xN geometric Jacobian, world frame. Rows 0-2 map joint rates to
    end-effector linear velocity (same as `_position_jacobian`); rows 3-5
    map them to angular velocity, which for a revolute joint is simply that
    joint's axis. Returns (jacobian, ee_position, ee_rotation)."""
    fk = forward_kinematics(arm, q)
    origins, z_axes = fk["origins"], fk["z_axes"]
    ee = origins[-1]
    n = arm.n_joints
    jac = np.zeros((6, n))
    for i in range(n):
        jac[:3, i] = np.cross(z_axes[i], ee - origins[i])
        jac[3:, i] = z_axes[i]
    return jac, ee, fk["ee_rotation"]


def rotation_error(r_target: np.ndarray, r_current: np.ndarray) -> np.ndarray:
    """Orientation error as a world-frame axis-angle vector (radians): the
    rotation that takes r_current onto r_target, i.e. log(R_target R_current^T).

    Its direction is the rotation axis and its norm the angle, in [0, pi].
    This is the error that pairs with the angular rows of the geometric
    Jacobian (both are world-frame angular quantities), so a damped
    least-squares step on it drives the orientation straight toward the
    target. The near-pi case is handled separately because the usual
    formula divides by sin(angle), which goes to zero there."""
    r = r_target @ r_current.T
    cos_angle = np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.arccos(cos_angle))
    skew = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if angle < 1e-7:
        return 0.5 * skew  # first-order: log(R) ~ (R - R^T)/2
    if np.pi - angle < 1e-4:
        # R ~ 2 a a^T - I near pi, so the axis can be read off the diagonal.
        b = (r + np.eye(3)) / 2.0
        k = int(np.argmax(np.diag(b)))
        axis = b[:, k] / np.sqrt(max(b[k, k], 1e-12))
        if axis @ skew < 0:  # keep the sign consistent with the general branch
            axis = -axis
        return angle * axis / np.linalg.norm(axis)
    return angle / (2.0 * np.sin(angle)) * skew


def rpy_to_rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Rotation matrix from roll/pitch/yaw (radians), Z-Y-X convention:
    R = Rz(yaw) @ Ry(pitch) @ Rx(roll). Used only as a human-friendly way
    to *enter* a target orientation; the solver itself never works in
    Euler angles."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def rotation_to_rpy(r: np.ndarray) -> np.ndarray:
    """Inverse of `rpy_to_rotation`: (roll, pitch, yaw) in radians. At
    gimbal lock (pitch = +/-90 deg) roll and yaw are not unique; roll is
    set to 0 and the whole rotation about z goes into yaw."""
    sp = -r[2, 0]
    if abs(sp) > 1.0 - 1e-9:
        pitch = np.copysign(np.pi / 2.0, sp)
        return np.array([0.0, pitch, np.arctan2(-r[0, 1], r[1, 1])])
    pitch = np.arcsin(sp)
    roll = np.arctan2(r[2, 1], r[2, 2])
    yaw = np.arctan2(r[1, 0], r[0, 0])
    return np.array([roll, pitch, yaw])


_MAX_JOINT_STEP = 0.5  # rad, largest single-joint change per solver iteration


def _pose_errors(
    arm: ArmModel,
    q: np.ndarray,
    target_position: np.ndarray,
    target_rotation: np.ndarray | None,
    orientation_weight: float,
) -> tuple[np.ndarray, np.ndarray, float, float | None]:
    """Jacobian and stacked error for one configuration.

    Returns (jacobian, error_vector, position_error, orientation_error).
    In position-only mode the Jacobian is 3xN, the error is the 3-vector
    position error and orientation_error is None. In full-pose mode the
    Jacobian is 6xN with its angular rows scaled by `orientation_weight`,
    and the error is [position error; weight * axis-angle error], so one
    damped least-squares step trades metres and radians off consistently.
    """
    if target_rotation is None:
        jac, ee = _position_jacobian(arm, q)
        err = target_position - ee
        return jac, err, float(np.linalg.norm(err)), None
    jac, ee, rot = _geometric_jacobian(arm, q)
    pos_err = target_position - ee
    rot_err = rotation_error(target_rotation, rot)
    jac[3:] *= orientation_weight
    err = np.concatenate([pos_err, orientation_weight * rot_err])
    return jac, err, float(np.linalg.norm(pos_err)), float(np.linalg.norm(rot_err))


def _solve_ik_single_seed(
    arm: ArmModel,
    target_position: np.ndarray,
    q_init: np.ndarray,
    max_iters: int,
    tol: float,
    target_rotation: np.ndarray | None = None,
    orientation_tol: float = 1e-3,
    orientation_weight: float = 0.2,
) -> dict:
    """One Levenberg-Marquardt-style damped-least-squares run from a single
    seed. Damping is adapted each iteration (classic LM trust-region logic):
    a step that improves the error is accepted and damping is relaxed: a step
    that makes things worse is rejected and damping is tightened. This is
    what lets the same solver both take large confident steps when it's far
    from the target and avoid overshooting near singularities (e.g. a fully
    outstretched arm), which a fixed damping constant cannot do.

    "Improves" means a smaller weighted error norm (see `_pose_errors`);
    "converged" means the position error is under `tol` (metres) and, in
    full-pose mode, the orientation error is also under `orientation_tol`
    (radians), each checked in its own units."""
    q = q_init.copy()
    damping = 0.1

    def done(pos_e, rot_e):
        return pos_e < tol and (rot_e is None or rot_e < orientation_tol)

    jac, err, pos_e, rot_e = _pose_errors(arm, q, target_position, target_rotation, orientation_weight)
    err_norm = float(np.linalg.norm(err))
    iters_used = 0

    for it in range(max_iters):
        iters_used = it
        if done(pos_e, rot_e):
            break
        m = jac.shape[0]
        dq = jac.T @ np.linalg.solve(jac @ jac.T + damping ** 2 * np.eye(m), err)
        # Cap the step (a joint-space trust region). Near a singularity —
        # e.g. the fully outstretched all-zeros home pose — the raw step can
        # be several radians; clipping that to the joint limits used to park
        # the arm in a limit corner it couldn't climb out of. Capping it
        # raised warm-start success from 73% to 97% on the planar arm.
        step = float(np.max(np.abs(dq)))
        if step > _MAX_JOINT_STEP:
            dq *= _MAX_JOINT_STEP / step

        q_candidate = np.clip(q + dq, arm.joint_limits[:, 0], arm.joint_limits[:, 1])
        c_jac, c_err, c_pos_e, c_rot_e = _pose_errors(
            arm, q_candidate, target_position, target_rotation, orientation_weight
        )
        c_err_norm = float(np.linalg.norm(c_err))

        if c_err_norm < err_norm:
            q, jac, err, err_norm, pos_e, rot_e = q_candidate, c_jac, c_err, c_err_norm, c_pos_e, c_rot_e
            damping = max(damping * 0.7, 1e-4)
        else:
            damping = min(damping * 2.0, 10.0)

    return {
        "q": q,
        "converged": done(pos_e, rot_e),
        "final_error": pos_e,
        "orientation_error": rot_e,
        "iterations": iters_used + 1,
    }


def _weighted_error(result: dict, orientation_weight: float) -> float:
    """One scalar to rank non-converged attempts by (for 'closest attempt'
    reporting). Position-only results carry no orientation error."""
    rot_e = result.get("orientation_error") or 0.0
    return float(np.hypot(result["final_error"], orientation_weight * rot_e))


def solve_ik(
    arm: ArmModel,
    target_position: np.ndarray,
    q_init: np.ndarray | None = None,
    max_iters: int = 300,
    tol: float = 1e-4,
    n_restarts: int | None = None,
    rng: np.random.Generator | None = None,
    target_rotation: np.ndarray | None = None,
    orientation_tol: float = 1e-3,
    orientation_weight: float = 0.2,
) -> dict:
    """Numerical IK via adaptive damped least squares (see
    `_solve_ik_single_seed`).

    With `target_rotation=None` (default) only end-effector *position* is
    matched. Pass a 3x3 rotation matrix (e.g. from `rpy_to_rotation`) to
    match full pose: position within `tol` metres AND orientation within
    `orientation_tol` radians. `orientation_weight` (m/rad) sets how much a
    radian of orientation error counts against a metre of position error
    inside each step; it changes the path the solver takes, not what counts
    as converged. 0.2 m/rad is roughly a quarter of the UR3's reach, so
    neither error swamps the other.

    `n_restarts` defaults to 6 for position-only and 20 for full pose.
    Full-pose targets are much more prone to local minima where a joint
    pins at its limit and the clipped step stalls: on the UR3 preset, 6
    restarts recovered ~90% of guaranteed-reachable random poses and 20
    recover ~97%. The rest have every solution close to a joint limit,
    and a local solver can miss those; it reports them as not converged
    rather than faking it. Restarts only run when the warm start fails,
    so the cost (~1 s worst case, for an unreachable pose) is only paid
    when it's needed.

    Warm-starts from q_init (the arm's current configuration) first, so that
    when it succeeds the solution is the "nearest" reachable one in joint
    space — this is what makes the animation move smoothly rather than
    teleporting between poses. If the warm-started attempt does not converge
    (can happen near singularities, or when the nearest solution branch
    doesn't reach the target), it falls back to a handful of random-seed
    restarts, evaluates *all* of them, and returns whichever converged
    candidate is closest to q_init in joint space — not just the first one
    that happens to converge. A target can have many unrelated joint
    solutions (infinitely many for position-only on the 6-DOF arm; up to 8
    distinct ones for a full UR3 pose, e.g. elbow up/down, wrist flipped).
    Without this, the fallback could return an arbitrary, far-away
    configuration, which looks like a buggy "teleport" when animated and
    like a nonsensical pose when displayed. Picking the nearest converged
    candidate keeps the fallback consistent with the warm-start path's
    whole purpose: smooth, physically sensible motion.

    Returns dict with 'q' (solution, clipped to joint limits), 'converged'
    (bool), 'final_error' (position error, metres), 'orientation_error'
    (radians, or None in position-only mode) and 'iterations' used. A
    caller should check 'converged' and the errors before trusting the
    result — this function does not silently pretend an unreachable target
    succeeded.
    """
    n = arm.n_joints
    target_position = np.asarray(target_position, dtype=float)
    if target_rotation is not None:
        target_rotation = np.asarray(target_rotation, dtype=float)
    q0 = np.zeros(n) if q_init is None else np.asarray(q_init, dtype=float)
    rng = rng or np.random.default_rng()
    if n_restarts is None:
        n_restarts = 6 if target_rotation is None else 20
    extra = dict(
        target_rotation=target_rotation,
        orientation_tol=orientation_tol,
        orientation_weight=orientation_weight,
    )

    best = _solve_ik_single_seed(arm, target_position, q0, max_iters, tol, **extra)
    if best["converged"]:
        return best

    # Warm start didn't converge (e.g. seeded near a singularity) — try a
    # few random restarts. Evaluate every one of them (don't short-circuit
    # on the first success) and keep the converged candidate nearest q_init
    # in joint space, so a reachable target doesn't come back as an
    # arbitrary, far-away configuration just because that's the seed that
    # happened to converge first.
    best_converged = None
    best_converged_distance = np.inf
    for _ in range(n_restarts):
        seed = rng.uniform(arm.joint_limits[:, 0], arm.joint_limits[:, 1])
        candidate = _solve_ik_single_seed(arm, target_position, seed, max_iters, tol, **extra)
        if candidate["converged"]:
            distance = float(np.linalg.norm(candidate["q"] - q0))
            if best_converged is None or distance < best_converged_distance:
                best_converged = candidate
                best_converged_distance = distance
        elif _weighted_error(candidate, orientation_weight) < _weighted_error(best, orientation_weight):
            best = candidate

    if best_converged is not None:
        return best_converged
    return best


# ---------------------------------------------------------------------------
# Preset arms
# ---------------------------------------------------------------------------

def _deg(v):
    return np.radians(v)


def make_ur3_like_arm() -> ArmModel:
    """A 6-DOF arm using UR3-published DH parameters (meters, radians).

    Source: Universal Robots UR3 kinematic parameters, standard DH
    convention. Used here as a realistic 6-DOF example arm (the visualizer
    is a general demo, not a claim about controlling a physical UR3) — this
    is the same class of hardware the underlying trajectory-planning thesis
    used, which is why it's the default preset.
    """
    dh = np.array([
        # a       alpha        d         theta_offset
        [0.0,      _deg(90),   0.1519,   0.0],
        [-0.24365, 0.0,        0.0,      0.0],
        [-0.21325, 0.0,        0.0,      0.0],
        [0.0,      _deg(90),   0.11235,  0.0],
        [0.0,      _deg(-90),  0.08535,  0.0],
        [0.0,      0.0,        0.0819,   0.0],
    ])
    limits = np.tile([-_deg(170), _deg(170)], (6, 1))
    return ArmModel(
        name="6-DOF arm (UR3-like)",
        dh_params=dh,
        joint_limits=limits,
        joint_names=[f"Joint {i+1}" for i in range(6)],
    )


def make_planar_arm(link_lengths=(0.35, 0.30, 0.20)) -> ArmModel:
    """A simple 3-DOF planar (2D, all rotation axes parallel) arm — easier
    to reason about visually, since every configuration lies in one plane."""
    n = len(link_lengths)
    dh = np.array([[l, 0.0, 0.0, 0.0] for l in link_lengths])
    limits = np.tile([-_deg(150), _deg(150)], (n, 1))
    return ArmModel(
        name="3-DOF planar arm",
        dh_params=dh,
        joint_limits=limits,
        joint_names=[f"Joint {i+1}" for i in range(n)],
    )


ARM_PRESETS = {
    "ur3_6dof": make_ur3_like_arm,
    "planar_3dof": make_planar_arm,
}
