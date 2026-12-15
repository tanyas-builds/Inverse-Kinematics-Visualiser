"""
Correctness tests for the FK/IK module.

These are sanity/regression tests for a portfolio demo, not a formal
verification suite — but they do catch the failure mode that matters most
for a public repo: a solver that silently returns garbage. Every IK test
checks that re-running FK on the solution actually lands on (or honestly
fails to reach) the requested target.
"""
import os
import sys
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import src.kinematics as kin
from src.kinematics import (
    forward_kinematics,
    solve_ik,
    make_ur3_like_arm,
    make_planar_arm,
    workspace_bounds,
    rotation_error,
    rpy_to_rotation,
    rotation_to_rpy,
    ARM_PRESETS,
)

RNG = np.random.default_rng(42)


def _random_reachable_target(arm, q_sample=None):
    """Build a target guaranteed reachable by sampling a random joint config
    and reading off its FK end-effector position."""
    if q_sample is None:
        low, high = arm.joint_limits[:, 0], arm.joint_limits[:, 1]
        q_sample = RNG.uniform(low, high)
    fk = forward_kinematics(arm, q_sample)
    return fk["ee_position"]


def test_fk_runs_and_shapes_are_correct():
    for maker in (make_ur3_like_arm, make_planar_arm):
        arm = maker()
        q = np.zeros(arm.n_joints)
        fk = forward_kinematics(arm, q)
        assert fk["origins"].shape == (arm.n_joints + 1, 3)
        assert fk["ee_position"].shape == (3,)
        assert fk["ee_rotation"].shape == (3, 3)
        # Rotation matrix must actually be a rotation matrix.
        r = fk["ee_rotation"]
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-8)
        np.testing.assert_allclose(np.linalg.det(r), 1.0, atol=1e-8)


def test_ik_recovers_known_configuration_ur3():
    arm = make_ur3_like_arm()
    for _ in range(20):
        q_true = RNG.uniform(arm.joint_limits[:, 0], arm.joint_limits[:, 1])
        target = _random_reachable_target(arm, q_true)
        # Seeded so the restart fallback is reproducible: CI shouldn't
        # depend on which random restarts happened to be drawn.
        result = solve_ik(arm, target, q_init=np.zeros(arm.n_joints), rng=np.random.default_rng(0))
        assert result["converged"], f"IK failed to converge, err={result['final_error']}"
        fk = forward_kinematics(arm, result["q"])
        np.testing.assert_allclose(fk["ee_position"], target, atol=1e-3)


def test_ik_recovers_known_configuration_planar():
    arm = make_planar_arm()
    for _ in range(20):
        q_true = RNG.uniform(arm.joint_limits[:, 0], arm.joint_limits[:, 1])
        target = _random_reachable_target(arm, q_true)
        # Seeded so the restart fallback is reproducible: CI shouldn't
        # depend on which random restarts happened to be drawn.
        result = solve_ik(arm, target, q_init=np.zeros(arm.n_joints), rng=np.random.default_rng(0))
        assert result["converged"], f"IK failed to converge, err={result['final_error']}"
        fk = forward_kinematics(arm, result["q"])
        np.testing.assert_allclose(fk["ee_position"], target, atol=1e-3)


def test_ik_warm_start_gives_nearby_solution():
    """The whole point of warm-starting from the current pose is that small
    target moves produce small joint moves (no teleporting in the animation).
    Check that a small Cartesian nudge doesn't produce a huge joint jump."""
    arm = make_ur3_like_arm()
    q0 = np.array([0.1, -0.5, 0.6, -0.2, 0.3, 0.0])
    fk0 = forward_kinematics(arm, q0)
    nudged_target = fk0["ee_position"] + np.array([0.01, 0.0, 0.0])
    result = solve_ik(arm, nudged_target, q_init=q0)
    assert result["converged"]
    joint_move = np.linalg.norm(result["q"] - q0)
    assert joint_move < 0.5, f"small Cartesian move caused large joint jump: {joint_move}"


def test_ik_reports_failure_for_unreachable_target():
    """An honest solver has to be able to say 'no' — this is the property
    that keeps the demo from silently lying about reachability."""
    arm = make_planar_arm(link_lengths=(0.2, 0.2, 0.1))
    far_away_target = np.array([100.0, 100.0, 0.0])  # sum of links is 0.5m
    result = solve_ik(arm, far_away_target, q_init=np.zeros(arm.n_joints))
    assert not result["converged"]
    assert result["final_error"] > 1.0


def test_restart_fallback_prefers_nearest_converged_solution():
    """Regression test for a real bug: when the warm-started attempt fails
    and solve_ik falls back to random-seed restarts, it must return whichever
    converged candidate is *closest to q_init* in joint space — not just the
    first one that happens to converge. Returning an arbitrary far-away
    configuration is exactly what produced the "arm teleports / weird pose"
    symptom in practice, since the animation interpolates in joint space
    between q_init and whatever solve_ik returns."""
    arm = make_planar_arm()
    q_init = np.zeros(arm.n_joints)
    target = np.array([0.3, 0.1, 0.0])

    # Simulate: warm start fails, then three random-restart seeds converge
    # at increasing distances from q_init. The nearest one must win,
    # regardless of the order _solve_ik_single_seed happens to be called in.
    fake_results = [
        {"q": q_init + 0.05, "converged": False, "final_error": 1.0, "iterations": 10},
        {"q": q_init + 2.5, "converged": True, "final_error": 1e-5, "iterations": 10},
        {"q": q_init + 0.02, "converged": True, "final_error": 1e-5, "iterations": 10},
        {"q": q_init + 1.8, "converged": True, "final_error": 1e-5, "iterations": 10},
    ]
    call_count = {"n": 0}

    def fake_solve_single_seed(arm, target_position, q_seed, max_iters, tol, **kwargs):
        i = call_count["n"]
        call_count["n"] += 1
        return fake_results[min(i, len(fake_results) - 1)]

    with mock.patch.object(kin, "_solve_ik_single_seed", side_effect=fake_solve_single_seed):
        result = kin.solve_ik(arm, target, q_init=q_init, n_restarts=3, rng=np.random.default_rng(0))

    np.testing.assert_allclose(result["q"], q_init + 0.02)


def test_workspace_bounds_tighter_than_naive_max_reach():
    """Regression test for a real usability bug: max_reach() (sum of link
    lengths) is a very loose upper bound that overstates what the arm can
    actually reach, which — when used to size the UI's target sliders —
    meant most slider positions a user could pick were not reachable at
    all. workspace_bounds() must give a per-axis box that's meaningfully
    tighter than that naive cube."""
    arm = make_ur3_like_arm()
    reach = arm.max_reach()
    lo, hi = workspace_bounds(arm)
    half_widths = (hi - lo) / 2.0
    assert np.all(half_widths < reach), (
        f"workspace_bounds half-widths {half_widths} are not tighter than "
        f"the naive max_reach cube ({reach}) along every axis"
    )


def test_workspace_bounds_collapses_fixed_axis_for_planar_arm():
    """The planar arm only moves within a single plane (all DH alpha=0,
    d=0), so its z-range is not just small, it's exactly zero. A target
    slider that lets a user pick a nonzero z for this arm is offering a
    structurally unreachable option, not just a hard one."""
    arm = make_planar_arm()
    lo, hi = workspace_bounds(arm)
    assert hi[2] - lo[2] < 1e-3, f"expected a near-zero z-range for a planar arm, got {hi[2] - lo[2]}"


def test_random_points_in_workspace_bounds_converge_far_more_often():
    """The headline usability fix: targets drawn from workspace_bounds()
    should solve far more often than targets drawn from the old naive
    max_reach() cube, for the same arm. This is a statistical property
    (the true workspace is a non-convex blob, not a box, so 100% is not
    expected even from the tighter box) — the regression this guards
    against is the box being no tighter than the naive one."""
    arm = make_ur3_like_arm()
    reach = arm.max_reach()
    lo, hi = workspace_bounds(arm)
    rng = np.random.default_rng(7)

    def hit_rate(sample_lo, sample_hi, n=15):
        hits = 0
        for _ in range(n):
            target = rng.uniform(sample_lo, sample_hi)
            result = solve_ik(arm, target, q_init=np.zeros(arm.n_joints), max_iters=150, n_restarts=3)
            if result["converged"]:
                hits += 1
        return hits / n

    tight_rate = hit_rate(lo, hi)
    naive_rate = hit_rate(np.full(3, -reach), np.full(3, reach))
    assert tight_rate > naive_rate, (
        f"expected workspace_bounds targets to converge more often than naive "
        f"max_reach-cube targets, got tight={tight_rate} naive={naive_rate}"
    )


def test_presets_registry_matches_factory_functions():
    assert ARM_PRESETS["ur3_6dof"]().n_joints == 6
    assert ARM_PRESETS["planar_3dof"]().n_joints == 3


# ---------------------------------------------------------------------------
# Full-pose (position + orientation) IK
# ---------------------------------------------------------------------------

def _axis_angle_to_rotation(axis, angle):
    """Rodrigues' formula — an independent way to build a rotation, so the
    rotation_error tests don't just check rotation_error against itself."""
    a = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def test_rotation_error_recovers_axis_angle_including_near_pi():
    """The orientation error must be the true axis-angle between two
    rotations, including the near-180-degree case where the textbook
    formula divides by sin(angle) ~ 0 and returns garbage if unguarded."""
    rng = np.random.default_rng(3)
    r_current = rpy_to_rotation(0.4, -0.3, 1.2)
    for angle in (0.0, 1e-9, 0.3, 1.5, 3.0, np.pi - 1e-6, np.pi):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        r_target = _axis_angle_to_rotation(axis, angle) @ r_current
        err = rotation_error(r_target, r_current)
        assert abs(np.linalg.norm(err) - angle) < 1e-6, f"angle {angle}: got {np.linalg.norm(err)}"
        if angle > 1e-6:
            # At exactly pi, +axis and -axis are the same rotation.
            same = np.allclose(err / angle, axis, atol=1e-5) or (
                angle > np.pi - 1e-5 and np.allclose(err / angle, -axis, atol=1e-5)
            )
            assert same, f"angle {angle}: axis {err / angle} != {axis}"


def test_rpy_round_trip():
    rng = np.random.default_rng(4)
    for _ in range(50):
        rpy = rng.uniform([-np.pi, -np.pi / 2 + 0.01, -np.pi], [np.pi, np.pi / 2 - 0.01, np.pi])
        r = rpy_to_rotation(*rpy)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(rotation_to_rpy(r), rpy, atol=1e-9)
    # Gimbal lock: angles aren't unique, but the rotation must survive.
    r = rpy_to_rotation(0.7, np.pi / 2, -0.4)
    np.testing.assert_allclose(rpy_to_rotation(*rotation_to_rpy(r)), r, atol=1e-9)


def test_geometric_jacobian_matches_finite_differences():
    """Both halves of the 6xN Jacobian — linear and angular — must agree
    with numerically differentiating forward kinematics. A sign or frame
    mistake in the angular rows would otherwise only show up as a solver
    that mysteriously fails to converge on orientation."""
    for maker in (make_ur3_like_arm, make_planar_arm):
        arm = maker()
        q = np.random.default_rng(5).uniform(-1.0, 1.0, arm.n_joints)
        jac, ee, rot = kin._geometric_jacobian(arm, q)
        eps = 1e-6
        for i in range(arm.n_joints):
            dq = np.zeros(arm.n_joints)
            dq[i] = eps
            fk = forward_kinematics(arm, q + dq)
            np.testing.assert_allclose((fk["ee_position"] - ee) / eps, jac[:3, i], atol=1e-5)
            np.testing.assert_allclose(rotation_error(fk["ee_rotation"], rot) / eps, jac[3:, i], atol=1e-5)


def test_pose_ik_recovers_known_configuration_ur3():
    """Full-pose IK: re-running FK on the solution must match BOTH the
    target position and the target orientation, not just one of them.

    Unlike position-only mode, full-pose IK is not expected to find every
    reachable pose: with 6 joints and 6 constraints a UR3 pose has a few
    isolated solutions, and when they all sit near joint limits a local
    solver can miss them (measured: ~97% of random reachable poses solve
    with the default 20 restarts). So this requires a high success rate,
    and checks with FK that every reported success is real."""
    arm = make_ur3_like_arm()
    rng = np.random.default_rng(11)
    n_targets, n_converged = 15, 0
    for _ in range(n_targets):
        q_true = rng.uniform(arm.joint_limits[:, 0], arm.joint_limits[:, 1])
        fk_true = forward_kinematics(arm, q_true)
        result = solve_ik(
            arm, fk_true["ee_position"], q_init=np.zeros(arm.n_joints),
            target_rotation=fk_true["ee_rotation"], rng=np.random.default_rng(0),
        )
        if not result["converged"]:
            continue
        n_converged += 1
        fk = forward_kinematics(arm, result["q"])
        np.testing.assert_allclose(fk["ee_position"], fk_true["ee_position"], atol=1e-3)
        assert np.linalg.norm(rotation_error(fk_true["ee_rotation"], fk["ee_rotation"])) < 2e-3
    assert n_converged >= 13, f"only {n_converged}/{n_targets} reachable poses solved"


def test_pose_ik_planar_arm_consistent_orientation():
    """The planar arm can only rotate about z. A target orientation it can
    actually reach (taken from its own FK) must solve, even though the 6x6
    system is rank-deficient — the damping is what keeps that stable."""
    arm = make_planar_arm()
    rng = np.random.default_rng(12)
    for _ in range(10):
        q_true = rng.uniform(arm.joint_limits[:, 0], arm.joint_limits[:, 1])
        fk_true = forward_kinematics(arm, q_true)
        result = solve_ik(arm, fk_true["ee_position"], q_init=np.zeros(3),
                          target_rotation=fk_true["ee_rotation"], rng=np.random.default_rng(0))
        assert result["converged"]
        fk = forward_kinematics(arm, result["q"])
        assert np.linalg.norm(rotation_error(fk_true["ee_rotation"], fk["ee_rotation"])) < 2e-3


def test_pose_ik_reports_failure_for_unreachable_orientation():
    """A reachable *position* paired with an orientation the arm can't take
    (planar arm, tool tilted out of its plane) must be reported as a
    failure, with the orientation error showing why — not a converged
    result that quietly matched position and ignored orientation."""
    arm = make_planar_arm()
    position = forward_kinematics(arm, np.array([0.3, -0.4, 0.2]))["ee_position"]
    tilted = rpy_to_rotation(0.5, 0.0, 0.0)  # 0.5 rad roll about x: out of plane
    result = solve_ik(arm, position, q_init=np.zeros(3), target_rotation=tilted)
    assert not result["converged"]
    assert result["orientation_error"] > 0.4


def test_pose_ik_warm_start_gives_nearby_solution():
    """Same no-teleport property as position mode, for small pose changes."""
    arm = make_ur3_like_arm()
    q0 = np.array([0.1, -0.5, 0.6, -0.2, 0.3, 0.0])
    fk0 = forward_kinematics(arm, q0)
    target_pos = fk0["ee_position"] + np.array([0.01, 0.0, 0.0])
    target_rot = _axis_angle_to_rotation([0, 0, 1], np.radians(5)) @ fk0["ee_rotation"]
    result = solve_ik(arm, target_pos, q_init=q0, target_rotation=target_rot)
    assert result["converged"]
    assert np.linalg.norm(result["q"] - q0) < 0.5


def test_position_mode_reports_no_orientation_error():
    """Position-only results must not carry an orientation error that a UI
    could mistake for "orientation was checked and matched"."""
    arm = make_ur3_like_arm()
    target = forward_kinematics(arm, np.full(6, 0.3))["ee_position"]
    result = solve_ik(arm, target, q_init=np.zeros(6))
    assert result["converged"]
    assert result["orientation_error"] is None


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
