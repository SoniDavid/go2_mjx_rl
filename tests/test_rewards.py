"""Unit tests for each reward term on hand-built inputs (no env)."""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

from go2_mjx import go2_constants as c
from go2_mjx.envs import rewards as R
from go2_mjx.envs.joystick import default_config

Q0 = jnp.asarray(c.DEFAULT_POSE)
SIG = 0.25
IDENT = jnp.array([1.0, 0, 0, 0])


def quat_axis(axis, ang):
  axis = np.asarray(axis, float) / np.linalg.norm(axis)
  return jnp.array([np.cos(ang / 2), *(np.sin(ang / 2) * axis)])


def test_standing_at_home_is_ideal():
  cmd = jnp.zeros(3)
  assert np.isclose(R.tracking_lin_vel(cmd, jnp.zeros(2), SIG), 1.0)
  assert np.isclose(R.tracking_ang_vel(cmd, jnp.zeros(()), SIG), 1.0)
  assert np.isclose(R.pose(Q0, Q0), 1.0)
  assert R.stand_still(cmd, Q0, Q0) == 0
  assert R.orientation(jnp.array([0.0, 0, -1])) == 0
  assert R.lin_vel_z(jnp.zeros(3)) == 0
  assert R.ang_vel_xy(jnp.zeros(3)) == 0
  assert R.action_rate(jnp.zeros(12), jnp.zeros(12)) == 0


def test_tracking_falloff():
  cmd = jnp.array([1.0, 0.0, 0.5])
  assert np.isclose(R.tracking_lin_vel(cmd, jnp.array([0.5, 0.0]), SIG), np.exp(-1.0))
  assert np.isclose(R.tracking_ang_vel(cmd, jnp.asarray(0.0), SIG), np.exp(-1.0))
  # strictly decreasing with error
  errs = [R.tracking_lin_vel(cmd, jnp.array([1.0 - e, 0.0]), SIG) for e in (0.0, 0.2, 0.4, 0.8)]
  assert all(a > b for a, b in zip(errs, errs[1:]))


def test_heading_frame():
  v = jnp.array([0.3, -0.2, 0.0])
  # identity and pure yaw: heading frame == body frame
  assert np.allclose(R.heading_frame_xy(IDENT, v), v[:2])
  q = quat_axis([0, 0, 1], np.pi / 2)  # facing world +y
  assert np.allclose(R.heading_frame_xy(q, jnp.array([0.0, 1.0, 0.0])), [1.0, 0.0], atol=1e-6)
  # pitched 20 deg nose-up while moving straight along world x (up a slope): heading-frame forward
  # speed is the horizontal speed, body-frame x would be speed*cos(20)
  qp = quat_axis([0, 1, 0], -np.deg2rad(20))
  vw = jnp.array([1.0, 0.0, np.tan(np.deg2rad(20))])
  assert np.allclose(R.heading_frame_xy(qp, vw), [1.0, 0.0], atol=1e-6)
  body = R.quat_to_mat(qp).T @ vw
  assert not np.isclose(body[0], 1.0)


def test_world_angvel_and_orientation():
  q = quat_axis([1, 0, 0], np.pi / 2)  # rolled 90 deg: body y-rate is world z-rate
  assert np.allclose(R.world_angvel(q, jnp.array([0.0, 1.0, 0.0])), [0, 0, 1], atol=1e-6)
  g_tilt = jnp.array([np.sin(0.3), 0.0, -np.cos(0.3)])
  assert np.isclose(R.orientation(g_tilt), np.sin(0.3) ** 2)


def test_stand_still_only_with_zero_command():
  q = Q0 + 0.1
  assert R.stand_still(jnp.zeros(3), q, Q0) > 0
  assert R.stand_still(jnp.array([0.5, 0, 0]), q, Q0) == 0


def test_dof_pos_limits():
  lo, hi = jnp.asarray(c.JOINT_RANGE[:, 0]), jnp.asarray(c.JOINT_RANGE[:, 1])
  assert R.dof_pos_limits(Q0, lo, hi) == 0
  q = Q0.at[0].set(hi[0] + 0.1)
  assert np.isclose(R.dof_pos_limits(q, lo, hi), 0.1, atol=1e-6)
  q = Q0.at[2].set(lo[2] - 0.2)
  assert np.isclose(R.dof_pos_limits(q, lo, hi), 0.2, atol=1e-6)


def test_feet_terms():
  cmd, zero = jnp.array([0.5, 0, 0]), jnp.zeros(3)
  contact = jnp.array([1.0, 0, 1, 0])
  v = jnp.zeros((4, 3))
  assert R.feet_slip(cmd, v, contact) == 0
  v_slide = v.at[0].set([0.2, 0, 0]).at[1].set([1.0, 0, 0])  # foot 1 moves but is in the air
  assert np.isclose(R.feet_slip(cmd, v_slide, contact), 0.04)
  assert R.feet_slip(zero, v_slide, contact) == 0
  # air time pays only at first contact and only with a command
  air = jnp.array([0.3, 0.3, 0.0, 0.0])
  first = jnp.array([1.0, 0, 0, 0])
  assert np.isclose(R.feet_air_time(cmd, air, first), 0.2)
  assert R.feet_air_time(cmd, air, jnp.zeros(4)) == 0
  assert R.feet_air_time(zero, air, first) == 0
  # swing apex exactly at the target height costs nothing
  assert R.feet_height(cmd, jnp.full(4, 0.1), first, 0.1) == 0
  assert R.feet_height(cmd, jnp.full(4, 0.05), first, 0.1) > 0
  # clearance: still feet cost nothing whatever their height
  assert R.feet_clearance(jnp.zeros((4, 3)), jnp.full(4, 0.02), 0.1) == 0
  assert R.feet_clearance(v_slide, jnp.full(4, 0.02), 0.1) > 0


def test_effort_terms():
  tau, dq = jnp.full(12, 2.0), jnp.full(12, -3.0)
  assert np.isclose(R.energy(dq, tau), 72.0)
  assert np.isclose(R.torques(tau), np.sqrt(48.0) + 24.0)


def test_all_terms_finite_random():
  key = jax.random.PRNGKey(0)
  for _ in range(20):
    ks = jax.random.split(key, 8)
    key = ks[0]
    q = jax.random.normal(ks[1], (4,))
    q = q / jnp.linalg.norm(q)
    v = jax.random.normal(ks[2], (3,)) * 3
    cmd = jax.random.uniform(ks[3], (3,), minval=-1, maxval=1)
    qj = Q0 + jax.random.normal(ks[4], (12,))
    fv = jax.random.normal(ks[5], (4, 3))
    vals = [
        R.tracking_lin_vel(cmd, R.heading_frame_xy(q, v), SIG),
        R.tracking_ang_vel(cmd, R.world_angvel(q, v)[2], SIG),
        R.lin_vel_z(v), R.ang_vel_xy(v), R.orientation(v / jnp.linalg.norm(v)),
        R.pose(qj, Q0), R.stand_still(cmd, qj, Q0), R.torques(qj), R.energy(qj, qj),
        R.feet_slip(cmd, fv, jnp.ones(4)), R.feet_clearance(fv, jnp.abs(fv[:, 2]), 0.1),
        R.feet_height(cmd, jnp.abs(fv[:, 0]), jnp.ones(4), 0.1),
    ]
    assert all(np.isfinite(float(x)) for x in vals)


def test_weight_signs():
  """Rewards are positive-weighted, costs negative -- a sign flip would silently train the wrong thing."""
  s = default_config().reward_config.scales
  for k in ("tracking_lin_vel", "tracking_ang_vel", "pose", "feet_air_time"):
    assert s[k] > 0, k
  for k in ("lin_vel_z", "ang_vel_xy", "orientation", "dof_pos_limits", "termination", "stand_still",
            "torques", "action_rate", "energy", "feet_clearance", "feet_height", "feet_slip"):
    assert s[k] < 0, k


def test_feet_swing_apex_only_penalises_low_swings():
  cmd = jnp.array([0.5, 0.0, 0.0])
  tgt = jnp.full(4, 0.10)
  fc = jnp.array([1.0, 0.0, 0.0, 0.0])
  assert float(R.feet_swing_apex(cmd, jnp.full(4, 0.12), tgt, fc)) == 0.0  # over-lifting is free
  assert np.isclose(float(R.feet_swing_apex(cmd, jnp.full(4, 0.05), tgt, fc)), 0.25)  # half the target
  assert float(R.feet_swing_apex(cmd, jnp.zeros(4), tgt, jnp.zeros(4))) == 0.0  # only at touchdown
  assert float(R.feet_swing_apex(jnp.zeros(3), jnp.zeros(4), tgt, fc)) == 0.0  # not while standing


def test_dof_vel_over_grows_past_the_limit():
  """Squared, unclipped; 0 below 0.9 x limit; keeps growing where dof_vel_limits saturates."""
  lim = jnp.full(12, 15.7)
  assert float(R.dof_vel_over(jnp.full(12, 14.0), lim)) == 0.0
  one = lambda v: jnp.zeros(12).at[2].set(v)
  c16, c18, c20 = (float(R.dof_vel_over(one(v), lim)) for v in (16.0, 18.0, 20.0))
  assert np.isclose(c16, (16.0 - 14.13) ** 2, atol=1e-3) and c16 < c18 < c20
  assert np.isclose(float(R.dof_vel_limits(one(16.0), lim)), float(R.dof_vel_limits(one(20.0), lim)))
