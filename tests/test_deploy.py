"""Robot-side code (deploy/go2_deploy): policy core, safety monitor, remote parsing; dof_vel_limits reward."""

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy"))

from go2_deploy.policy import Policy, projected_gravity  # noqa: E402
from go2_deploy.remote import Remote  # noqa: E402
from go2_deploy.safety import SafetyCfg, SafetyMonitor  # noqa: E402

from go2_mjx import go2_constants as c  # noqa: E402

EXPORTS = [p for p in sorted(ROOT.glob("logs/Go2Joystick*/*/exported/deploy.yaml"))
           if "height_map" not in p.read_text()]  # blind exports (the height-map arm has no robot source yet)


def test_projected_gravity_upright_and_rolled():
  assert np.allclose(projected_gravity([1, 0, 0, 0]), [0, 0, -1])
  r = np.deg2rad(90)
  g = projected_gravity([np.cos(r / 2), np.sin(r / 2), 0, 0])  # rolled 90 deg about x
  assert np.allclose(g, [0, -1, 0], atol=1e-9)


def _monitor(**kw):
  rng = np.array([[-1.0, 1.0]] * 12)
  return SafetyMonitor(rng, np.array([30.1, 30.1, 15.7] * 4), np.array([23.7, 23.7, 45.43] * 4), SafetyCfg(**kw))


def test_safety_faults():
  m, q0, up = _monitor(), np.zeros(12), [1, 0, 0, 0]
  assert m.check(1.0, 0.99, up, q0, np.zeros(12)) is None
  assert "stale" in m.check(1.0, 0.9, up, q0, np.zeros(12))
  assert "stale" in m.check(1.0, None, up, q0, np.zeros(12))
  r = np.deg2rad(70)
  assert "tilt" in m.check(1.0, 0.99, [np.cos(r / 2), np.sin(r / 2), 0, 0], q0, np.zeros(12))
  q = q0.copy()
  q[4] = 0.97
  assert "limit" in m.check(1.0, 0.99, up, q, np.zeros(12))
  assert m.check(1.0, 0.99, up, q, np.zeros(12), check_joints=False) is None  # stand-up from lying
  # calf (index 2) at 1.1 x 15.7: tolerated briefly, fault after vel_persist_s; 1.4 x: immediate
  dq = np.zeros(12)
  dq[2] = 1.1 * 15.7
  assert m.check(1.000, 0.999, up, q0, dq) is None
  assert "speed" in m.check(1.020, 1.019, up, q0, dq)
  dq[2] = 1.4 * 15.7
  assert "speed" in _monitor().check(1.0, 0.999, up, q0, dq)


def test_remote_parse_layout():
  b = bytearray(40)
  keys = (1 << 5) | (1 << 9)  # L2 + B
  b[2:4] = struct.pack("<H", keys)
  b[4:16] = struct.pack("<fff", -0.5, 0.25, 0.0)  # lx, rx, ry
  b[20:24] = struct.pack("<f", 0.8)  # ly
  r = Remote.parse(list(b))
  assert r.pressed("L2", "B") and not r.pressed("A")
  assert np.allclose(r.command(1.0, 0.5, 1.0), [0.8, 0.25, -0.25])


def test_dof_vel_limits_reward():
  import jax.numpy as jnp
  from go2_mjx.envs import rewards as R
  lim = jnp.asarray(c.VEL_LIMITS_SIM)
  assert float(R.dof_vel_limits(jnp.zeros(12), lim)) == 0.0
  dq = jnp.zeros(12).at[2].set(15.7)  # sim index 2 = FL calf: 15.7 - 0.9 x 15.7 = 1.57 -> clipped to 1
  assert np.isclose(float(R.dof_vel_limits(dq, lim)), 1.0)
  assert np.allclose(c.VEL_LIMITS_SIM[[0, 1, 2]], [30.1, 30.1, 15.7])


@pytest.mark.skipif(not EXPORTS, reason="no exported run under logs/")
def test_policy_core_contract():
  """Joint order round trip and the default pose: zero action -> default pose in SDK order."""
  pol = Policy(EXPORTS[-1].parent)
  sdk = np.array(c.SDK_FROM_SIM)
  assert np.allclose(pol.default_sdk, pol.default_sim[sdk])
  obs = pol.observe([1, 0, 0, 0], np.zeros(3), pol.default_sdk, np.zeros(12), [0.0, 0.0, 0.0])
  assert obs.shape == (pol.dim,) and np.allclose(obs[9:21], 0)  # joint_pos_rel at the default pose
  q, a = pol.step(obs)
  assert q.shape == (12,) and np.all(np.abs(a) <= 1)
  assert np.allclose(pol.vel_limit_sdk, [30.1, 30.1, 15.7] * 4)


# --- height-map chain (robot side) ---------------------------------------------------------------
from types import SimpleNamespace  # noqa: E402

from go2_deploy import elevation_map as EM  # noqa: E402
from go2_deploy.lidar_io import odom_to_lidar_frame, parse_pointcloud2  # noqa: E402


def _ground_points_lidar(quat, imu_pos, ground_z=0.0, step_x=None, step_h=0.0, n=4000, seed=0):
  """Synthetic scan: points on the ground around the robot, expressed in the LiDAR frame."""
  rng = np.random.default_rng(seed)
  xy = imu_pos[:2] + rng.uniform([-1.0, -0.8], [1.5, 0.8], (n, 2))
  z = np.full(n, ground_z) + (step_h * (xy[:, 0] > step_x) if step_x is not None else 0.0)
  return odom_to_lidar_frame(np.c_[xy, z], quat, imu_pos)


def test_pointcloud2_parse():
  pts = np.array([[1.0, 2.0, 3.0], [np.nan, 0, 0], [-1.5, 0.25, 0.5]], np.float32)
  data = np.c_[pts, np.zeros((3, 1), np.float32)].astype("<f4").tobytes()  # x y z intensity, 16 B per point
  f = lambda name, off: SimpleNamespace(name=name, offset=off, datatype=7, count=1)  # noqa: E731
  msg = SimpleNamespace(width=3, height=1, fields=[f("x", 0), f("y", 4), f("z", 8), f("intensity", 12)],
                        point_step=16, row_step=48, data=list(data), is_bigendian=False, is_dense=False)
  out = parse_pointcloud2(msg)
  assert out.shape == (2, 3) and np.allclose(out, pts[[0, 2]])


def test_elevation_map_flat_and_step():
  """Standing 0.30 m above flat ground reads ~0; a 0.1 m step up 0.3 m ahead reads ~-0.1 beyond it."""
  quat, imu = np.array([1.0, 0, 0, 0]), np.array([0.0, 0.0, 0.30])
  m = EM.ElevationMap()
  m.integrate(_ground_points_lidar(quat, imu), quat, imu, 0.0)
  hm = m.query(quat, imu, 0.0)
  assert hm.shape == (117,) and np.mean(np.abs(hm)) < 0.01
  m2 = EM.ElevationMap()
  m2.integrate(_ground_points_lidar(quat, imu, step_x=0.3, step_h=0.1), quat, imu, 0.0)
  g = m2.query(quat, imu, 0.0).reshape(13, 9)  # x from -0.5 to 0.7 in 0.1 steps
  assert np.allclose(g[11:, 4], -0.1, atol=0.02) and np.allclose(g[:6, 4], 0.0, atol=0.02)
  # memory: after walking 0.5 m forward with no new scan, the cells now behind the robot are still known
  imu2 = imu + [0.5, 0, 0]
  assert np.mean(m2.query(quat, imu2, 1.0) == m2.cfg.hole_value) < 0.6
  assert np.all(m2.query(quat, imu2, 10.0) == m2.cfg.hole_value)  # forgotten after max_age_s


def test_leg_self_filter():
  q = np.array([0.0, 0.9, -1.8] * 4)
  seg = EM.leg_segments(q)
  feet = seg[1::2, 1]
  assert np.all(feet[:, 2] < -0.25) and np.all(feet[:, 2] > -0.40)  # feet ~0.3 m below the base
  mid_calf = seg[1::2].mean(1)
  assert EM.near_segments(mid_calf, seg, 0.05).all()
  assert not EM.near_segments(np.array([[0.0, 0.0, -0.32]]), seg, 0.05).any()  # ground under the belly is kept


def test_pose_buffer_interpolation():
  buf = EM.PoseBuffer(size=8)
  assert buf.at(0.0) is None
  q0 = np.array([1.0, 0, 0, 0])
  buf.push(0.0, q0, np.zeros(3), np.zeros(12))
  buf.push(1.0, q0, np.array([1.0, 2.0, 0.5]), np.ones(12))
  quat, pos, q = buf.at(0.25)
  assert np.allclose(pos, [0.25, 0.5, 0.125]) and np.allclose(q, 0.25) and np.isclose(np.linalg.norm(quat), 1.0)
  assert np.allclose(buf.at(-5.0)[1], 0.0) and np.allclose(buf.at(5.0)[1], [1.0, 2.0, 0.5])  # clamped
  for k in range(20):  # ring wrap-around keeps the newest samples
    buf.push(2.0 + k, q0, np.array([float(k), 0, 0]))
  assert np.allclose(buf.at(21.0)[1], [19.0, 0, 0]) and np.allclose(buf.at(18.5)[1], [16.5, 0, 0])


def test_capture_pose_registration():
  """A scan arriving 0.2 s late puts the step edge where it is when registered at the CAPTURE pose, and shifts it by
  the robot's motion when registered at the ARRIVAL pose."""
  quat = np.array([1.0, 0, 0, 0])
  buf = EM.PoseBuffer()
  for k in range(101):  # 0.5 m/s forward for 0.2 s at 500 Hz
    t = k / 500
    buf.push(t, quat, np.array([0.5 * t, 0.0, 0.30]))
  pts = _ground_points_lidar(quat, np.array([0.0, 0.0, 0.30]), step_x=0.30, step_h=0.10)  # captured at t = 0
  arrival, latency = 0.2, 0.2
  good, bad = EM.ElevationMap(), EM.ElevationMap()
  qc, pc, _ = buf.at(arrival - latency)
  good.integrate(pts, qc, pc, arrival - latency)
  qa, pa, _ = buf.at(arrival)
  bad.integrate(pts, qa, pa, arrival)
  imu_q = np.array([0.05, 0.0, 0.30])  # query pose: the crop point x = +0.3 lies at world x = 0.35
  i = np.argmin(np.linalg.norm(good.crop[:, :2] - [0.3, 0.0], axis=1))
  assert abs(good.query(quat, imu_q, arrival)[i] - (-0.10)) < 0.02  # step correctly at world x = 0.30
  assert abs(bad.query(quat, imu_q, arrival)[i]) < 0.02  # misregistered: step pushed to x = 0.40, reads flat here
  # per-tick re-query: the same map seen from a pose 5 cm further on gives a different crop
  assert not np.allclose(good.query(quat, imu_q, arrival), good.query(quat, imu_q + [0.05, 0, 0], arrival))
