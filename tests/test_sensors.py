"""Fast invariants of the Go2 sensor layer. The full CPU-vs-MJX check is tools/check_sensors.py."""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from go2_mjx import go2_constants as c
from go2_mjx import obs as O
from go2_mjx import sensors as S
from go2_mjx.terrain import TerrainCfg, load_model


@pytest.fixture(scope="module")
def standing():
  m = load_model("flat")
  d = mujoco.MjData(m)
  mujoco.mj_resetDataKeyframe(m, d, 0)
  d.ctrl[:] = c.DEFAULT_POSE
  for _ in range(500):
    mujoco.mj_step(m, d)
  return m, d, S.Go2Sensors.from_model(m)


def test_joint_order_permutations():
  sim = np.arange(12)
  sdk = c.sim_to_sdk(sim)
  assert [c.JOINT_NAMES_SIM[i] for i in sdk] == list(c.JOINT_NAMES_SDK)
  assert np.array_equal(c.sdk_to_sim(sdk), sim)
  assert [c.FEET_GEOMS[i] for i in c.FEET_SDK_FROM_SIM] == ["FR", "FL", "RR", "RL"]


def test_model_matches_constants():
  m = load_model("flat")
  names = [m.joint(i).name for i in range(1, m.njnt)]
  assert tuple(names) == c.JOINT_NAMES_SIM
  assert np.allclose(m.jnt_range[1:], c.JOINT_RANGE, atol=1e-4)
  assert np.allclose(np.abs(m.actuator_forcerange[:, 1]), [24, 24, 45.43] * 4)


def test_projected_gravity_rotations():
  assert np.allclose(S.projected_gravity(jnp.array([1.0, 0, 0, 0])), [0, 0, -1])
  # 90 deg roll (about x): gravity moves onto body -y
  q = jnp.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0])
  assert np.allclose(S.projected_gravity(q), [0, -1, 0], atol=1e-6)
  # 90 deg pitch nose-down (about +y): gravity moves onto body +x
  q = jnp.array([np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0])
  assert np.allclose(S.projected_gravity(q), [1, 0, 0], atol=1e-6)


def test_standing_readings(standing):
  m, d, sens = standing
  imu = sens.imu(d)
  assert np.allclose(S.projected_gravity(imu["quat"]), [0, 0, -1], atol=0.02)
  assert np.allclose(imu["acc"], [0, 0, 9.81], atol=0.3)
  fn = np.asarray(sens.foot_normal_force(d))
  assert np.all(fn > S.FootForceCfg().contact_threshold_newton)
  assert abs(fn.sum() - sens.total_mass * 9.81) / (sens.total_mass * 9.81) < 0.1
  assert np.all(np.abs(sens.height_map(d)) < 0.05)


def test_hfield_lookup_matches_raycast():
  m = load_model("rough", TerrainCfg(seed=3))
  sens = S.Go2Sensors.from_model(m)
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  rng = np.random.default_rng(1)
  for _ in range(50):
    xy = rng.uniform(-9.5, 9.5, 2)
    dist = mujoco.mj_ray(m, d, np.array([*xy, 2.0]), np.array([0, 0, -1.0]), None, 1, -1, np.zeros(1, np.int32))
    assert abs((2.0 - dist) - float(sens.terrain_height(jnp.asarray(xy)))) < 0.015


def test_foot_force_contact_model():
  k = jax.random.PRNGKey(0)
  cfg = S.FootForceCfg()
  for i in range(20):
    k, k1, k2 = jax.random.split(k, 3)
    gain, off = S.sample_foot_force_dr(k1, cfg)
    assert np.all(S.foot_contact_from_raw(S.foot_force_raw(jnp.zeros(4), k2, gain, off, cfg), cfg) == 0)
    assert np.all(S.foot_contact_from_raw(S.foot_force_raw(jnp.full(4, 30.0), k2, gain, off, cfg), cfg) == 1)


def test_obs_dims_and_contract(tmp_path, standing):
  _, d, sens = standing
  terms = O.make_terms(sens.grid)
  ctx = O.sensor_context(sens, d, jnp.zeros(3), jnp.zeros(12))
  assert O.build_obs(terms, O.term_names(("proprio",)), ctx).shape == (45,)
  assert O.build_obs(terms, O.term_names(("proprio", "contact")), ctx).shape == (49,)
  n_hm = int(np.prod(sens.grid.shape))
  assert O.build_obs(terms, O.term_names(("proprio", "contact", "terrain")), ctx).shape == (49 + n_hm,)
  ct = O.export_contract(terms, ("proprio", "contact"), tmp_path / "c.yaml")
  assert ct["obs_dim"] == 49 and all(s["sdk_source"] for s in ct["slots"])
  assert not any("SIM ONLY" in s["sdk_source"] for s in ct["slots"])


def test_hold_update():
  prev, new = jnp.zeros(3), jnp.ones(3)
  assert np.all(S.hold_update(prev, new, jnp.asarray(10), 5) == 1)
  assert np.all(S.hold_update(prev, new, jnp.asarray(11), 5) == 0)
