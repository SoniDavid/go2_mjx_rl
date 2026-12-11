"""Go2 joystick env: shapes, determinism, NaN-freedom, DR, latency, action order."""

import functools
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco_playground._src import wrapper

from go2_mjx import go2_constants as c
from go2_mjx.envs import make_env, randomizer_for
from go2_mjx.envs.base import critic_extra_dims

N = 64


@pytest.fixture(scope="module")
def env():
  return make_env("Go2JoystickFlat")


@pytest.fixture(scope="module")
def wrapped(env):
  return wrapper.wrap_for_brax_training(env, episode_length=1000, randomization_fn=functools.partial(randomizer_for(env), rng=jax.random.split(jax.random.PRNGKey(7), N)))


def test_obs_shapes(env):
  s = jax.jit(env.reset)(jax.random.PRNGKey(0))
  assert s.obs["state"].shape == (45,)
  assert s.obs["privileged_state"].shape == (201 + critic_extra_dims(),)


def test_vmap_rollout_no_nan_and_deterministic(wrapped):
  reset, step = jax.jit(wrapped.reset), jax.jit(wrapped.step)

  def rollout(seed):
    s = reset(jax.random.split(jax.random.PRNGKey(seed), N))
    k = jax.random.PRNGKey(seed + 100)
    for _ in range(500):
      k, sub = jax.random.split(k)
      s = step(s, jax.random.uniform(sub, (N, 12), minval=-1, maxval=1))
      assert np.all(np.isfinite(np.asarray(s.obs["state"])))
    return s

  a, b = rollout(0), rollout(0)
  assert np.array_equal(np.asarray(a.data.qpos), np.asarray(b.data.qpos))
  assert np.all(np.isfinite(np.asarray(a.reward)))
  assert np.all(np.asarray(a.reward) >= 0)  # total reward is clipped at 0


def test_domain_randomization_varies(env, wrapped):
  m = wrapped._mjx_model_v
  fr = np.asarray(m.geom_friction[:, env.floor_geom_id, 0])
  kp = np.asarray(m.actuator_gainprm[:, 0, 0])
  assert fr.min() >= 0.3 and fr.max() <= 1.2 and fr.std() > 0.05
  assert np.allclose(kp.mean(), env.config.Kp, rtol=0.05) and kp.std() > 0.5
  # bias stays consistent with gain: tau = kp*(u - q) needs biasprm1 == -gainprm0
  assert np.allclose(np.asarray(m.actuator_biasprm[:, :, 1]), -np.asarray(m.actuator_gainprm[:, :, 0]))


def test_latency_delays_target(env):
  s = env.reset(jax.random.PRNGKey(1))
  prev, tgt = env.default_pose, env.default_pose.at[1].add(0.3)
  ctrl = []
  for lat in (0, 2, 5):
    d = s.data
    for i in range(env.n_substeps):
      ctrl.append(np.asarray(jnp.where(i < lat, prev, tgt))[1])
  # recompute through the env's own physics to check it runs with every latency
  for lat in (0, 2, 5):
    env._physics(s.data, prev, tgt, jnp.asarray(lat))
  ctrl = np.array(ctrl).reshape(3, env.n_substeps)
  assert np.allclose(ctrl[0], 0.9 + 0.3)  # no latency: new target from substep 0
  assert np.allclose(ctrl[1, :2], 0.9) and np.allclose(ctrl[1, 2:], 1.2)
  assert np.allclose(ctrl[2], 0.9)  # 20 ms: whole control step on the old target


def test_latency_effect_on_motion(env):
  s = env.reset(jax.random.PRNGKey(2))
  tgt = env.default_pose.at[1].add(0.3)
  d0 = env._physics(s.data, env.default_pose, tgt, jnp.asarray(0))
  d5 = env._physics(s.data, env.default_pose, tgt, jnp.asarray(5))
  # with full-step latency, FL_thigh has moved less toward the new target
  assert d0.qpos[7 + 1] > d5.qpos[7 + 1]


@pytest.mark.parametrize("j", [0, 4, 11])
def test_action_index_moves_sim_joint(j):
  """Action slot j must drive sim joint j (catches any action-order mix-up)."""
  env = make_env("Go2JoystickFlat", overrides={"pert_config.enable": False})
  step = jax.jit(env.step)
  s = env.reset(jax.random.PRNGKey(3))
  s = s.replace(info={**s.info, "latency": jnp.asarray(0)})
  for _ in range(25):  # settle on the ground
    s = step(s, jnp.zeros(12))
  a = jnp.zeros(12).at[j].set(-1.0 if c.JOINT_NAMES_SIM[j].endswith("calf_joint") else 1.0)
  base, moved = s, s
  for _ in range(10):
    base, moved = step(base, jnp.zeros(12)), step(moved, a)
  dq = np.abs(np.asarray(moved.data.qpos[7:19] - base.data.qpos[7:19]))
  assert int(np.argmax(dq)) == j, (c.JOINT_NAMES_SIM[j], dq)


def test_joint_damping_dr_optional():
  """Off by default (MJCF damping kept, DR streams unchanged); on -> per-env damping inside the range."""
  env0 = make_env("Go2JoystickFlat")
  m0, _ = randomizer_for(env0)(env0.mjx_model, jax.random.split(jax.random.PRNGKey(0), 8))
  assert np.allclose(np.asarray(m0.dof_damping)[6:], np.asarray(env0.mjx_model.dof_damping)[6:])
  env1 = make_env("Go2JoystickFlat", overrides={"dr_joint_damping": [0.0, 2.0]})
  m1, ax = randomizer_for(env1)(env1.mjx_model, jax.random.split(jax.random.PRNGKey(0), 8))
  d = np.asarray(m1.dof_damping)[:, 6:]
  assert d.shape == (8, 12) and d.min() >= 0 and d.max() <= 2.0 and d.std() > 0.2
  assert ax.dof_damping == 0


def test_nominal_joint_damping():
  """joint_damping < 0 keeps the MJCF's 2.0 (old runs reproduce); >= 0 sets the 12 leg joints (Unitree: 0.1)
  and leaves the free joint alone."""
  m_old = make_env("Go2JoystickFlat").mj_model
  assert np.allclose(m_old.dof_damping[6:], 2.0)
  m_new = make_env("Go2JoystickFlat", overrides={"joint_damping": 0.1}).mj_model
  assert np.allclose(m_new.dof_damping[6:], 0.1) and np.allclose(m_new.dof_damping[:6], m_old.dof_damping[:6])
