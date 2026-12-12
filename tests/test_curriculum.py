"""Rough-terrain env: ANYmal terrain_levels_vel logic, teleport onto tiles, NaN-free rollout."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco_playground._src import wrapper

from go2_mjx.envs import make_env, randomizer_for


@pytest.fixture(scope="module")
def env():
  return make_env("Go2JoystickRough")


def test_curriculum_rule(env):
  """Promote past half a tile; demote below half the commanded path (ANYmal terrain_levels_vel)."""
  k = jax.random.PRNGKey(0)
  up = env.curriculum_update(jnp.asarray(3), jnp.asarray(2.5), jnp.asarray(10.0), k)  # > tile/2 = 2 m
  assert int(up) == 4
  down = env.curriculum_update(jnp.asarray(3), jnp.asarray(1.0), jnp.asarray(10.0), k)  # < 0.5 * 10 m
  assert int(down) == 2
  stay = env.curriculum_update(jnp.asarray(3), jnp.asarray(1.0), jnp.asarray(1.0), k)  # 1.0 >= 0.5 m required
  assert int(stay) == 3
  floor = env.curriculum_update(jnp.asarray(0), jnp.asarray(0.0), jnp.asarray(20.0), k)
  assert int(floor) == 0
  wrap = [int(env.curriculum_update(jnp.asarray(9), jnp.asarray(3.0), jnp.asarray(10.0), jax.random.PRNGKey(i)))
          for i in range(30)]
  assert all(0 <= w < env.rows for w in wrap) and len(set(wrap)) > 3  # promoted past the top -> random level


class _Q:  # the heading controller only reads data.qpos
  def __init__(self, qpos):
    self.qpos = qpos


def _ideal_tracker_displacement(e, n=512, T=1000):
  """Kinematic robot that tracks every command perfectly; net displacement after one 20 s episode."""
  def one(key):
    k0, k1 = jax.random.split(key)
    info = {"rng": k0, **e._episode_info(k1)}
    def body(c, _):
      xy, yaw, info = c
      q = jnp.concatenate([xy, jnp.zeros(1), jnp.array([jnp.cos(yaw / 2), 0, 0, jnp.sin(yaw / 2)])])
      info = e._update_command(_Q(q), info)
      vx, vy, wz = info["command"]
      v = jnp.array([jnp.cos(yaw) * vx - jnp.sin(yaw) * vy, jnp.sin(yaw) * vx + jnp.cos(yaw) * vy])
      return (xy + v * e.dt, yaw + wz * e.dt, info), None
    (xy, _, _), _ = jax.lax.scan(body, (jnp.zeros(2), jnp.zeros(()), info), None, length=T)
    return jnp.linalg.norm(xy)
  return np.asarray(jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(3), n)))


def test_heading_commands_allow_promotion(env):
  """Regression guard for blind v1: with heading commands a perfect tracker clears the 2 m promotion
  distance in most episodes (the old Playground scheme walked circles: median ~1 m)."""
  assert env._config.command_config.heading_mode
  d = _ideal_tracker_displacement(env)
  assert np.mean(d > env.tile / 2) >= 0.8, np.median(d)


def test_heading_controller_turns_toward_heading(env):
  info = {"rng": jax.random.PRNGKey(0), **env._episode_info(jax.random.PRNGKey(1))}
  info = env._update_command(_Q(env.init_qpos), info)  # first call resamples (yaw 0)
  h = float(info["heading"])
  wz = float(info["command"][2])
  if not bool(info["cmd_stand"]) and abs(h) > 1e-3:
    assert np.sign(wz) == np.sign(np.arctan2(np.sin(h), np.cos(h)))
    assert abs(wz) <= 1.0 + 1e-6
  assert int(info["cmd_timer"]) == round(env._config.command_config.resample_s / env.dt) - 1


def test_spawn_on_tile(env):
  for i in range(10):
    s = env.reset(jax.random.PRNGKey(i))
    lvl, col = int(s.info["terrain_level"]), int(s.info["terrain_col"])
    assert lvl <= env._config.curriculum.max_init_level
    o = np.asarray(env.origins[lvl, col])
    assert np.linalg.norm(np.asarray(s.data.qpos[:2]) - o[:2]) < 0.4
    assert abs(float(s.data.qpos[2]) - o[2] - env._config.curriculum.spawn_height) < 1e-5


def test_teleport_and_levels_under_wrappers(env):
  n = 32
  rf = functools.partial(randomizer_for(env), rng=jax.random.split(jax.random.PRNGKey(0), n))
  w = wrapper.wrap_for_brax_training(env, episode_length=50, randomization_fn=rf)  # short episodes
  reset, step = jax.jit(w.reset), jax.jit(w.step)
  s = reset(jax.random.split(jax.random.PRNGKey(1), n))
  cols0 = np.asarray(s.info["terrain_col"])
  for _ in range(160):  # three episode boundaries
    s = step(s, jnp.zeros((n, 12)))
    assert np.all(np.isfinite(np.asarray(s.obs["state"])))
  # standing still under nonzero commands for 1 s -> mostly demoted; columns never change
  assert np.array_equal(np.asarray(s.info["terrain_col"]), cols0)
  lvl = np.asarray(s.info["terrain_level"])
  assert lvl.min() >= 0 and lvl.max() < env.rows
  # the robot is on (near) its current tile platform after the last teleport
  o = np.asarray(env.origins)[lvl, cols0]
  assert np.median(np.linalg.norm(np.asarray(s.data.qpos[:, :2]) - o[:, :2], axis=-1)) < 1.0


def test_perceptive_actor_sees_corrupted_map():
  e = make_env("Go2JoystickRough", overrides={"actor_groups": "proprio,terrain"})
  s = e.reset(jax.random.PRNGKey(2))
  hm_actor = np.asarray(s.obs["state"][45:])
  assert hm_actor.shape == (117,)
  clean = np.asarray(e.sens.height_map(s.data))
  assert not np.allclose(hm_actor, clean)  # noise / holes / offset applied
  assert np.abs(hm_actor - clean).max() < 1.0


def test_body_contact_detection(env):
  """Belly on the ground -> base contact terminates; knees in the ground -> undesired contacts."""
  s = env.reset(jax.random.PRNGKey(4))
  o = env.origins[int(s.info["terrain_level"]), int(s.info["terrain_col"])]
  q = s.data.qpos.at[2].set(o[2] + 0.05).at[7:].set(jnp.array([0.0, 1.5, -2.7] * 4))
  d = jax.jit(lambda d: __import__("mujoco").mjx.forward(env.mjx_model, d))(s.data.replace(qpos=q))
  priv = env.sens.privileged(d)
  terms, done = env._task_terms(d, dict(s.info), priv)
  assert bool(done) and float(terms["undesired_contacts"]) >= 1
  d0 = jax.jit(lambda d: __import__("mujoco").mjx.forward(env.mjx_model, d))(s.data)
  terms0, done0 = env._task_terms(d0, dict(s.info), env.sens.privileged(d0))
  assert not bool(done0) and float(terms0["undesired_contacts"]) == 0


def test_anymal_reward_set_unclipped_and_zeroes_go1_shaping():
  """--reward_set anymal: Go1 posture/clearance shaping off, reward = sum(weighted terms) * dt, no max(0, .)."""
  from go2_mjx.envs.rough import REWARD_SETS, RoughJoystick, rough_config
  env = RoughJoystick("train", rough_config(), REWARD_SETS["anymal"])
  sc, rc = env.config.reward_config.scales, env.config.reward_config
  for k in ("pose", "feet_clearance", "feet_height", "stand_still", "energy", "termination"):
    assert sc[k] == 0.0, k
  assert not rc.only_positive and rc.air_time_threshold == 0.5
  assert sc.dof_pos_limits < 0 and sc.torques < 0 and sc.action_rate < 0  # kept for the real motors
  s = jax.jit(env.reset)(jax.random.PRNGKey(0))
  step = jax.jit(env.step)
  k = jax.random.PRNGKey(1)
  neg = False
  for _ in range(60):  # flailing: penalties dominate on some steps
    k, sub = jax.random.split(k)
    s = step(s, jax.random.uniform(sub, (12,), minval=-1, maxval=1))
    raw = sum(float(s.metrics[f"reward/{n}"]) for n in env.reward_names)
    assert np.isclose(float(s.reward), raw * env.dt, rtol=1e-4, atol=1e-6)
    neg |= float(s.reward) < 0
  assert neg, "unclipped reward never went negative under random actions"


def test_flat_defaults_keep_go1_clip():
  from go2_mjx.envs.joystick import default_config
  rc = default_config().reward_config
  assert rc.only_positive and rc.air_time_threshold == 0.1 and rc.scales.feet_clearance == -2.0


def test_feet_stumble_geometry():
  """feet_stumble counts feet with a step face >= 2 cm above the sole within 4 cm: 0 on flat ground or on top of /
  above a curb, 4 with every foot against the face."""
  import jax.numpy as jnp
  import numpy as np
  from go2_mjx.envs import rough as RG
  cfg = RG.rough_config()
  cfg.terrain_set = "extended_curbs"
  e = RG.RoughJoystick("train", cfg)
  g = e.grid
  k = list(g.kind_names).index("curbs")
  r = 6
  c = int(np.where(np.asarray(g.kind_index)[r] == k)[0][0])
  o = g.origins[r, c]
  xs = np.arange(0.4, 2.0, 0.02)
  hs = np.asarray(e.sens.terrain_height(jnp.asarray(np.c_[o[0] + xs, np.full_like(xs, o[1])])))
  edge = xs[np.argmax(hs > o[2] + 0.02)]
  top = hs.max() - o[2]
  f = lambda dx, z: float(e._feet_stumble(jnp.tile(jnp.array([o[0] + dx, o[1], o[2] + z]), (4, 1))))  # noqa: E731
  assert f(0.0, 0.022) == 0.0
  assert f(edge - 0.02, 0.022) == 4.0
  assert f(edge - 0.02, 0.022 + top + 0.05) == 0.0
  assert f(edge + 0.06, top + 0.022) == 0.0


# --- actor-map offset / drift / refresh keys -------------------------------------------------------------
def _map_env(**ov):
  base = {"actor_groups": "proprio,terrain"}
  base.update(ov)
  return make_env("Go2JoystickRough", overrides=base)


def test_map_corruption_defaults_unchanged():
  from go2_mjx import sensors as S
  e = _map_env()
  assert e._elev == S.ElevationNoiseCfg() and e._z_drift_std == 0.0


def _roll_map(e, data, n_steps, n_env=64):
  """Run `_actor_height_map` n_steps on a fixed clean map; returns (maps [T, B, 117], offsets [T, B])."""
  clean = jnp.asarray(np.asarray(e.sens.height_map(data)))
  s = e.reset(jax.random.PRNGKey(0))
  infos = jax.vmap(lambda k: dict(s.info, rng=k, hm_offset=jnp.zeros(())))(jax.random.split(jax.random.PRNGKey(5), n_env))

  def one(info, _):
    info = dict(info)
    hm = e._actor_height_map(data, info, clean)
    info["hm_step"] = info["hm_step"] + 1
    return info, (hm, info["hm_offset"] + info["hm_drift"])

  def run(info):
    return jax.lax.scan(one, info, None, length=n_steps)[1]

  maps, offs = jax.jit(jax.vmap(run))(infos)
  return clean, np.swapaxes(np.asarray(maps), 0, 1), np.swapaxes(np.asarray(offs), 0, 1)


@pytest.mark.parametrize("masked", [False, True])
def test_map_hold_steps_one_refreshes_every_step(masked):
  ov = {"clean_actor_map": False, "map_hold_steps": 1}
  if masked:
    ov.update({"actor_groups": "proprio,terrain,terrain_mask", "map_mask": True})
  e = _map_env(**ov)
  d = e.reset(jax.random.PRNGKey(3)).data
  _, maps, _ = _roll_map(e, d, 6, n_env=4)
  assert all(not np.allclose(maps[t], maps[t + 1]) for t in range(5))  # fresh noise every step
  e5 = _map_env(**dict(ov, map_hold_steps=5))
  _, maps5, _ = _roll_map(e5, d, 6, n_env=4)
  assert np.allclose(maps5[1], maps5[2]) and np.allclose(maps5[3], maps5[4])  # held between updates
  assert not np.allclose(maps5[4], maps5[5])  # refreshed at step 5


@pytest.mark.parametrize("masked", [False, True])
def test_map_z_drift_statistics_and_clip(masked):
  std, clip = 0.005, 0.04
  ov = {"clean_actor_map": False, "map_hold_steps": 1, "map_z_drift_std": std, "map_z_drift_clip": clip}
  if masked:
    ov.update({"actor_groups": "proprio,terrain,terrain_mask", "map_mask": True})
  e = _map_env(**ov)
  d = e.reset(jax.random.PRNGKey(3)).data
  T = 500  # 10 s
  clean, maps, offs = _roll_map(e, d, T, n_env=256)
  emp = offs[-1].std()
  expect = std * np.sqrt(T * e.dt)  # ~1.6 cm; clipping at 4 cm barely binds
  assert 0.8 * expect < emp < 1.2 * expect, (emp, expect)
  assert np.abs(offs).max() <= clip + 1e-6
  # the actor map carries the drifting offset: mean (map - clean) over non-hole cells ~ offset (noise averages out)
  diff = maps[-1] - np.asarray(clean)[None]
  valid = maps[-1] != 0.0  # holes read exactly hole_value 0 (the clean map here is 5-16 cm, never 0)
  est = np.array([diff[b][valid[b]].mean() for b in range(diff.shape[0])])
  assert np.median(np.abs(est - offs[-1])) < 0.005


def test_map_offset_dr_key():
  """Per-episode z offsets are drawn from U(+-map_offset_dr) at each episode start, and the drift resets to 0."""
  e = _map_env(clean_actor_map=False, map_offset_dr=0.01)
  s = e.reset(jax.random.PRNGKey(0))

  def start(k):
    info = dict(s.info, rng=k, hm_drift=jnp.asarray(0.5))
    _, info = e._episode_start(s.data, info, jnp.asarray(True))
    return info["hm_offset"], info["hm_drift"]

  offs, drift = jax.jit(jax.vmap(start))(jax.random.split(jax.random.PRNGKey(7), 512))
  offs = np.asarray(offs)
  assert np.abs(offs).max() <= 0.01 + 1e-6 and offs.std() > 0.004  # U(-1, 1) cm: std 0.58 cm
  assert np.all(np.asarray(drift) == 0.0)
