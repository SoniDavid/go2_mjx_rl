"""Ascent training code: metrics, curriculum rule, aimed commands, height-gain reward."""
import jax
import jax.numpy as jnp
import numpy as np

from go2_mjx.envs import make_env
from go2_mjx.envs.rough import ASC_BIN_NAMES, RECIPE_ACTOR_GROUPS, RECIPES


def _env(recipe, **extra):
  ov = {**RECIPES[recipe], "actor_groups": RECIPE_ACTOR_GROUPS[recipe], "reward_config.scales.feet_phase": 1.0, **extra}
  return make_env("Go2JoystickRough", overrides=ov)


def _asc_tile(env, min_riser=0.12):
  lv, cl = np.nonzero(np.asarray(env._tile_is_asc) & (np.asarray(env._tile_riser) >= min_riser))
  assert len(lv), "no ascent tile with that riser"
  return int(lv[0]), int(cl[0])


def test_recipes_and_metric_keys():
  env = _env("asc_allon")
  assert env._config.curriculum.promote_rise_steps == 2.0 and env._config.cmd_aim_p == 0.8
  assert env._config.gait.ref == "terrain" and "ascent_progress" in env._config.reward_config.unclipped
  assert float(np.max(np.asarray(env._tile_riser))) > 0.22  # risers past 20 cm on the top rows
  state = jax.jit(env.reset)(jax.random.PRNGKey(0))
  step = jax.jit(env.step)
  for _ in range(5):
    state = step(state, jnp.zeros(12))
  for k in ("asc_fwd", "term_flip", "term_task", *(f"asc_{w}_{b}" for b in ASC_BIN_NAMES for w in ("n", "ok"))):
    assert k in state.metrics and np.isfinite(float(state.metrics[k])), k
  assert np.isfinite(float(state.reward))


def test_curriculum_promotes_on_height_gained():
  env = _env("asc_base")
  lv, cl = _asc_tile(env, 0.05)
  r = float(env._tile_riser[lv, cl])
  key = jax.random.PRNGKey(0)
  up = env.curriculum_update(jnp.int32(lv), jnp.float32(0.3), jnp.float32(9.0), key, jnp.int32(cl), jnp.float32(2.1 * r))
  stay = env.curriculum_update(jnp.int32(lv), jnp.float32(0.3), jnp.float32(9.0), key, jnp.int32(cl), jnp.float32(1.5 * r))
  down = env.curriculum_update(jnp.int32(lv), jnp.float32(3.0), jnp.float32(1.0), key, jnp.int32(cl), jnp.float32(0.5 * r))
  assert int(up) == min(lv + 1, env.rows - 1) or (lv + 1 >= env.rows)
  assert int(stay) == lv  # walked 0.3 m on a 9 m command: the distance rule would demote; height rule keeps it
  assert int(down) == max(lv - 1, 0)  # walked far (distance rule would promote) but gained < 1 riser


def test_ascent_progress_pays_only_new_height():
  env = _env("asc_allon")
  lv, cl = _asc_tile(env)
  state = jax.jit(env.reset)(jax.random.PRNGKey(1))
  info = dict(state.info, terrain_level=jnp.int32(lv), terrain_col=jnp.int32(cl),
              spawn_gz=env.origins[lv, cl, 2], max_rise=jnp.zeros(()))
  priv = env.sens.privileged(state.data)
  r = float(env._tile_riser[lv, cl])
  o = np.asarray(env.origins[lv, cl])
  # a base position over the 2nd ring out of the pit (+x): ground there is the pit floor + 2 risers
  tread_guess = [0.25, 0.30, 0.35]
  gains = []
  for t in tread_guess:
    xy = jnp.array([o[0] + 2.0 - (5 - 1.5) * t, o[1]])
    data = state.data.replace(qpos=state.data.qpos.at[:2].set(xy))
    info2 = dict(info)
    pay = float(env._ascent_terms(data, info2, priv)) * env.dt
    gains.append((pay, float(info2["max_rise"])))
    again = float(env._ascent_terms(data, info2, priv)) * env.dt  # same height again: no new maximum, no pay
    assert again == 0.0
  assert any(g[0] > 0.5 * r and abs(g[0] - g[1]) < 1e-6 for g in gains), gains


def test_aimed_commands_point_at_a_face():
  env = _env("asc_allon", cmd_aim_p=1.0)
  lv, cl = _asc_tile(env)
  state = jax.jit(env.reset)(jax.random.PRNGKey(2))
  info = dict(state.info, terrain_level=jnp.int32(lv), terrain_col=jnp.int32(cl), cmd_timer=jnp.int32(0))
  out = env._update_command(state.data, info)
  assert 0.3 <= float(out["cmd_v"][0]) <= 1.0 and abs(float(out["cmd_v"][1])) <= 0.2
  h = float(out["heading"])
  assert abs(h / (np.pi / 2) - round(h / (np.pi / 2))) < 1e-5
