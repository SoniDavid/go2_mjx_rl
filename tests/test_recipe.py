"""Building-stair recipe pieces: motor envelope, proprio history, swing target, mask."""

import jax
import jax.numpy as jnp
import numpy as np

from go2_mjx import obs as O
from go2_mjx.envs import make_env


def test_motor_envelope_caps_torque_towards_motion_at_speed_limit():
  env = make_env("Go2JoystickFlat", overrides={"motor_envelope": True})
  d = env.reset(jax.random.PRNGKey(0)).data
  vmax = np.asarray(env._vel_limits)
  dq = jnp.asarray(vmax)  # every joint at its limit, moving +
  d = d.replace(qvel=d.qvel.at[6:18].set(dq))
  ctrl = env.default_pose + 1.0  # PD would push hard in + (the direction of motion)
  c2 = env._envelope_ctrl(d, ctrl)
  m = env.mjx_model
  g, b = m.actuator_gainprm[:12, 0], m.actuator_biasprm[:12, :3]
  q = d.qpos[7:19]
  tau = g * c2 + b[:, 0] + b[:, 1] * q + b[:, 2] * dq
  assert np.all(np.asarray(tau) <= 1e-4)  # no torque left towards the motion
  # braking (against the motion) is still allowed up to the torque limit
  c3 = env._envelope_ctrl(d, env.default_pose - 1.0)
  tau3 = g * c3 + b[:, 0] + b[:, 1] * q + b[:, 2] * dq
  assert np.all(np.asarray(tau3) < -1.0)


def test_history_obs_layout():
  env = make_env("Go2JoystickFlat", overrides={"history": 3})
  s = env.reset(jax.random.PRNGKey(0))
  st = np.asarray(s.obs["state"])
  assert st.shape == (O.PROPRIO_DIM * 4,)
  hist = st[O.PROPRIO_DIM:].reshape(3, O.PROPRIO_DIM)
  assert np.allclose(hist, st[:O.PROPRIO_DIM])  # episode start: filled with the current frame
  s2 = jax.jit(env.step)(s, jnp.zeros(12))
  h2 = np.asarray(s2.obs["state"])[O.PROPRIO_DIM:].reshape(3, O.PROPRIO_DIM)
  assert np.allclose(h2[-1], st[:O.PROPRIO_DIM])  # newest history frame = previous step's proprio


def test_diverged_state_ends_episode_with_zero_reward_and_obs():
  env = make_env("Go2JoystickFlat")
  s = env.reset(jax.random.PRNGKey(0))
  qvel = s.data.qvel.at[6].set(1e6)  # an exploded joint, as MuJoCo Warp produced on stair edges
  s = s.replace(data=s.data.replace(qvel=qvel))
  s2 = jax.jit(env.step)(s, jnp.zeros(12))
  assert float(s2.done) == 1.0 and float(s2.metrics["diverged"]) == 1.0
  assert float(s2.reward) == 0.0
  assert all(np.all(np.asarray(v) == 0.0) for v in jax.tree_util.tree_leaves(s2.obs))
  s3 = jax.jit(env.step)(env.reset(jax.random.PRNGKey(1)), jnp.zeros(12))
  assert float(s3.metrics["diverged"]) == 0.0 and float(s3.done) == 0.0


def test_swing_target_flat_is_base():
  env = make_env("Go2JoystickFlat")
  feet = jnp.array([[0.2, 0.1, 0.0], [0.2, -0.1, 0.0], [-0.2, 0.1, 0.0], [-0.2, -0.1, 0.0]])
  t = env._swing_target(jnp.array([1.0, 0, 0, 0]), jnp.array([0.5, 0.0, 0.0]), feet)
  assert np.allclose(np.asarray(t), env.config.swing_apex_base)


def test_stairs_teach_pieces():
  """Stair teacher: clean actor map, shorter promotion distance, per-kind level metrics."""
  from go2_mjx.envs.rough import RECIPES
  env = make_env("Go2JoystickRough", overrides={**RECIPES["stairs_teach"], "actor_groups": "proprio,terrain"})
  assert env._promote_dist == 1.2
  assert float(env.curriculum_update(jnp.int32(3), jnp.float32(1.3), jnp.float32(10.0), jax.random.PRNGKey(0))) == 4
  assert float(env.curriculum_update(jnp.int32(3), jnp.float32(1.1), jnp.float32(10.0), jax.random.PRNGKey(0))) == 2
  s = env.reset(jax.random.PRNGKey(0))
  s = jax.jit(env.step)(s, jnp.zeros(12))
  for k in ("stairs_down_real", "stairs_up_real", "curbs_real"):
    assert f"level_{k}" in s.metrics and f"frac_{k}" in s.metrics
  kind = int(env._kind_index[s.info["terrain_level"], s.info["terrain_col"]])
  name = env.grid.kind_names[kind]
  if name in env._log_kinds:
    assert float(s.metrics[f"frac_{name}"]) == 1.0
    assert float(s.metrics[f"level_{name}"]) == float(s.info["terrain_level"])
  # the actor map is the clean one: same as the critic's height-map slice, no noise / offset / holes
  clean = env.sens.height_map(s.data)
  hm = env._actor_height_map(s.data, dict(s.info), clean)
  assert np.allclose(np.asarray(hm), np.clip(np.asarray(clean), -env.sens.grid.clip, env.sens.grid.clip))


def test_gait_ref_z_spline():
  """PGTT gait.get_z: stance for phase <= pi, apex at 1.5 pi, back to stance at 2 pi."""
  from go2_mjx.envs.rough import gait_ref_z
  ph = jnp.array([0.0, jnp.pi, 1.25 * jnp.pi, 1.5 * jnp.pi, 2 * jnp.pi - 1e-6])
  z = np.asarray(gait_ref_z(ph, -0.2, -0.3))
  assert np.allclose(z[[0, 1]], -0.3) and np.isclose(z[3], -0.2) and np.isclose(z[4], -0.3, atol=1e-6)
  assert -0.3 < z[2] < -0.2


def test_stairs_pgtt_gait_clock():
  """PGTT port: gait clock in actor + critic obs, phase advance, feet_phase / gait_contact rewards."""
  from go2_mjx.envs.rough import GAIT_PHASE0, RECIPES, REWARD_SETS
  ov = {**REWARD_SETS["pgtt"], **RECIPES["stairs_pgtt"], "actor_groups": "proprio,terrain,gait"}
  env = make_env("Go2JoystickRough", overrides=ov)
  assert "gait_clock" in env.actor_terms and "gait_clock" in env.critic_terms
  s = env.reset(jax.random.PRNGKey(0))
  n_hm = int(np.prod(env.sens.grid.shape))
  st = np.asarray(s.obs["state"])
  assert st.shape == (O.PROPRIO_DIM + n_hm + 9 + 5 * O.PROPRIO_DIM,)
  gc = st[O.PROPRIO_DIM + n_hm:O.PROPRIO_DIM + n_hm + 9]
  ph0 = np.asarray(GAIT_PHASE0)
  assert np.allclose(gc[:4], np.cos(ph0), atol=1e-5) and np.allclose(gc[4:8], np.sin(ph0), atol=1e-5)
  f = float(s.info["gait_freq"])
  assert 1.0 <= f <= 3.0 and np.isclose(gc[8], f)
  step = jax.jit(env.step)
  s1 = step(s, jnp.zeros(12))
  gc1 = np.asarray(s1.obs["state"])[O.PROPRIO_DIM + n_hm:O.PROPRIO_DIM + n_hm + 9]
  ph1 = np.mod(ph0 + 2 * np.pi * f * env.dt, 2 * np.pi)
  assert np.allclose(gc1[:4], np.cos(ph1), atol=1e-4)
  r = float(s1.metrics["reward/feet_phase"])
  assert 0.0 < r <= 1.0 and np.isfinite(float(s1.reward)) and float(s1.reward) >= 0.0
  assert float(s1.metrics["reward/gait_contact"]) <= 0.0


def test_deploy_policy_gait_clock_matches_training_rule(tmp_path):
  """deploy Policy: gait_clock slot = cos/sin(phase), freq; phase0 at start, += 2 pi f / rate after each observation."""
  import yaml
  pytest = __import__("pytest")
  onnx = pytest.importorskip("onnx")
  from onnx import TensorProto, helper
  import sys
  from pathlib import Path
  sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))
  from go2_deploy.policy import Policy
  dim = O.PROPRIO_DIM + 9
  g = helper.make_graph([helper.make_node("Slice", ["obs", "s", "e", "ax"], ["sl"]), helper.make_node("Mul", ["sl", "z"], ["action"])],
                        "p", [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["b", dim])],
                        [helper.make_tensor_value_info("action", TensorProto.FLOAT, ["b", 12])],
                        [helper.make_tensor("s", TensorProto.INT64, [1], [0]), helper.make_tensor("e", TensorProto.INT64, [1], [12]),
                         helper.make_tensor("ax", TensorProto.INT64, [1], [1]), helper.make_tensor("z", TensorProto.FLOAT, [1], [0.0])])
  onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), str(tmp_path / "policy.onnx"))
  slots, i = [], 0
  for n in O.GROUPS["proprio"] + ("gait_clock",):
    t = O.make_terms()[n]
    slots.append({"term": n, "start": i, "end": i + t.dims, "train_noise_halfwidth": 0.0})
    i += t.dims
  from go2_mjx import go2_constants as c
  from go2_mjx.envs.rough import GAIT_PHASE0
  dep = {"policy": {"file": "policy.onnx"}, "obs": {"dim": dim, "slots": slots}, "rate_hz": 50,
         "joint_order": {"sim_from_sdk": c.SIM_FROM_SDK.tolist(), "sdk_from_sim": c.SDK_FROM_SIM.tolist(), "sdk": list(c.JOINT_NAMES_SDK)},
         "action": {"default_pose_sim": c.DEFAULT_POSE.tolist(), "action_scale": 0.5},
         "motor": {"Kp": 35.0, "Kd": 0.5, "joint_range_rad": {n: [-3, 3] for n in c.JOINT_NAMES_SDK},
                   "torque_limits_Nm": {n.replace("_joint", ""): 23.7 for n in c.JOINT_NAMES_SDK}},
         "gait": {"freq_hz": 2.0, "phase0_sim": [float(v) for v in GAIT_PHASE0]}}
  (tmp_path / "deploy.yaml").write_text(yaml.safe_dump(dep))
  pol = Policy(tmp_path)
  args = ([1, 0, 0, 0], np.zeros(3), np.asarray(c.DEFAULT_POSE)[c.SDK_FROM_SIM], np.zeros(12), np.zeros(3))
  o0, o1 = pol.observe(*args), pol.observe(*args)
  ph0 = np.asarray(GAIT_PHASE0)
  assert np.allclose(o0[45:49], np.cos(ph0), atol=1e-6) and np.isclose(o0[53], 2.0)
  assert np.allclose(o1[45:49], np.cos(ph0 + 2 * np.pi * 2.0 / 50), atol=1e-6)
  pol.reset()
  assert np.allclose(pol.observe(*args)[45:49], np.cos(ph0), atol=1e-6)


def test_stairs_pgtt_velterm_overspeed():
  """Calf-speed limit: substep peak >= final |dq|, unclipped dof_vel_over, termination at 1.3x the limit."""
  from go2_mjx.envs.rough import RECIPE_ACTOR_GROUPS, RECIPES, REWARD_SETS
  ov = {**REWARD_SETS["pgtt"], **RECIPES["stairs_pgtt_velterm"], "actor_groups": RECIPE_ACTOR_GROUPS["stairs_pgtt_velterm"]}
  env = make_env("Go2JoystickRough", overrides=ov)
  assert env.config.terminate_on_overspeed and env.config.reward_config.unclipped == "dof_vel_over"
  s = env.reset(jax.random.PRNGKey(0))
  d, peak = env._physics_peak(s.data, env.default_pose, env.default_pose, jnp.asarray(0))
  assert np.all(np.asarray(peak) >= np.abs(np.asarray(d.qvel[6:18])) - 1e-6)
  step = jax.jit(env.step)
  calm = step(s, jnp.zeros(12))
  assert float(calm.metrics["overspeed_trip"]) == 0.0 and float(calm.done) == 0.0
  fast = s.replace(data=s.data.replace(qvel=s.data.qvel.at[6 + 2].set(30.0)))  # FL calf at ~1.9x its 15.7 limit
  s1 = step(fast, jnp.zeros(12))
  assert float(s1.metrics["dq_calf_peak"]) >= 30.0 - 1e-3
  assert float(s1.metrics["overspeed_trip"]) == 1.0 and float(s1.done) == 1.0
  over = float(s1.metrics["reward/dof_vel_over"])
  assert over < -10.0  # -0.1 x (30 - 14.13)^2 ~ -25
  # unclipped: the step reward is pulled below 0 even though the pgtt set clips the rest at >= 0
  assert float(s1.reward) < 0.0


def test_stairs_stage_terrain_range():
  """PGTT stage port: stage10 tiles are drawn at random (no promote/demote rows) with stair risers <= 10 cm."""
  from go2_mjx import subterrains as ST
  from go2_mjx.envs.rough import RECIPES, RECIPE_ACTOR_GROUPS
  ov = {**RECIPES["stairs_stage10"], "actor_groups": RECIPE_ACTOR_GROUPS["stairs_stage10"]}
  env = make_env("Go2JoystickRough", overrides=ov)
  g = env.grid
  assert not g.cfg.curriculum and not env.curriculum
  assert g.difficulty.max() <= (10 - 3) / 17 + 1e-6 and g.difficulty.min() >= 0.0
  n = int(round(g.cfg.tile / g.cfg.res))
  pit = ST.stairs_down_real(g.difficulty.max(), np.random.default_rng(0), n, g.cfg.res)
  riser = np.max(np.abs(np.diff(np.unique(np.round(pit, 4)))))
  assert riser <= 0.1 + 1e-4


def test_stairs_stage3_is_pgtt_first_stage():
  """PGTT-style stage 3: difficulty fixed at 0 -> 3 cm risers, no promote/demote."""
  from go2_mjx.envs.rough import RECIPES
  r = RECIPES["stairs_stage3"]
  assert [float(v) for v in r["terrain_stage"].split(",")] == [0.0, 0.0]
  assert r["terrain_curriculum"] is False and r["terminate_on_overspeed"] is True
