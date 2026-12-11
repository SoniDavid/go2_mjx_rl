"""Go2 joystick (velocity-tracking) task, adapted from Playground rss2025 `locomotion/go1/joystick.py`.

Actor obs  = `obs.GROUPS` selected by `config.actor_groups` (default "proprio" -> 45 dims, deployable on EDU).
Critic obs = all sensor groups, clean (201) + feet air time, last contact, perturbation force (11).
Action     = 12 position offsets in sim joint order; target = default_pose + action_scale * action.

Per-episode quantities are resampled when `info["steps"] == 0`: Brax's autoreset resets `data` and `obs` but not `info`.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jnp
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

from .. import obs as O
from .. import sensors as S
from . import rewards as R
from .base import Go2Env, groups_from_str

CRITIC_GROUPS = ("proprio", "contact", "terrain", "imu_acc", "effort", "privileged")


def default_config() -> config_dict.ConfigDict:
  return config_dict.create(
      ctrl_dt=0.02,
      sim_dt=0.004,
      episode_length=1000,
      Kp=35.0,
      Kd=0.5,
      action_scale=0.5,
      soft_joint_pos_limit_factor=0.95,
      terrain_seed=0,
      actor_groups="proprio",
      min_base_height=0.12,  # m above terrain (IMU site); standing is ~0.30
      latency_substeps=[0, 5],  # inclusive range, x sim_dt -> 0..20 ms
      noise_level=1.0,
      foot_contact_threshold=10.0,  # N, matches sensors.FootForceCfg
      dr_link_mass=True,  # mass DR in the model (links x U(0.9, 1.1) + torso payload); False: payload as a force
      payload_kg=[-1.0, 1.5],  # used when dr_link_mass=False: per-episode vertical torso force m g (MuJoCo Warp)
      dr_joint_damping=[0.0, 0.0],  # [lo, hi] N m s/rad per joint per episode; [0, 0] = off (keep the MJCF's 2.0)
      # leg joint damping (N m s/rad); < 0 keeps menagerie's 2.0, Unitree's own go2.xml uses 0.1
      joint_damping=-1.0,
      terrain_set="extended",  # training grid set (subterrains.SETS); evaluation worlds are fixed
      # training hfield resolution (m); < 0 keeps terrain.TerrainGridCfg.res (0.05). MuJoCo interpolates an hfield
      # linearly between nodes, so a "vertical" step face is a ramp one node wide: 8 cm over 5 cm = 58 deg.
      terrain_res=-1.0,
      terrain_stage="",  # "lo,hi": training tiles span difficulty lo..hi only (stage curriculum); "" = 0..1
      terrain_curriculum=True,  # False: no promote/demote rows (PGTT stages); tiles drawn at random
      terrain_box_kinds="",  # comma list of sub-terrain kinds built from box geoms (vertical faces), e.g. stairs
      full_collision=False,  # add menagerie go2.xml's trunk/hip/thigh/calf collision shapes (terrain only)
      full_collision_hfield=False,  # full-collision shapes also collide with the hfield
      sphere_chains=0.0,  # >0: menagerie collision shapes as sphere chains on the hfield, spacing in radii
      # --- building-stair recipe; all off by default so old runs reproduce ---
      motor_envelope=False,  # DC-motor torque-speed envelope: torque toward motion falls to 0 at the URDF speed limit
      history=0,  # actor sees the previous `history` proprio frames (oldest first) after its current groups
      swing_apex_base=0.08,  # m: swing apex asked for on flat ground; + the terrain rise ahead of the foot
      swing_apex_max_rise=0.22,  # m: cap on the terrain rise added to the apex target
      impl="jax",  # MJX backend: "jax" or "warp"
      naconmax=16 * 8192,  # warp only: contacts summed over all envs (Playground Go1 rough: 8 x 8192)
      njmax=128,  # warp only: constraint rows per env
      mj_option="",  # MjOption overrides "key=value,..." (impratio, integrator, cone, ...), applied before put_model
      solver_iterations=-1,  # > 0 overrides the MJCF's Newton iterations (1)
      solver_ls_iterations=5,
      warp_graph_mode="",  # warp only: "" = MJX default; "JAX" / "NONE" (see envs/base.py)
      # end the episode when any joint's peak speed over the substeps exceeds overspeed_trip x its URDF limit (the
      # deploy runtime's instant DAMP trip is 1.3x); off by default
      terminate_on_overspeed=False,
      overspeed_trip=1.3,
      reward_config=config_dict.create(
          scales=config_dict.create(
              tracking_lin_vel=1.0,
              tracking_ang_vel=0.5,
              lin_vel_z=-0.5,
              ang_vel_xy=-0.05,
              orientation=-5.0,
              dof_pos_limits=-1.0,
              dof_vel_limits=0.0,  # off by default (old runs reproduce); new runs: -1.0
              dof_vel_over=0.0,  # squared, unclipped overspeed on the substep peak speed; recipe: -0.1
              pose=0.5,
              termination=-1.0,
              stand_still=-1.0,
              torques=-0.0002,
              action_rate=-0.01,
              energy=-0.001,
              feet_clearance=-2.0,
              feet_height=-0.2,
              feet_slip=-0.1,
              feet_air_time=0.1,
              feet_swing_apex=0.0,  # terrain-adaptive swing apex (PGTT-style); recipe: -0.5
          ),
          tracking_sigma=0.25,
          max_foot_height=0.1,
          air_time_threshold=0.1,  # s; feet_air_time pays (air - threshold) at touchdown
          only_positive=True,  # Go1: reward = max(0, sum) * dt. False: sum * dt (Isaac Lab / ANYmal)
          unclipped="",  # comma list of terms added after the only_positive clip, so the clip can't hide them
      ),
      pert_config=config_dict.create(
          enable=True,
          velocity_kick=[0.0, 1.0],
          kick_durations=[0.05, 0.2],
          kick_wait_times=[1.0, 3.0],
      ),
      command_config=config_dict.create(
          a=[1.0, 0.6, 1.0],  # |vx| m/s, |vy| m/s, |wz| rad/s
          b=[0.9, 0.25, 0.5],  # probability each component is nonzero when resampled
          p_stand=0.1,  # probability a resampled command is exactly zero
          mean_resample_s=5.0,
          # Isaac heading mode: draw (vx, vy, world heading) every `resample_s`; wz steers to the heading each step,
          # so the robot walks straight lines. The policy still sees (vx, vy, wz).
          heading_mode=False,
          resample_s=10.0,
          heading_stiffness=0.5,
      ),
  )


class Joystick(Go2Env):

  def __init__(self, task: str = "flat", config: config_dict.ConfigDict = None,
               config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
    super().__init__(task, config if config is not None else default_config(), config_overrides)
    self.actor_terms = O.term_names(groups_from_str(self._config.actor_groups))
    if self._config.history > 0:
      assert groups_from_str(self._config.actor_groups)[0] == "proprio", "history slices the leading proprio group"
    self.critic_terms = O.term_names(CRITIC_GROUPS)
    self._cmd_a = jnp.array(self._config.command_config.a)
    self._cmd_b = jnp.array(self._config.command_config.b)
    self.reward_names = tuple(self._config.reward_config.scales.keys())

  # Commands and per-episode randomisation
  def sample_command(self, rng: jax.Array, prev: jax.Array) -> jax.Array:
    """Playground's partial resampling (each component kept w.p. 0.5), plus an explicit standing prob."""
    k1, k2, k3, k4 = jax.random.split(rng, 4)
    y = jax.random.uniform(k1, (3,), minval=-self._cmd_a, maxval=self._cmd_a)
    z = jax.random.bernoulli(k2, self._cmd_b, (3,))
    w = jax.random.bernoulli(k3, 0.5, (3,))
    new = prev - w * (prev - y * z)
    return jnp.where(jax.random.bernoulli(k4, self._config.command_config.p_stand), jnp.zeros(3), new)

  def _steps_to_next_cmd(self, rng):
    if self._config.command_config.heading_mode:  # commands are owned by _update_command
      return jnp.asarray(2**30, jnp.int32)
    t = jax.random.exponential(rng) * self._config.command_config.mean_resample_s
    return jnp.round(t / self.dt).astype(jnp.int32)

  def _episode_info(self, rng: jax.Array) -> dict:
    """Everything that is drawn once per episode."""
    k = jax.random.split(rng, 6)
    lo, hi = self._config.latency_substeps
    gain, off = S.sample_foot_force_dr(k[0])
    pc = self._config.pert_config
    cmd = jax.random.uniform(k[1], (3,), minval=-self._cmd_a, maxval=self._cmd_a)
    cmd = jnp.where(jax.random.bernoulli(k[5], self._config.command_config.p_stand), jnp.zeros(3), cmd)
    return {
        "command": cmd,
        "steps_until_next_cmd": self._steps_to_next_cmd(k[2]),
        "latency": jax.random.randint(k[3], (), lo, hi + 1),
        "ff_gain": gain,
        "ff_offset": off,
        "last_act": jnp.zeros(12),
        "last_target": self.default_pose,
        "feet_air_time": jnp.zeros(4),
        "last_contact": jnp.zeros(4, dtype=bool),
        "swing_peak": jnp.zeros(4),
        "liftoff_z": jnp.zeros(4),  # world foot z at the last stance step
        "swing_rise": jnp.ones(4),  # max(foot z - liftoff z) over the current swing; 1 = no apex cost for the
        # spawn drop (liftoff_z is unknown until the first stance step)
        "swing_target": jnp.full(4, self._config.swing_apex_base),  # apex target fixed at liftoff
        "steps_until_next_pert": jnp.round(jax.random.uniform(k[4], minval=pc.kick_wait_times[0],
                                                              maxval=pc.kick_wait_times[1]) / self.dt).astype(jnp.int32),
        "steps_since_last_pert": jnp.zeros((), jnp.int32),
        "cmd_timer": jnp.zeros((), jnp.int32),  # heading mode: steps to the next resample (0 -> now)
        "cmd_v": jnp.zeros(2),
        "heading": jnp.zeros(()),
        "cmd_stand": jnp.zeros((), bool),
        "pert_steps": jnp.zeros((), jnp.int32),
        "pert_dir": jnp.zeros(3),
        "pert_duration_seconds": jnp.asarray(pc.kick_durations[1], jnp.float32),
        "pert_duration": jnp.zeros((), jnp.int32),
        "pert_mag": jnp.zeros(()),
        "payload": jax.random.uniform(jax.random.fold_in(rng, 7), minval=self._config.payload_kg[0], maxval=self._config.payload_kg[1])
        if not self._config.dr_link_mass else jnp.zeros(()),
    }

  # Reset / step
  def reset(self, rng: jax.Array) -> mjx_env.State:
    qvel = jnp.zeros(self._mjx_model.nv)
    rng, k1, k2, k3, k4 = jax.random.split(rng, 5)
    qpos, task_info = self._spawn(k1, k2)
    qvel = qvel.at[0:6].set(jax.random.uniform(k3, (6,), minval=-0.5, maxval=0.5))
    impl = self._config.get("impl", "jax")
    warp_kw = dict(naconmax=self._config.naconmax, njmax=self._config.njmax) if impl == "warp" else {}
    data = mjx_env.make_data(self._mj_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:], impl=impl, **warp_kw)
    data = mjx.forward(self._mjx_model, data)

    info = {"rng": rng, **self._episode_info(k4), **task_info}
    if self._config.history > 0:
      info["proprio_hist"] = jnp.zeros((self._config.history, O.PROPRIO_DIM))
      info["hist_fresh"] = jnp.asarray(True)
    metrics = {f"reward/{k}": jnp.zeros(()) for k in self.reward_names}
    metrics.update({k: jnp.zeros(()) for k in ("lin_vel_err", "ang_vel_err", "power", "speed", "slip", "reward_clipped",
                                               "diverged", "overspeed_frac", "overspeed_trip", "dq_calf_peak")})
    metrics.update({k: jnp.zeros(()) for k in (*self.extra_metric_names, *self.episode_metric_names)})
    obs = self._get_obs(data, info, jnp.zeros(4, dtype=bool))
    return mjx_env.State(data, obs, jnp.zeros(()), jnp.zeros(()), metrics, info)

  # Task hooks (no-ops for the flat task; overridden by envs.rough.RoughJoystick)
  extra_metric_names: tuple = ()  # per-step metrics (tools/train.py reports them as per-step means)
  # episode-sum metrics (0/1 events, e.g. which termination ended the episode): reported as Brax's episode sums
  episode_metric_names: tuple = ("term_flip", "term_low", "term_overspeed", "term_task", "term_unstable")

  def _spawn(self, k_xy, k_yaw):
    """Initial qpos (+ any task info): home keyframe, +-0.5 m, random yaw."""
    qpos = self.init_qpos.at[0:2].add(jax.random.uniform(k_xy, (2,), minval=-0.5, maxval=0.5))
    yaw = jax.random.uniform(k_yaw, (), minval=-jnp.pi, maxval=jnp.pi)
    return qpos.at[3:7].set(jnp.array([jnp.cos(yaw / 2), 0.0, 0.0, jnp.sin(yaw / 2)])), {}

  def _episode_start(self, data, info, new_ep):
    """Called at every step under Brax's wrappers; `new_ep` marks the first step of an episode."""
    return data, info

  def _task_terms(self, data, info, priv):
    """Extra (reward terms, termination) for the task."""
    return {}, jnp.asarray(False)

  def _post_step(self, data, info):
    return info

  def _update_command(self, data, info):
    """Called before physics every step. In heading mode, owns info["command"] (see command_config)."""
    cc = self._config.command_config
    if not cc.heading_mode:
      return info
    info["rng"], k1, k2, k3 = jax.random.split(info["rng"], 4)
    resample = info["cmd_timer"] <= 0
    v = jax.random.uniform(k1, (2,), minval=-self._cmd_a[:2], maxval=self._cmd_a[:2])
    stand = jax.random.bernoulli(k3, cc.p_stand)
    info["cmd_v"] = jnp.where(resample, jnp.where(stand, 0.0, v), info["cmd_v"])
    info["cmd_stand"] = jnp.where(resample, stand, info["cmd_stand"])
    info["heading"] = jnp.where(resample, jax.random.uniform(k2, (), minval=-jnp.pi, maxval=jnp.pi), info["heading"])
    info["cmd_timer"] = jnp.where(resample, jnp.round(cc.resample_s / self.dt).astype(jnp.int32), info["cmd_timer"]) - 1
    q = data.qpos[3:7]
    yaw = jnp.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    err = jnp.arctan2(jnp.sin(info["heading"] - yaw), jnp.cos(info["heading"] - yaw))
    wz = jnp.clip(cc.heading_stiffness * err, -self._cmd_a[2], self._cmd_a[2]) * ~info["cmd_stand"]
    info["command"] = jnp.concatenate([info["cmd_v"], wz[None]])
    return info

  def _actor_height_map(self, data, info, clean):
    """Height map the actor sees (None -> clean). The robot-side elevation map model lives here."""
    return None

  def _task_metrics(self, info):
    return {}

  def _physics(self, data, prev_target, target, latency):
    """n_substeps of sim; the first `latency` substeps still apply the previous target."""
    return self._physics_peak(data, prev_target, target, latency)[0]

  def _physics_peak(self, data, prev_target, target, latency):
    """`_physics`, also returning the per-joint peak |dq| over the substeps (the runtime checks speed every 2 ms)."""
    def body(carry, i):
      d, peak = carry
      ctrl = jnp.where(i < latency, prev_target, target)
      if self._config.motor_envelope:
        ctrl = self._envelope_ctrl(d, ctrl)
      d = mjx.step(self._mjx_model, d.replace(ctrl=ctrl))
      return (d, jnp.maximum(peak, jnp.abs(d.qvel[6:18]))), None
    peak0 = jnp.abs(data.qvel[6:18])
    return jax.lax.scan(body, (data, peak0), jnp.arange(self.n_substeps))[0]

  def _envelope_ctrl(self, d, ctrl):
    """Isaac Lab DCMotor envelope: clip the PD torque to [sat (-1 - dq/vmax), sat (1 - dq/vmax)] and rewrite ctrl to
    produce it. vmax is the URDF limit; Unitree publishes no curve, so its shape is assumed."""
    m = self._mjx_model
    q, dq = d.qpos[7:19], d.qvel[6:18]
    g, b = m.actuator_gainprm[:12, 0], m.actuator_biasprm[:12, :3]
    sat = m.actuator_forcerange[:12, 1]
    tau = g * ctrl + b[:, 0] + b[:, 1] * q + b[:, 2] * dq
    hi = jnp.minimum(sat * (1.0 - dq / self._vel_limits), sat)
    lo = jnp.maximum(sat * (-1.0 - dq / self._vel_limits), -sat)
    tau = jnp.clip(tau, lo, hi)
    return (tau - b[:, 0] - b[:, 1] * q - b[:, 2] * dq) / g

  def _swing_target(self, quat, cmd, foot_pos):
    """Apex target per foot (m above liftoff): base + the terrain rise in a 0.05-0.35 m window ahead of the foot along
    the commanded direction (heading if standing), capped. PGTT (arXiv 2510.18348) raises its apex by the local
    height spread the same way."""
    yaw = R.yaw_of(quat)
    v = cmd[:2]
    n = jnp.linalg.norm(v)
    dl = jnp.where(n > 0.1, v / jnp.maximum(n, 1e-6), jnp.array([1.0, 0.0]))  # heading frame
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    dw = jnp.array([c * dl[0] - s * dl[1], s * dl[0] + c * dl[1]])
    lat = jnp.array([-dw[1], dw[0]])
    ahead = jnp.array([0.05, 0.15, 0.25, 0.35])
    side = jnp.array([-0.04, 0.04])
    off = ahead[:, None, None] * dw + side[None, :, None] * lat  # (4, 2, 2)
    pts = foot_pos[:, None, None, :2] + off[None]  # (feet, 4, 2, 2)
    h = self.sens.terrain_height(pts.reshape(-1, 2)).reshape(4, -1)
    under = self.sens.terrain_height(foot_pos[:, :2])
    rise = jnp.clip(jnp.max(h, -1) - under, 0.0, self._config.swing_apex_max_rise)
    return self._config.swing_apex_base + rise

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    info = dict(state.info)
    # New episode? (EpisodeWrapper's counter is reset to 0 by the autoreset wrapper.)
    if "steps" in info:
      info["rng"], k = jax.random.split(info["rng"])
      fresh = self._episode_info(k)
      new_ep = info["steps"] == 0
      for key, v in fresh.items():
        info[key] = jnp.where(new_ep, v, info[key])
      data0, info = self._episode_start(state.data, info, new_ep)
      if self._config.history > 0:
        info["hist_fresh"] = new_ep
      state = state.replace(data=data0)
    state = state.replace(info=info)

    state = state.replace(info=self._update_command(state.data, dict(state.info)))
    if self._config.pert_config.enable:
      state = self._maybe_apply_perturbation(state)
    if not self._config.dr_link_mass:  # payload as a torso force (pushes rewrite xfrc_applied every step)
      base = state.data.xfrc_applied if self._config.pert_config.enable else jnp.zeros_like(state.data.xfrc_applied)
      xfrc = base.at[self.torso_body_id, 2].add(-state.info["payload"] * 9.81)
      state = state.replace(data=state.data.replace(xfrc_applied=xfrc))
    info = state.info

    action = jnp.clip(action, -1.0, 1.0)
    target = self.default_pose + action * self._config.action_scale
    data, dq_peak = self._physics_peak(state.data, info["last_target"], target, info["latency"])

    sens = self.sens
    imu = sens.imu(data)
    priv = sens.privileged(data)
    fn = sens.foot_normal_force(data)
    contact = fn > self._config.foot_contact_threshold
    contact_filt = contact | info["last_contact"]
    first_contact = (info["feet_air_time"] > 0.0) * contact_filt
    info["feet_air_time"] = info["feet_air_time"] + self.dt
    foot_h = priv["foot_pos_world"][:, 2] - sens.terrain_height(priv["foot_pos_world"][:, :2])
    info["swing_peak"] = jnp.maximum(info["swing_peak"], foot_h)
    foot_z = priv["foot_pos_world"][:, 2]
    info["swing_rise"] = jnp.maximum(info["swing_rise"], foot_z - info["liftoff_z"])

    gravity = S.projected_gravity(imu["quat"])
    done = (gravity[2] > 0.0) | (priv["base_height"] < self._config.min_base_height)
    done = done | jnp.any(jnp.isnan(data.qpos))
    # Diverged physics (finite but absurd states) ends the episode with 0 reward and a zero observation, so it can't
    # wreck the value targets or the observation normaliser.
    unstable = ~(jnp.all(jnp.isfinite(data.qpos)) & jnp.all(jnp.isfinite(data.qvel)))
    unstable = unstable | (jnp.max(jnp.abs(data.qvel)) > self._config.get("diverge_qvel", 100.0))
    done = done | unstable
    overspeed = jnp.any(dq_peak > self._config.overspeed_trip * self._vel_limits)
    if self._config.terminate_on_overspeed:
      done = done | overspeed
    task_terms, task_done = self._task_terms(data, info, priv)
    done = done | task_done
    flip, low = gravity[2] > 0.0, priv["base_height"] < self._config.min_base_height
    term_cause = {"term_flip": flip, "term_low": low & ~flip, "term_unstable": unstable,
                  "term_overspeed": overspeed & self._config.terminate_on_overspeed & ~flip & ~low,
                  "term_task": task_done & ~flip & ~low}

    q, dq, tau = data.qpos[7:19], data.qvel[6:18], data.actuator_force[:12]
    cmd = info["command"]
    v_head = R.heading_frame_xy(imu["quat"], priv["base_linvel_world"])
    w_world = R.world_angvel(imu["quat"], imu["gyro"])
    rc = self._config.reward_config
    terms = {
        "tracking_lin_vel": R.tracking_lin_vel(cmd, v_head, rc.tracking_sigma),
        "tracking_ang_vel": R.tracking_ang_vel(cmd, w_world[2], rc.tracking_sigma),
        "lin_vel_z": R.lin_vel_z(priv["base_linvel_world"]),
        "ang_vel_xy": R.ang_vel_xy(w_world),
        "orientation": R.orientation(gravity),
        "dof_pos_limits": R.dof_pos_limits(q, self.soft_lower, self.soft_upper),
        "dof_vel_limits": R.dof_vel_limits(dq, self._vel_limits),
        "dof_vel_over": R.dof_vel_over(dq_peak, self._vel_limits),
        "pose": R.pose(q, self.default_pose),
        "termination": R.termination(done),
        "stand_still": R.stand_still(cmd, q, self.default_pose),
        "torques": R.torques(tau),
        "action_rate": R.action_rate(action, info["last_act"]),
        "energy": R.energy(dq, tau),
        "feet_clearance": R.feet_clearance(priv["foot_linvel_world"], foot_h, rc.max_foot_height),
        "feet_height": R.feet_height(cmd, info["swing_peak"], first_contact, rc.max_foot_height),
        "feet_slip": R.feet_slip(cmd, priv["foot_linvel_world"], contact),
        "feet_air_time": R.feet_air_time(cmd, info["feet_air_time"], first_contact, rc.air_time_threshold),
        "feet_swing_apex": R.feet_swing_apex(cmd, info["swing_rise"], info["swing_target"], first_contact),
        **task_terms,
    }
    weighted = {k: v * rc.scales[k] for k, v in terms.items()}
    unclipped = [k for k in rc.unclipped.split(",") if k]
    raw = sum(v for k, v in weighted.items() if k not in unclipped)
    reward = jnp.clip(raw * self.dt, 0.0, 1e4) if rc.only_positive else raw * self.dt
    reward = reward + sum(weighted[k] for k in unclipped) * self.dt

    # bookkeeping
    info["last_act"] = action
    info["last_target"] = target
    info["steps_until_next_cmd"] = info["steps_until_next_cmd"] - 1
    info["rng"], k1, k2 = jax.random.split(info["rng"], 3)
    resample = info["steps_until_next_cmd"] <= 0
    info["command"] = jnp.where(resample, self.sample_command(k1, cmd), cmd)
    info["steps_until_next_cmd"] = jnp.where(resample, self._steps_to_next_cmd(k2), info["steps_until_next_cmd"])
    info["feet_air_time"] = info["feet_air_time"] * ~contact
    info["last_contact"] = contact
    info["swing_peak"] = info["swing_peak"] * ~contact
    # stance feet: liftoff height and the apex target for the next swing (terrain rise ahead, along the command)
    info["liftoff_z"] = jnp.where(contact, foot_z, info["liftoff_z"])
    info["swing_rise"] = info["swing_rise"] * ~contact
    info["swing_target"] = jnp.where(contact, self._swing_target(imu["quat"], cmd, priv["foot_pos_world"]),
                                     info["swing_target"])
    info = self._post_step(data, info)

    obs = self._get_obs(data, info, contact)
    # a diverged env must not poison the batch: NaN / huge reward -> broken value targets and gradients, NaN / huge obs
    # -> broken running normaliser (applies to both backends; pure-JAX runs essentially never trigger it)
    reward = jnp.where(jnp.isfinite(reward) & ~unstable, reward, 0.0)
    obs = jax.tree_util.tree_map(
        lambda x: jnp.where(unstable, 0.0, jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)), obs)

    metrics = dict(state.metrics)  # keep keys added by wrappers (e.g. brax EvalWrapper "reward")
    metrics.update({f"reward/{k}": v for k, v in weighted.items()})
    metrics["lin_vel_err"] = jnp.linalg.norm(cmd[:2] - v_head)
    metrics["ang_vel_err"] = jnp.abs(cmd[2] - w_world[2])
    metrics["power"] = R.energy(dq, tau)
    metrics["speed"] = jnp.linalg.norm(priv["base_linvel_world"][:2])
    metrics["reward_clipped"] = (raw < 0).astype(jnp.float32)  # steps where max(0, .) hides the penalties
    metrics["diverged"] = unstable.astype(jnp.float32)
    metrics["overspeed_frac"] = jnp.any(dq_peak > self._vel_limits).astype(jnp.float32)  # any joint over its limit
    metrics["overspeed_trip"] = overspeed.astype(jnp.float32)  # > overspeed_trip x limit (runtime instant trip)
    metrics["dq_calf_peak"] = jnp.max(dq_peak[2::3])
    metrics["slip"] = jnp.sum(jnp.linalg.norm(priv["foot_linvel_world"][:, :2], axis=-1) * contact)
    metrics.update(self._task_metrics(info))
    metrics.update({k: v.astype(jnp.float32) for k, v in term_cause.items()})
    return state.replace(data=data, obs=obs, reward=reward, done=done.astype(jnp.float32),
                         metrics=metrics, info=info)

  # Observations
  def _get_obs(self, data, info, contact) -> Dict[str, jax.Array]:
    info["rng"], k_ff, k_noise = jax.random.split(info["rng"], 3)
    fn = self.sens.foot_normal_force(data)
    raw = S.foot_force_raw(fn, k_ff, info["ff_gain"], info["ff_offset"])
    robot_contact = S.foot_contact_from_raw(raw)  # what the EDU foot pads would report
    ctx_clean = O.sensor_context(self.sens, data, info["command"], info["last_act"],
                                 foot_contact=contact.astype(jnp.float32))
    if "gait_phase" in info:  # gait clock (envs.rough `gait_clock`): the phase the next reward is evaluated at
      ctx_clean["gait_clock"] = jnp.concatenate([jnp.cos(info["gait_phase"]), jnp.sin(info["gait_phase"]),
                                                 info["gait_freq"][None]])
    hm = self._actor_height_map(data, info, ctx_clean["height_map"])
    ctx_actor = dict(ctx_clean, foot_contact=robot_contact, **({} if hm is None else {"height_map": hm}))
    if "hm_valid" in info:
      ctx_actor["height_map_valid"] = info["hm_valid"]
    state = O.build_obs(self.terms, self.actor_terms, ctx_actor, key=k_noise, noise_level=self._config.noise_level)
    if self._config.history > 0:  # previous proprio frames as the actor saw them (noisy), oldest first
      cur = state[:O.PROPRIO_DIM]
      hist = jnp.where(info["hist_fresh"], jnp.tile(cur, (self._config.history, 1)), info["proprio_hist"])
      state = jnp.concatenate([state, hist.ravel()])
      info["proprio_hist"] = jnp.concatenate([hist[1:], cur[None]])
      info["hist_fresh"] = jnp.asarray(False)

    critic = O.build_obs(self.terms, self.critic_terms, ctx_clean)
    pert = data.xfrc_applied[self.torso_body_id, :3] / (self.torso_mass * 9.81)
    privileged_state = jnp.concatenate([critic, info["feet_air_time"], info["last_contact"].astype(jnp.float32), pert])
    return {"state": state, "privileged_state": privileged_state}

  # Pushes (from Playground Go1)
  def _maybe_apply_perturbation(self, state: mjx_env.State) -> mjx_env.State:
    pc = self._config.pert_config

    def gen_dir(rng):
      a = jax.random.uniform(rng, minval=0.0, maxval=2 * jnp.pi)
      return jnp.array([jnp.cos(a), jnp.sin(a), 0.0])

    def apply_pert(state):
      info = dict(state.info)
      t = info["pert_steps"] * self.dt
      u_t = 0.5 * jnp.sin(jnp.pi * t / info["pert_duration_seconds"])
      force = u_t * self.torso_mass * info["pert_mag"] / info["pert_duration_seconds"]
      xfrc = jnp.zeros((self._mjx_model.nbody, 6)).at[self.torso_body_id, :3].set(force * info["pert_dir"])
      info["pert_steps"] = info["pert_steps"] + 1
      return state.replace(data=state.data.replace(xfrc_applied=xfrc), info=info)

    def wait(state):
      info = dict(state.info)
      info["rng"], k1, k2, k3, k4 = jax.random.split(info["rng"], 5)
      # a push just finished -> start a new waiting period
      finished = info["steps_since_last_pert"] >= info["steps_until_next_pert"]
      new_wait = jnp.round(jax.random.uniform(k4, minval=pc.kick_wait_times[0],
                                              maxval=pc.kick_wait_times[1]) / self.dt).astype(jnp.int32)
      info["steps_until_next_pert"] = jnp.where(finished, new_wait, info["steps_until_next_pert"])
      info["steps_since_last_pert"] = jnp.where(finished, 0, info["steps_since_last_pert"] + 1)
      # waiting period over -> arm the next push (applied from the next step on)
      start = info["steps_since_last_pert"] >= info["steps_until_next_pert"]
      dur_s = jax.random.uniform(k2, minval=pc.kick_durations[0], maxval=pc.kick_durations[1])
      info["pert_steps"] = jnp.where(start, 0, info["pert_steps"])
      info["pert_dir"] = jnp.where(start, gen_dir(k1), info["pert_dir"])
      info["pert_duration_seconds"] = jnp.where(start, dur_s, info["pert_duration_seconds"])
      info["pert_duration"] = jnp.where(start, jnp.round(dur_s / self.dt).astype(jnp.int32), info["pert_duration"])
      info["pert_mag"] = jnp.where(start, jax.random.uniform(k3, minval=pc.velocity_kick[0],
                                                              maxval=pc.velocity_kick[1]), info["pert_mag"])
      xfrc = jnp.zeros((self._mjx_model.nbody, 6))
      return state.replace(data=state.data.replace(xfrc_applied=xfrc), info=info)

    in_pert = (state.info["steps_since_last_pert"] >= state.info["steps_until_next_pert"]) & \
              (state.info["pert_steps"] < state.info["pert_duration"])
    return jax.lax.cond(in_pert, apply_pert, wait, state)
