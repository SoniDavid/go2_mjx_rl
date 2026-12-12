"""Go2 joystick on rough terrain: ANYmal's extended terrain grid + `terrain_levels_vel` curriculum, in MJX.

Differences from the flat task, through the hooks in `joystick.Joystick`:
  * each env keeps its terrain column (type) and moves between rows (levels); the curriculum runs at episode start
    and teleports the robot, since Brax's autoreset only restores the cached first state;
  * knee contact is penalised and base contact terminates, both from proxy spheres (`terrain.BODY_PROXIES`);
  * heading commands, ANYmal's `stuck` penalty, and termination when leaving the map;
  * an actor that sees `terrain` gets the noisy robot-side map (`sensors.ElevationNoiseCfg`); the critic gets it clean.
"""

import jax
import jax.numpy as jnp
from ml_collections import config_dict

from .. import go2_constants as c
from .. import sensors as S
from .. import obs as O
from . import rewards as R
from .base import groups_from_str
from .joystick import Joystick, default_config

from ..terrain import BODY_PROXIES

CONTACT_TOL = 0.005  # m: a proxy sphere whose bottom is this close to (or below) the terrain is "in contact"
FOOT_RADIUS = 0.022  # m, menagerie / Unitree foot sphere
# riser bins (m) of the training-time ascent metric
ASC_BINS = ((0.0, 0.07), (0.07, 0.10), (0.10, 0.13), (0.13, 0.16), (0.16, 0.20), (0.20, 1.0))
ASC_BIN_NAMES = ("lt7", "7_10", "10_13", "13_16", "16_20", "ge20")
STUMBLE_REACH, STUMBLE_RISE = 0.04, 0.02  # m: feet_stumble = a face >= 2 cm above the sole within 4 cm


# Reward sets: "go1" is Playground's flat shaping (does not learn rough terrain); "anymal" is ANYmal-D's rough set
# plus our motor-limit terms (dof_pos_limits, torques, action_rate, feet_slip).
REWARD_SETS = {
    "go1": {},
    "anymal": {
        "reward_config.scales.tracking_lin_vel": 1.2,
        "reward_config.scales.tracking_ang_vel": 0.8,
        "reward_config.scales.lin_vel_z": -2.0,
        "reward_config.scales.ang_vel_xy": -0.05,
        "reward_config.scales.orientation": -0.005,
        "reward_config.scales.pose": 0.0,
        "reward_config.scales.termination": 0.0,
        "reward_config.scales.stand_still": 0.0,
        "reward_config.scales.energy": 0.0,
        "reward_config.scales.feet_clearance": 0.0,
        "reward_config.scales.feet_height": 0.0,
        "reward_config.scales.feet_air_time": 0.125,
        "reward_config.air_time_threshold": 0.5,
        "reward_config.only_positive": False,
    },
    # PGTT's Go2 set (arXiv 2510.18348): phase-guided foot height and swing-contact terms, reward clipped at >= 0.
    # Their pose cost is not ported; dof_pos_limits is kept for the real motors.
    "pgtt": {
        "reward_config.scales.tracking_lin_vel": 1.0,
        "reward_config.scales.tracking_ang_vel": 0.5,
        "reward_config.scales.lin_vel_z": -2.0,
        "reward_config.scales.ang_vel_xy": -0.05,
        "reward_config.scales.orientation": 0.0,
        "reward_config.scales.pose": 0.0,
        "reward_config.scales.termination": -1.0,
        "reward_config.scales.stand_still": 0.0,
        "reward_config.scales.torques": -2e-6,
        "reward_config.scales.action_rate": -0.001,
        "reward_config.scales.energy": 0.0,
        "reward_config.scales.feet_clearance": 0.0,
        "reward_config.scales.feet_height": 0.0,
        "reward_config.scales.feet_slip": 0.0,
        "reward_config.scales.feet_air_time": 0.0,
        "reward_config.scales.feet_swing_apex": 0.0,
        "reward_config.scales.undesired_contacts": 0.0,
        "reward_config.scales.stuck": 0.0,
        "reward_config.scales.feet_stumble": 0.0,
        "reward_config.scales.feet_phase": 1.0,
        "reward_config.scales.gait_contact": -0.25,
        "reward_config.only_positive": True,
    },
}


# Building-stair recipe, from scratch. `tools/train.py --recipe stairs_real` also sets the reward set and actor groups.
RECIPES = {
    "stairs_real": {
        "impl": "warp",  # MuJoCo Warp: box stairs + leg shapes at ~68k steps/s on the 3070 (pure JAX: ~5x slower)
        "warp_graph_mode": "NONE",
        "dr_link_mass": False,  # batched body_mass diverges under MuJoCo Warp; payload becomes a torso force  # the default per-call CUDA graphs ran the 8 GB GPU out of memory under Brax
        "terrain_set": "stairs_real", "terrain_res": 0.05,  # hfield only for smooth kinds now
        "terrain_box_kinds": "stairs_up_real,stairs_down_real,curbs_real,pit,rails,gaps,discrete_obstacles",
        "full_collision": True,
        "joint_damping": 0.1, "dr_joint_damping": [0.0, 0.5],  # Unitree's nominal damping + DR (as the _ud runs)
        "motor_envelope": True,
        "history": 5,
        "map_mask": True, "occlusion_prob": 0.5, "map_delay_updates": 1,
        "reward_config.scales.dof_vel_limits": -1.0,
        "reward_config.scales.feet_stumble": -0.25,
        "reward_config.scales.feet_swing_apex": -0.5,
    },
    # Blind track for the first robot day (lab A4000, pure-JAX MJX: its driver can't run MuJoCo Warp). The recipe's
    # history / envelope / swing apex / damping DR on the same terrain mix, as a 2 cm hfield (no boxes, knees only).
    "blind_real": {
        "terrain_set": "stairs_real", "terrain_res": 0.02,
        "joint_damping": 0.1, "dr_joint_damping": [0.0, 0.5],
        "motor_envelope": True,
        "history": 5,
        "reward_config.scales.dof_vel_limits": -1.0,
        "reward_config.scales.feet_stumble": -0.25,
        "reward_config.scales.feet_swing_apex": -0.5,
    },
    # Stair teacher: clean actor map, ascent-heavy terrain, promotion after 1.2 m (2-3 steps), per-kind levels logged.
    "stairs_teach": {
        "terrain_set": "stairs_teach", "terrain_res": 0.02,
        "joint_damping": 0.1, "dr_joint_damping": [0.0, 0.5],
        "motor_envelope": True,
        "history": 5,
        "clean_actor_map": True,
        "curriculum.promote_dist": 1.2,
        "log_kinds": "stairs_down_real,stairs_up_real,curbs_real",
        "reward_config.scales.dof_vel_limits": -1.0,
        "reward_config.scales.feet_stumble": -0.25,
        "reward_config.scales.feet_swing_apex": -0.5,
    },
}
# The same, with PGTT's termination: only flipping over ends an episode (no base-contact / low-base termination).
RECIPES["stairs_teach_noterm"] = {**RECIPES["stairs_teach"], "terminate_on_base_contact": False, "min_base_height": -1.0}
# Stair teacher + PGTT's gait clock (actor group "gait") and phase-guided foot-height reward, replacing our apex and
# air-time terms.
RECIPES["stairs_phase"] = {**RECIPES["stairs_teach"], "gait_clock": True,
                           "reward_config.scales.feet_phase": 1.0, "reward_config.scales.gait_contact": -0.25,
                           "reward_config.scales.feet_swing_apex": 0.0, "reward_config.scales.feet_air_time": 0.0}
# step 2: PGTT's whole reward set ("pgtt": few small penalties, reward clipped >= 0) on the teacher, + the speed cost.
RECIPES["stairs_pgtt"] = {k: v for k, v in RECIPES["stairs_teach"].items() if not k.startswith("reward_config.")}
RECIPES["stairs_pgtt"].update({"gait_clock": True, "reward_config.scales.dof_vel_limits": -1.0})
# step 3: + PGTT's termination (flip only)
RECIPES["stairs_pgtt_noterm"] = {**RECIPES["stairs_pgtt"], "terminate_on_base_contact": False, "min_base_height": -1.0}
# Calf-speed limit: an unclipped penalty on the substep peak joint speed; velterm also ends the episode at the
# runtime's 1.3x trip.
RECIPES["stairs_pgtt_vel"] = {**RECIPES["stairs_pgtt_noterm"], "reward_config.scales.dof_vel_over": -0.1,
                              "reward_config.unclipped": "dof_vel_over"}
RECIPES["stairs_pgtt_velterm"] = {**RECIPES["stairs_pgtt_vel"], "terminate_on_overspeed": True}
# PGTT-style stages: tiles drawn at random with risers 3 cm .. <H> cm (h = 3 + 17 d cm), each stage warm-started from
# the previous one with `tools/train.py --init_from`.
STAGE_MAX_CM = (3, 7, 10, 13, 17, 20)  # 3 = PGTT's first stage (d range 0..0: 3 cm risers), trained from scratch
for _h in STAGE_MAX_CM:
  RECIPES[f"stairs_stage{_h}"] = {**RECIPES["stairs_pgtt_velterm"], "terrain_curriculum": False,
                                  "terrain_stage": f"0,{(_h - 3) / 17:.4f}"}
# Ascent base recipe: risers 3 -> 23 cm over 10 rows, ascent tiles promote on height gained, DC motor envelope,
# pgtt rewards with the gait clock. The recipe factors below are switched on top of it.
RECIPES["asc_base"] = {**RECIPES["stairs_pgtt_vel"], "terrain_curriculum": True, "terrain_stage": "0,1.1765",
                       "curriculum.promote_rise_steps": 2.0, "curriculum.max_init_level": 5}
# ALL-ON = BASE + A (terrain-relative per-foot gait reference) + B (height-gain reward, unclipped) + C (aimed
# commands on ascent tiles, p 0.8); D (gamma 0.99, unroll 32) goes in --ppo_overrides.
RECIPES["asc_allon"] = {**RECIPES["asc_base"], "gait.ref": "terrain", "reward_config.scales.ascent_progress": 5.0,
                        "reward_config.unclipped": "dof_vel_over,ascent_progress", "cmd_aim_p": 0.8}
RECIPE_ACTOR_GROUPS = {"stairs_real": "proprio,terrain,terrain_mask", "blind_real": "proprio",
                       "stairs_teach": "proprio,terrain", "stairs_teach_noterm": "proprio,terrain",
                       "stairs_phase": "proprio,terrain,gait", "stairs_pgtt": "proprio,terrain,gait",
                       "stairs_pgtt_noterm": "proprio,terrain,gait", "stairs_pgtt_vel": "proprio,terrain,gait",
                       "stairs_pgtt_velterm": "proprio,terrain,gait",
                       **{f"stairs_stage{h}": "proprio,terrain,gait" for h in STAGE_MAX_CM},
                       "asc_base": "proprio,terrain,gait", "asc_allon": "proprio,terrain,gait"}
RECIPE_REWARD_SET = {"stairs_real": "anymal", "blind_real": "anymal", "stairs_teach": "anymal", "stairs_teach_noterm": "anymal",
                     "stairs_phase": "anymal", "stairs_pgtt": "pgtt", "stairs_pgtt_noterm": "pgtt",
                     "stairs_pgtt_vel": "pgtt", "stairs_pgtt_velterm": "pgtt",
                     **{f"stairs_stage{h}": "pgtt" for h in STAGE_MAX_CM}, "asc_base": "pgtt", "asc_allon": "pgtt"}

# PGTT gait (robots/gait.py): trot, phase offsets FR 0, FL pi, RR pi, RL 0 -> sim leg order FL, FR, RL, RR
GAIT_PHASE0 = (jnp.pi, 0.0, 0.0, jnp.pi)
GAIT_P_STANCE = 0.5  # phase / 2 pi < 0.5: stance


def gait_ref_z(phase, apex_z, stance_z):
  """PGTT `gait.get_z`: reference foot z (base frame). Stance for phase <= pi; cubic Hermite (zero end slopes) up to
  `apex_z` at 1.5 pi and back down to `stance_z` at 2 pi."""
  t_stance = 2 * jnp.pi * GAIT_P_STANCE
  t_swing = 2 * jnp.pi * (1 - GAIT_P_STANCE) / 2
  t_peak = 2 * jnp.pi * (1 + GAIT_P_STANCE) / 2

  def herm(t, p0, p1):  # m0 = m1 = 0
    return (2 * t**3 - 3 * t**2 + 1) * p0 + (-2 * t**3 + 3 * t**2) * p1

  up = herm((phase - t_stance) / t_swing, stance_z, apex_z)
  down = herm((phase - t_peak) / t_swing, apex_z, stance_z)
  return jnp.where(phase <= t_stance, stance_z, jnp.where(phase <= t_peak, up, down))


def rough_config() -> config_dict.ConfigDict:
  cfg = default_config()
  with cfg.unlocked():
    cfg.reward_config.scales.orientation = -1.0  # -5 would cost 0.69/s standing on a 0.4 slope
    cfg.reward_config.scales.undesired_contacts = -1.0
    cfg.reward_config.scales.stuck = -0.5
    cfg.reward_config.scales.feet_stumble = 0.0  # off by default; feet jammed against a step face (see _feet_stumble)
    cfg.command_config.heading_mode = True  # ANYmal: 100 % heading envs, 10 s resample, 2 % standing
    cfg.command_config.p_stand = 0.02
    cfg.body_collisions = True  # thigh/calf/base proxies collide with the terrain (False -> feet only)
    # validity mask for the actor (group "terrain_mask"); cells hidden from the chin LiDAR become holes with
    # `occlusion_prob`, and the map lags one update
    cfg.map_mask = False
    cfg.occlusion_prob = 0.5
    cfg.map_delay_updates = 0
    cfg.clean_actor_map = False  # teacher: the actor gets the clean height map (no noise, holes, offset or 10 Hz hold)
    # actor-map errors when clean_actor_map is False: per-episode z offset, a clipped z random walk, and the refresh
    # period in policy steps (5 = 10 Hz hold, 1 = re-cropped every step like the deploy runtime)
    cfg.map_offset_dr = 0.03
    cfg.map_z_drift_std = 0.0
    cfg.map_z_drift_clip = 0.04
    cfg.map_hold_steps = 5
    # base contact ends the episode (ANYmal). It is measured against the terrain under the base, so on a riser the
    # base "touches" the upper step before the body has climbed; PGTT terminates only when the robot flips over.
    cfg.terminate_on_base_contact = True
    # PGTT gait clock (arXiv 2510.18348): per-episode gait freq ~ U(freq), trot phases; the actor sees it through the
    # "gait" obs group; rewards feet_phase (exp tracking of a terrain-adaptive foot-height spline) and gait_contact.
    cfg.gait_clock = False
    cfg.gait = config_dict.create(
        freq=[1.0, 3.0],  # Hz, PGTT gait_freq_override (training)
        deploy_freq=2.0,  # Hz, PGTT deploy default
        stance_z=-0.3,  # m, foot z in the base frame during stance (PGTT base_feet_distance)
        swing_z=-0.2,  # m, apex on flat ground (PGTT swing_height); + the terrain spread in the leg's quadrant
        sigma=0.05,  # PGTT phase_sigma: exp(-sum_feet (z - z_ref)^2 / sigma)
    )
    cfg.reward_config.scales.feet_phase = 0.0
    cfg.reward_config.scales.gait_contact = 0.0
    # ascent recipe factors, all off by default
    # B: reward on the new episode-maximum height gained on ascent tiles (m/s; add it to `unclipped`)
    cfg.reward_config.scales.ascent_progress = 0.0
    cfg.gait.ref = "quadrant"  # factor A: "terrain" = per-foot reference relative to liftoff, apex = swing_target
    cfg.cmd_aim_p = 0.0  # factor C: P(a resampled command on an ascent tile is aimed out of the pit, forward)
    cfg.log_kinds = ""  # comma list of terrain kinds whose curriculum level is logged (level_<kind> / frac_<kind>)
    cfg.curriculum = config_dict.create(
        promote_dist=-1.0,  # m of displacement to promote; <= 0 -> half a tile (ANYmal terrain_levels_vel)
        promote_rise_steps=0.0,  # > 0: ascent tiles promote on height gained (>= this many risers), demote < 1 riser
        max_init_level=4,  # initial rows drawn from 0..4 (ANYmal: max_init_terrain_level=5 of 10)
        spawn_jitter=0.25,  # m, stays on the >= 0.6 m flat platform
        spawn_height=0.33,  # m above the platform for the base origin
        stuck_cmd=0.2, stuck_speed=0.05, stuck_time=0.3,
        map_margin=1.0,
    )
  return cfg


class RoughJoystick(Joystick):

  extra_metric_names = ("terrain_level",)

  def __init__(self, task="train", config=None, config_overrides=None):
    super().__init__(task, config if config is not None else rough_config(), config_overrides)
    g = self.grid
    assert g is not None, "RoughJoystick needs a terrain-grid scene"
    self.origins = jnp.asarray(g.origins, jnp.float32)
    self.rows, self.cols = g.cfg.rows, g.cfg.cols
    self.tile = g.cfg.tile
    self.curriculum = g.cfg.curriculum
    pd = float(self._config.curriculum.get("promote_dist", -1.0))
    self._promote_dist = pd if pd > 0 else self.tile / 2
    self._kind_index = jnp.asarray(g.kind_index, jnp.int32)
    # per-kind level metrics: level_<k> = level on tiles of kind k (else 0), frac_<k> = 1 on those tiles; the mean
    # level of kind k is level_<k> / frac_<k>. Kinds absent from this grid's set never match.
    self._log_kinds = tuple(k.strip() for k in str(self._config.get("log_kinds", "")).split(",") if k.strip())
    self._log_kind_idx = tuple(g.kind_names.index(k) if k in g.kind_names else -1 for k in self._log_kinds)
    self.extra_metric_names = ("terrain_level", *(f"{p}_{k}" for k in self._log_kinds for p in ("level", "frac")),
                               "asc_fwd")
    # ascent tiles (the pit `stairs_down_real`; kind names are inside out) and their riser (subterrains._pyramid:
    # lerp(0.03, 0.20, d), extended linearly past d = 1 by terrain_stage)
    asc = g.kind_names.index("stairs_down_real") if "stairs_down_real" in g.kind_names else -1
    self._tile_is_asc = jnp.asarray(g.kind_index == asc)
    self._tile_riser = jnp.asarray(0.03 + 0.17 * g.difficulty, jnp.float32)
    self.episode_metric_names = (*Joystick.episode_metric_names,
                                 *(f"asc_{w}_{b}" for b in ASC_BIN_NAMES for w in ("n", "ok")))
    self.half_map = jnp.array(g.size) / 2
    m = self.mj_model
    self._proxy_ids = jnp.array([m.geom(n).id for n, *_ in BODY_PROXIES])
    self._proxy_r = jnp.array([r for _, _, r, _ in BODY_PROXIES])
    self._proxy_is_base = jnp.array([n.startswith("base") for n, *_ in BODY_PROXIES])
    self._actor_terrain = "terrain" in groups_from_str(self._config.actor_groups)
    self._map_mask = bool(self._config.map_mask)
    if self._map_mask:
      assert self._actor_terrain and "terrain_mask" in groups_from_str(self._config.actor_groups)
    c = self._config
    self._elev = S.ElevationNoiseCfg(offset_dr=float(c.get("map_offset_dr", 0.03)),
                                     update_period_steps=int(c.get("map_hold_steps", 5)))
    self._z_drift_std = float(c.get("map_z_drift_std", 0.0))
    self._z_drift_clip = float(c.get("map_z_drift_clip", 0.04))
    self._episode_s = self._config.episode_length * self.dt
    self._gait = bool(self._config.get("gait_clock", False))
    if self._gait:
      self.critic_terms = self.critic_terms + O.GROUPS["gait"]
      # PGTT quadrant scan (11 x 9 at 0.1 m, centre row/col excluded): per leg, x in +-[0.1, 0.5], y in +-[0.1, 0.4]
      xs, ys = jnp.arange(1, 6) * 0.1, jnp.arange(1, 5) * 0.1
      q = jnp.stack(jnp.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2)  # (20, 2), +x +y
      sgn = jnp.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], jnp.float32)  # FL, FR, RL, RR
      self._gait_quad = q[None] * sgn[:, None]  # (4, 20, 2) base-yaw frame

  # --- placement -----------------------------------------------------------------------------
  def _place(self, level, col, key):
    k1, k2 = jax.random.split(key)
    cc = self._config.curriculum
    o = self.origins[level, col]
    xy = o[:2] + jax.random.uniform(k1, (2,), minval=-cc.spawn_jitter, maxval=cc.spawn_jitter)
    yaw = jax.random.uniform(k2, (), minval=-jnp.pi, maxval=jnp.pi)
    quat = jnp.array([jnp.cos(yaw / 2), 0.0, 0.0, jnp.sin(yaw / 2)])
    return jnp.concatenate([xy, o[2:3] + cc.spawn_height, quat, self.default_pose])

  def _spawn(self, k_xy, k_yaw):
    k_lvl, k_col, k_place = jax.random.split(k_xy, 3)
    n_hm = int(self.sens.grid.shape[0] * self.sens.grid.shape[1])
    hi = self._config.curriculum.max_init_level + 1 if self.curriculum else self.rows
    level = jax.random.randint(k_lvl, (), 0, hi)
    col = jax.random.randint(k_col, (), 0, self.cols)
    qpos = self._place(level, col, k_place)
    return qpos, {
        "terrain_level": level, "terrain_col": col, "spawn_xy": qpos[:2], "last_xy": qpos[:2],
        "spawn_gz": self.origins[level, col, 2], "max_rise": jnp.zeros(()), "asc_inc": jnp.zeros(()),
        "asc_ok_now": jnp.asarray(False), "asc_fwd_now": jnp.asarray(False),
        "ep_len": jnp.zeros((), jnp.int32), "ep_cmd_path": jnp.zeros(()), "stuck_time": jnp.zeros(()),
        "hm_offset": jnp.zeros(()), "hm_drift": jnp.zeros(()), "hm_held": jnp.zeros(int(self.sens.grid.shape[0] * self.sens.grid.shape[1])),
        "hm_step": jnp.zeros((), jnp.int32),
        **({"gait_phase": jnp.asarray(GAIT_PHASE0, jnp.float32),
            "gait_freq": jax.random.uniform(jax.random.fold_in(k_place, 1), (), minval=self._config.gait.freq[0], maxval=self._config.gait.freq[1])}
           if self._gait else {}),
        **({"hm_valid": jnp.ones(n_hm), "hm_pending": jnp.zeros(n_hm), "hm_pending_valid": jnp.ones(n_hm),
            "hm_occlude": jnp.asarray(False)} if self._map_mask else {}),
    }

  # --- curriculum + teleport -----------------------------------------------------------------
  def curriculum_update(self, level, dist, cmd_path, key, col=None, max_rise=None):
    """ANYmal terrain_levels_vel on one env; returns the new level. `cmd_path` is the commanded path length.
    With `promote_rise_steps` > 0, ascent tiles promote on risers climbed instead and demote below one."""
    up = dist > self._promote_dist
    down = (dist < cmd_path * 0.5) & ~up
    n_rise = float(self._config.curriculum.get("promote_rise_steps", 0.0))
    if n_rise > 0 and col is not None:
      riser = self._tile_riser[level, col]
      on_asc = self._tile_is_asc[level, col]
      up = jnp.where(on_asc, max_rise >= n_rise * riser, up)
      down = jnp.where(on_asc, (max_rise < riser) & ~up, down)
    new = level + up.astype(jnp.int32) - down.astype(jnp.int32)
    return jnp.where(new >= self.rows, jax.random.randint(key, (), 0, self.rows), jnp.maximum(new, 0))

  def _episode_start(self, data, info, new_ep):
    info["rng"], k_lvl, k_place, k_col, k_off = jax.random.split(info["rng"], 5)
    restart = new_ep & (info["ep_len"] > 0)  # the very first step after reset() already sits on its tile
    dist = jnp.linalg.norm(info["last_xy"] - info["spawn_xy"])
    if self.curriculum:
      level = self.curriculum_update(info["terrain_level"], dist, info["ep_cmd_path"], k_lvl,
                                     info["terrain_col"], info["max_rise"])
      col = info["terrain_col"]
    else:  # frozen eval world: a fresh random tile each episode
      level = jax.random.randint(k_lvl, (), 0, self.rows)
      col = jax.random.randint(k_col, (), 0, self.cols)
    qpos = self._place(level, col, k_place)
    data = data.replace(qpos=jnp.where(restart, qpos, data.qpos),
                        qvel=jnp.where(restart, jnp.zeros_like(data.qvel), data.qvel))
    if self._config.get("impl", "jax") == "warp":  # the solver warm start / accelerations still belong to the old
      # (often fallen or exploding) state; MuJoCo Warp diverged from it a few steps after the teleport
      data = data.replace(qacc_warmstart=jnp.where(restart, jnp.zeros_like(data.qacc_warmstart), data.qacc_warmstart),
                          qacc=jnp.where(restart, jnp.zeros_like(data.qacc), data.qacc),
                          ctrl=jnp.where(restart, qpos[7:], data.ctrl))
    off = jax.random.uniform(k_off, (), minval=-self._elev.offset_dr, maxval=self._elev.offset_dr)
    info["terrain_level"] = jnp.where(restart, level, info["terrain_level"])
    info["terrain_col"] = jnp.where(restart, col, info["terrain_col"])
    info["spawn_xy"] = jnp.where(restart, qpos[:2], info["spawn_xy"])
    info["last_xy"] = jnp.where(restart, qpos[:2], info["last_xy"])
    info["spawn_gz"] = jnp.where(restart, self.origins[level, col, 2], info["spawn_gz"])
    for k in ("max_rise", "asc_inc"):
      info[k] = jnp.where(new_ep, jnp.zeros_like(info[k]), info[k])
    for k in ("ep_len", "ep_cmd_path", "stuck_time", "hm_step"):
      info[k] = jnp.where(new_ep, jnp.zeros_like(info[k]), info[k])
    info["hm_offset"] = jnp.where(new_ep, off, info["hm_offset"])
    info["hm_drift"] = jnp.where(new_ep, 0.0, info["hm_drift"])
    if self._gait:
      info["rng"], k_f = jax.random.split(info["rng"])
      f = jax.random.uniform(k_f, (), minval=self._config.gait.freq[0], maxval=self._config.gait.freq[1])
      info["gait_freq"] = jnp.where(new_ep, f, info["gait_freq"])
      info["gait_phase"] = jnp.where(new_ep, jnp.asarray(GAIT_PHASE0, jnp.float32), info["gait_phase"])
    if self._map_mask:
      info["rng"], k_occ = jax.random.split(info["rng"])
      occ = jax.random.bernoulli(k_occ, self._config.occlusion_prob)
      info["hm_occlude"] = jnp.where(new_ep, occ, info["hm_occlude"])
    return data, info

  # --- rewards / termination -----------------------------------------------------------------
  def _task_terms(self, data, info, priv):
    cc = self._config.curriculum
    p = data.geom_xpos[self._proxy_ids]
    touching = p[:, 2] - self._proxy_r < self.sens.terrain_height(p[:, :2]) + CONTACT_TOL
    undesired = jnp.sum(touching & ~self._proxy_is_base).astype(jnp.float32)
    base_contact = jnp.any(touching & self._proxy_is_base)
    cmd_n = jnp.linalg.norm(info["command"][:2])
    speed = jnp.linalg.norm(priv["base_linvel_world"][:2])
    slow = (cmd_n >= cc.stuck_cmd) & (speed <= cc.stuck_speed)
    info["stuck_time"] = jnp.where(slow, info["stuck_time"] + self.dt, 0.0)
    out = jnp.any(jnp.abs(data.qpos[:2]) > self.half_map - cc.map_margin)
    terms = {"undesired_contacts": undesired, "stuck": (info["stuck_time"] >= cc.stuck_time).astype(jnp.float32),
             "feet_stumble": self._feet_stumble(priv["foot_pos_world"])}
    if self._gait:
      terms.update(self._gait_terms(data, info))
    terms["ascent_progress"] = self._ascent_terms(data, info, priv)
    if not self._config.get("terminate_on_base_contact", True):  # PGTT-style: only flipping over (and NaN) ends it
      base_contact = jnp.zeros((), bool)
    return terms, base_contact | out

  def _gait_terms(self, data, info):
    """PGTT `feet_phase` and `contact` (sign flipped: gait_contact counts feet in contact during their swing phase)."""
    g = self._config.gait
    base, quat = data.qpos[:3], data.qpos[3:7]
    rot = R.quat_to_mat(quat)
    priv = self.sens.privileged(data)
    foot_z = ((priv["foot_pos_world"] - base) @ rot)[:, 2]  # base frame (PGTT: framepos relative to the imu site)
    yaw = R.yaw_of(quat)
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    pts = self._gait_quad
    wxy = base[:2] + jnp.stack([c * pts[..., 0] - s * pts[..., 1], s * pts[..., 0] + c * pts[..., 1]], -1)
    h = self.sens.terrain_height(wxy.reshape(-1, 2)).reshape(4, -1)
    spread = jnp.max(h, -1) - jnp.min(h, -1)  # PGTT H_max - H_min per quadrant
    if g.get("ref", "quadrant") == "terrain":  # factor A: per foot, relative to liftoff; apex = terrain-ahead target
      foot_zw = priv["foot_pos_world"][:, 2]
      err = (foot_zw - info["liftoff_z"]) - gait_ref_z(info["gait_phase"], info["swing_target"], jnp.zeros(4))
    else:
      z_ref = gait_ref_z(info["gait_phase"], spread + g.swing_z, g.stance_z)
      err = foot_z - z_ref
    feet_phase = jnp.exp(-jnp.sum(jnp.square(err)) / g.sigma)
    swing = info["gait_phase"] / (2 * jnp.pi) >= GAIT_P_STANCE
    contact = self.sens.foot_normal_force(data) > self._config.foot_contact_threshold
    return {"feet_phase": feet_phase, "gait_contact": jnp.sum(swing & contact).astype(jnp.float32)}

  def _ascent_terms(self, data, info, priv):
    """Ascent bookkeeping on pit tiles: new episode-maximum height over the spawn ground (info max_rise / asc_inc),
    the step it first reaches 2 risers (asc_ok_now), forward ascent of a >= 12 cm riser (asc_fwd_now). Returns the
    factor-B reward: the height gained this step as a rate (m/s), only on ascent tiles."""
    lvl, col = info["terrain_level"], info["terrain_col"]
    on = self._tile_is_asc[lvl, col]
    riser = self._tile_riser[lvl, col]
    rise = self.sens.terrain_height(data.qpos[:2][None])[0] - info["spawn_gz"]
    prev = info["max_rise"]
    new = jnp.maximum(prev, rise)
    inc = jnp.where(on, new - prev, 0.0)
    info["max_rise"] = new
    info["asc_inc"] = inc
    info["asc_ok_now"] = on & (prev < 2 * riser) & (new >= 2 * riser)
    rel = data.qpos[:2] - self.origins[lvl, col, :2]
    out = jnp.where(jnp.abs(rel[0]) >= jnp.abs(rel[1]), jnp.array([jnp.sign(rel[0]), 0.0]), jnp.array([0.0, jnp.sign(rel[1])]))
    yaw = R.yaw_of(data.qpos[3:7])
    aligned = jnp.cos(yaw) * out[0] + jnp.sin(yaw) * out[1] > 0.7
    outward = jnp.dot(priv["base_linvel_world"][:2], out) > 0.1
    info["asc_fwd_now"] = on & (riser >= 0.12) & aligned & outward
    return inc / self.dt

  def _update_command(self, data, info):
    """Heading-mode commands; factor C (cmd_aim_p > 0): on ascent tiles a resampled command is, with that
    probability, a forward one (vx U(0.3, 1.0), vy U(-0.2, 0.2)) toward the pit face nearest the current yaw."""
    p_aim = float(self._config.get("cmd_aim_p", 0.0))
    resample = info["cmd_timer"] <= 0
    info = super()._update_command(data, info)
    if p_aim <= 0:
      return info
    info["rng"], k1, k2 = jax.random.split(info["rng"], 3)
    on = self._tile_is_asc[info["terrain_level"], info["terrain_col"]]
    aim = resample & on & jax.random.bernoulli(k1, p_aim)
    v = jax.random.uniform(k2, (2,), minval=jnp.array([0.3, -0.2]), maxval=jnp.array([1.0, 0.2]))
    yaw = R.yaw_of(data.qpos[3:7])
    face = jnp.round(yaw / (jnp.pi / 2)) * (jnp.pi / 2)
    info["cmd_v"] = jnp.where(aim, v, info["cmd_v"])
    info["cmd_stand"] = info["cmd_stand"] & ~aim
    info["heading"] = jnp.where(aim, face, info["heading"])
    cc = self._config.command_config
    err = jnp.arctan2(jnp.sin(info["heading"] - yaw), jnp.cos(info["heading"] - yaw))
    wz = jnp.clip(cc.heading_stiffness * err, -self._cmd_a[2], self._cmd_a[2]) * ~info["cmd_stand"]
    info["command"] = jnp.concatenate([info["cmd_v"], wz[None]])
    return info

  def _feet_stumble(self, foot_pos):
    """Feet jammed against a step face (geometric legged_gym `feet_stumble`): terrain within STUMBLE_REACH of the
    foot, horizontally, stands >= STUMBLE_RISE above the foot's sole. Counts feet (0-4)."""
    ang = jnp.linspace(0.0, 2 * jnp.pi, 8, endpoint=False)
    ring = STUMBLE_REACH * jnp.stack([jnp.cos(ang), jnp.sin(ang)], -1)  # (8, 2)
    xy = foot_pos[:, None, :2] + ring[None]  # (4, 8, 2)
    h = self.sens.terrain_height(xy.reshape(-1, 2)).reshape(4, 8)
    sole = foot_pos[:, 2] - FOOT_RADIUS
    return jnp.sum(jnp.max(h, -1) - sole >= STUMBLE_RISE).astype(jnp.float32)

  def _post_step(self, data, info):
    info["last_xy"] = data.qpos[:2]
    info["ep_len"] = info["ep_len"] + 1
    info["ep_cmd_path"] = info["ep_cmd_path"] + jnp.linalg.norm(info["command"][:2]) * self.dt
    info["hm_step"] = info["hm_step"] + 1
    if self._gait:  # after the reward; the observation built next shows the phase of the next reward
      info["gait_phase"] = jnp.mod(info["gait_phase"] + 2 * jnp.pi * info["gait_freq"] * self.dt, 2 * jnp.pi)
    return info

  def _actor_height_map(self, data, info, clean):
    if not self._actor_terrain:
      return None
    if self._config.get("clean_actor_map", False):
      return jnp.clip(clean, -self.sens.grid.clip, self.sens.grid.clip)
    info["rng"], k = jax.random.split(info["rng"])
    if self._z_drift_std > 0:  # within-episode z random walk of the height reference (odometry drift)
      k, k_d = jax.random.split(k)
      step = self._z_drift_std * jnp.sqrt(self.dt) * jax.random.normal(k_d, ())
      info["hm_drift"] = jnp.clip(info["hm_drift"] + step, -self._z_drift_clip, self._z_drift_clip)
    offset = info["hm_offset"] + info["hm_drift"]
    if not self._map_mask:
      new = S.corrupt_height_map(clean, k, offset, self._elev, self.sens.grid.clip)
      info["hm_held"] = S.hold_update(info["hm_held"], new, info["hm_step"], self._elev.update_period_steps)
      return info["hm_held"]
    invalid = self.sens.lidar_occlusion(data) & info["hm_occlude"]
    new, valid = S.corrupt_height_map_masked(clean, k, offset, invalid, self._elev, self.sens.grid.clip)
    upd = info["hm_step"] % self._elev.update_period_steps == 0
    if self._config.map_delay_updates > 0:  # the map in use is the one computed one update earlier
      shown, shown_v = info["hm_pending"], info["hm_pending_valid"]
      first = info["hm_step"] == 0  # episode start: no older map yet
      shown = jnp.where(first, new, shown)
      shown_v = jnp.where(first, valid, shown_v)
      info["hm_pending"] = jnp.where(upd, new, info["hm_pending"])
      info["hm_pending_valid"] = jnp.where(upd, valid, info["hm_pending_valid"])
      new, valid = shown, shown_v
    info["hm_held"] = jnp.where(upd, new, info["hm_held"])
    info["hm_valid"] = jnp.where(upd, valid, info["hm_valid"])
    return info["hm_held"]

  def _task_metrics(self, info):
    level = info["terrain_level"]
    out = {"terrain_level": level.astype(jnp.float32), "asc_fwd": info["asc_fwd_now"].astype(jnp.float32)}
    # episode sums: asc_n_<bin> = 1 on the first step of an ascent episode, asc_ok_<bin> = 1 on the step it first
    # gains 2 risers -> sum(ok) / sum(n) = share of ascent episodes (by riser bin) that climbed >= 2 risers
    riser = self._tile_riser[level, info["terrain_col"]]
    on = self._tile_is_asc[level, info["terrain_col"]]
    first = on & (info["ep_len"] == 1)
    for (lo, hi), name in zip(ASC_BINS, ASC_BIN_NAMES):
      inb = (riser >= lo) & (riser < hi)
      out[f"asc_n_{name}"] = (first & inb).astype(jnp.float32)
      out[f"asc_ok_{name}"] = (info["asc_ok_now"] & inb).astype(jnp.float32)
    if self._log_kinds:
      kind = self._kind_index[level, info["terrain_col"]]
      for name, idx in zip(self._log_kinds, self._log_kind_idx):
        on = (kind == idx).astype(jnp.float32)
        out[f"level_{name}"] = on * level.astype(jnp.float32)
        out[f"frac_{name}"] = on
    return out
