"""Go2 MJX env base: model loading, PD gains, sensor handles. Built on Playground rss2025's `MjxEnv`."""

from typing import Any, Dict, Optional, Union

import jax.numpy as jnp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

from .. import go2_constants as c
from .. import obs as O
from .. import sensors as S
import dataclasses

from ..terrain import SCENES, TerrainCfg, load_model, load_terrain_model


def set_pd_gains(m: mujoco.MjModel, kp: float, kd: float) -> None:
  """Affine position actuator: tau = kp*(ctrl - q) - kd*dq. Same law as Go2 LowCmd.motor_cmd{q, kp, kd}."""
  m.actuator_gainprm[:, 0] = kp
  m.actuator_biasprm[:, 0] = 0.0
  m.actuator_biasprm[:, 1] = -kp
  m.actuator_biasprm[:, 2] = -kd


class Go2Env(mjx_env.MjxEnv):

  def __init__(self, task: str, config: config_dict.ConfigDict,
               config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
    super().__init__(config, config_overrides)
    self._task = task
    self.grid = None
    if task in ("flat", "rough"):
      m = load_model(task, TerrainCfg(seed=self._config.terrain_seed))
    else:  # curriculum grid ("train") or a frozen evaluation world ("eval_rough" / "eval_extended" / "eval_heldout")
      gcfg = None
      tres = float(self._config.get("terrain_res", -1.0))
      stage = [float(v) for v in str(self._config.get("terrain_stage", "")).split(",") if v.strip()]
      tcur = bool(self._config.get("terrain_curriculum", True))
      if task == "train" and (self._config.get("terrain_set", "extended") != "extended" or tres > 0 or stage
                              or not tcur):
        gcfg = dataclasses.replace(SCENES["train"], set=self._config.get("terrain_set", "extended"))
        if tres > 0:  # finer hfield: a step's face is a ramp one node wide (5 cm -> 58 deg for 8 cm)
          gcfg = dataclasses.replace(gcfg, res=tres)
        if stage:  # difficulty range of the stage, e.g. "0,0.41" = stair risers 3-10 cm
          gcfg = dataclasses.replace(gcfg, d_range=(stage[0], stage[1]))
        if not tcur:  # PGTT: no promote/demote; kind and difficulty drawn per tile, spawn on any row
          gcfg = dataclasses.replace(gcfg, curriculum=False)
      box_kinds = groups_from_str(self._config.get("terrain_box_kinds", ""))
      if box_kinds:  # step kinds built from box geoms (vertical faces); training grid and eval worlds alike
        from .. import subterrains as ST
        box_kinds = box_kinds + tuple(ST.COURSES)  # fixed eval courses are always boxes in such runs
        gcfg = dataclasses.replace(gcfg or SCENES[task], box_kinds=box_kinds)
      m, self.grid = load_terrain_model(task, gcfg, body_collisions=self._config.get("body_collisions", True),
                                        full_collision=bool(self._config.get("full_collision", False)),
                                        body_contact_sensors=self._config.get("impl", "jax") != "jax",
                                        replace_cylinders=self._config.get("impl", "jax") == "jax",
                                        full_collision_hfield=bool(self._config.get("full_collision_hfield", False)),
                                        sphere_chains=float(self._config.get("sphere_chains", 0.0)))
    m.opt.timestep = self._config.sim_dt
    for kv in filter(None, self._config.get("mj_option", "").split(",")):  # e.g. "impratio=1,integrator=implicitfast"
      k, v = kv.split("=")
      if k == "integrator":
        m.opt.integrator = getattr(mujoco.mjtIntegrator, f"mjINT_{v.upper()}")
      elif k == "cone":
        m.opt.cone = getattr(mujoco.mjtCone, f"mjCONE_{v.upper()}")
      else:
        setattr(m.opt, k, float(v))
    if int(self._config.get("solver_iterations", -1)) > 0:  # MJCF: iterations 1 / ls 5, tuned for pure-JAX MJX
      m.opt.iterations = int(self._config.solver_iterations)
      m.opt.ls_iterations = int(self._config.get("solver_ls_iterations", 5))
    set_pd_gains(m, self._config.Kp, self._config.Kd)
    jd = float(self._config.get("joint_damping", -1.0))
    if jd >= 0:
      m.dof_damping[6:] = jd  # nominal; dr_joint_damping (if on) still overrides it per episode
    self._mj_model = m
    # "jax" (pure-JAX MJX) or "warp" (MuJoCo Warp kernels; needs `mujoco-warp` and an NVIDIA driver >= 580)
    impl = self._config.get("impl", "jax")
    kw = {}
    if impl == "warp" and self._config.get("warp_graph_mode", ""):  # "NONE" / "JAX" / "WARP" ... (warp default: per
      from warp._src.jax.ffi import JaxCallableGraphMode  # call-site CUDA graphs, which leaked memory under Brax)
      kw["graph_mode"] = JaxCallableGraphMode[self._config.warp_graph_mode]
    self._mjx_model = mjx.put_model(m, impl=impl, **kw)
    if impl == "warp":
      # Warp prints an iteration-limit warning every step at 1/5 iterations, enough to fill a disk in one run.
      from mujoco.mjx.third_party.mujoco_warp._src.types import OverflowType as OT
      o = self._mjx_model.opt
      quiet = int(o._impl.warn_overflow) & ~int(OT.ITERATIONS | OT.LS_ITERATIONS)
      self._mjx_model = self._mjx_model.replace(opt=o.replace(_impl=o._impl.replace(warn_overflow=quiet)))
    self._xml_path = str({"flat": c.FLAT_SCENE_XML, "rough": c.ROUGH_SCENE_XML}.get(task, c.XML_DIR / "scene_terrain.xml"))

    surface = None
    if self.grid is not None and self.grid.cfg.box_kinds:
      surface = self.grid.heights.T  # hfield layout: rows along y
    self.sens = S.Go2Sensors.from_model(m, surface=surface)
    if surface is not None and self._config.get("impl", "jax") == "jax":
      self.sens = self.sens.with_contact_feet(m)  # box terrain in pure JAX: foot force from the contact solution
    self.terms = O.make_terms(self.sens.grid)
    self.default_pose = jnp.asarray(c.DEFAULT_POSE)
    if m.nkey:
      self.init_qpos = jnp.asarray(m.keyframe("home").qpos)
    else:  # terrain scenes have no keyframe (the env places the robot on a tile)
      self.init_qpos = jnp.concatenate([jnp.array([0.0, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0]), jnp.asarray(c.DEFAULT_POSE)])
    lo, hi = m.jnt_range[1:].T
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    f = self._config.soft_joint_pos_limit_factor
    self.soft_lower = jnp.asarray(mid - f * half)
    self.soft_upper = jnp.asarray(mid + f * half)
    self._vel_limits = jnp.asarray(c.VEL_LIMITS_SIM)
    self.torso_body_id = m.body(c.ROOT_BODY).id
    self.torso_mass = float(m.body_subtreemass[self.torso_body_id])
    self.floor_geom_id = m.geom(c.FLOOR_GEOM).id
    # every terrain geom (floor + box slabs) -- friction DR must reach all of them
    self.terrain_geom_ids = np.array([self.floor_geom_id] + [i for i in range(m.ngeom)
                                                             if (m.geom(i).name or "").startswith("tbox_")])

  # --- MjxEnv interface ----------------------------------------------------------------------
  @property
  def xml_path(self) -> str:
    return self._xml_path

  @property
  def action_size(self) -> int:
    return self._mjx_model.nu

  @property
  def mj_model(self) -> mujoco.MjModel:
    return self._mj_model

  @property
  def mjx_model(self) -> mjx.Model:
    return self._mjx_model

  @property
  def config(self) -> config_dict.ConfigDict:
    return self._config


def groups_from_str(s: str) -> tuple[str, ...]:
  return tuple(g.strip() for g in s.split(",") if g.strip())


def critic_extra_dims() -> int:
  return 4 + 4 + 3  # feet_air_time, last_contact, perturbation force


def describe(env: Go2Env) -> dict:
  """Static facts for logs / the deployment contract."""
  return {
      "task": env._task,
      "ctrl_dt": env._config.ctrl_dt,
      "sim_dt": env._config.sim_dt,
      "Kp": env._config.Kp,
      "Kd": env._config.Kd,
      "action_scale": env._config.action_scale,
      "action": "target_q_sim = default_pose_sim + action_scale * clip(action, -1, 1); send with Kp/Kd",
      "total_mass": float(np.sum(env.mj_model.body_mass)),
  }
