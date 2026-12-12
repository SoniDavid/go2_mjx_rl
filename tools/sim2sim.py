"""Sim-to-sim: run the *exported* ONNX policy in plain CPU MuJoCo through a robot-shaped interface.

  python tools/sim2sim.py logs/<env>/<run> [--variants nominal no_damping ...] [--episodes 8]
      [--break_permutation]  (negative control: must fail)
  -> <run>/sim2sim{_tag}.{md,json} + sim2sim{_tag}.mp4

Stricter than training on purpose:
  * menagerie `go2.xml` as published: full collision geometry, elliptic cones, Newton solver, 2 ms step;
  * torque motors running the PD law at the physics rate, clamped to the Go2 torque limits;
  * the policy sees only a `LowState`-shaped dict and emits a `LowCmd`-shaped list, in SDK joint order, through
    `go2_deploy.policy` and the exported `deploy.yaml`; simulator truth is used only to score;
  * 10 ms action latency, training observation noise, and a 1 s stand phase before the policy takes over.

Nominal joint dynamics are Unitree's (unitree_mujoco go2.xml: damping 0.1, armature 0.01, frictionloss 0.2).
Variants: nominal | no_damping | menagerie_damping_2 | heavy_payload (+1.5 kg) | latency_40ms | low_friction.
Joint speed is checked per joint against the URDF limits (hip/thigh 30.1, calf 15.7 rad/s).
"""

import argparse
import dataclasses
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from go2_mjx import go2_constants as c  # noqa: E402
from go2_mjx import subterrains as ST  # noqa: E402
sys.path.insert(0, str(ROOT / "deploy"))
from go2_deploy.policy import Policy  # noqa: E402
from go2_deploy import elevation_map as EM  # noqa: E402

MENAGERIE = ROOT / "src/go2_mjx/xmls/menagerie_go2"
COMMAND_SETS = {"stand": [0.0, 0.0, 0.0], "fwd_0.5": [0.5, 0.0, 0.0], "fwd_1.0": [1.0, 0.0, 0.0],
                "back_0.5": [-0.5, 0.0, 0.0], "lat_0.5": [0.0, 0.5, 0.0], "yaw_+1": [0.0, 0.0, 1.0],
                "yaw_-1": [0.0, 0.0, -1.0]}
VARIANTS = {
    "nominal": {},
    "no_damping": {"damping": 0.0},
    "menagerie_damping_2": {"damping": 2.0},
    "heavy_payload": {"payload": 1.5},
    "latency_40ms": {"latency": 0.040},
    "low_friction": {"foot_mu": 0.4},
}
# diagnostics only (not in the default suite; use with --terrain_variant): what the training physics leaves out
DIAG_VARIANTS = {
    "feet_only_collision": {"feet_only": True},  # training: only feet + knee spheres touch the terrain
    # go2_rl_lab's deploy physics, piece by piece
    "rl_lab_joint": {"damping": 0.0, "frictionloss": 0.01},  # their go2.xml joint defaults (ours: Unitree 0.1 / 0.2)
    "go2hv_envelope": {"envelope": "go2hv"},  # their training/deploy torque-speed curve on every joint
    "rl_lab_physics": {"damping": 0.0, "frictionloss": 0.01, "envelope": "go2hv", "integrator": "implicitfast"},
    # Isaac Lab Go2 DCMotor (our training env's motor_envelope): torque falls linearly to 0 at the joint's no-load
    # speed (hip/thigh 30.1, calf 15.7 rad/s). With it the calf cannot be driven past 15.7 rad/s by its own motor.
    "dc_envelope": {"envelope": "dc"},
    "dc_envelope_lowfric": {"damping": 0.0, "frictionloss": 0.01, "envelope": "dc"},
    # menagerie's two calf collision cylinders (radius 0.012 / 0.011 m) +- 5 mm, on the DC envelope
    "dc_calf_r_plus5": {"envelope": "dc", "calf_dr": 0.005},
    "dc_calf_r_minus5": {"envelope": "dc", "calf_dr": -0.005},
}
# go2_rl_lab deploy/deploy_mujoco/config.yaml `motor` (Go2HV): full torque below X1, linear to 0 at X2; the cap
# depends on whether torque and velocity agree in sign
GO2HV = {"X1": 13.5, "X2": 30.0, "Y1": 20.2, "Y2": 23.4}
ALL_VARIANTS = {**VARIANTS, **DIAG_VARIANTS}
# lin_rmse_abs: without it a policy that stands still in both simulators passes the ratio gate
GATES = {"falls_per_1000": 0.0, "lin_rmse_ratio": 1.5, "lin_rmse_abs": 0.2, "torque_sat_frac": 0.05,
         "joint_limit_frac": 0.001, "vel_limit_frac": 0.001}
UNITREE_DAMPING = 0.1  # unitree_mujoco/unitree_robots/go2/go2.xml <joint damping="0.1" armature="0.01" frictionloss="0.2"/>
VEL_LIMIT_HIP_THIGH_CALF = (30.1, 30.1, 15.70)  # rad/s, unitree_ros go2_description.urdf <limit velocity=...>
PHYS_DT = 0.002
STAND_S = 1.0
EP_S = 20.0
SKIP_S = 1.0  # first second of policy control excluded from tracking metrics (as in eval_policy.py)
# Ascent fall rule: tipped (up_z < 0.3) for > 0.2 s, trunk within 6 cm of the highest ground under it, or trunk-ground
# contact > 0.5 s. The older rule is scored on the same rollout for comparison.
TRUNK_FOOTPRINT = np.array([(x, y) for x in np.linspace(-0.19, 0.19, 5) for y in (-0.05, 0.0, 0.05)])
FALL_TIP_UPZ, FALL_TIP_S, FALL_FOOTPRINT_H, FALL_TRUNK_S = 0.3, 0.2, 0.06, 0.5
CLEAN_BODY_CONTACT_S, LANDING_HOLD_S = 0.5, 1.0


# Simulated robot: everything behind this class is "hardware"
class SimGo2:
  """CPU MuJoCo Go2 with a unitree_sdk2-shaped interface: low_state() -> dict, send(low_cmd)."""

  def __init__(self, variant: dict, seed: int, terrain=None, render=False):
    spec = mujoco.MjSpec.from_file(str(MENAGERIE / "scene.xml"))
    spec.option.timestep = PHYS_DT
    base = spec.body("base")
    base.add_camera(name="track", mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM, pos=[0.0, -2.0, 0.7],
                    xyaxes=[1, 0, 0, 0, 0.33, 0.94])
    # menagerie go2.xml has no IMU sensors: add gyro + orientation at its IMU site
    spec.add_sensor(name="imu_gyro", type=mujoco.mjtSensor.mjSENS_GYRO, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    spec.add_sensor(name="imu_quat", type=mujoco.mjtSensor.mjSENS_FRAMEQUAT, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    self.grid = None
    if terrain is not None:  # eval world hfield, same construction as terrain.load_terrain_model
      from go2_mjx import terrain as TR
      boxes = terrain.endswith("_boxes")  # e.g. eval_curbs_boxes: the same curbs as vertical-faced box geoms
      grid = TR.make_grid(TR.SCENES[terrain[:-len("_boxes")] if boxes else terrain])
      H = np.zeros_like(grid.heights) if boxes else grid.heights
      zlow, zmax = float(H.min()), max(float(H.max() - H.min()), 1e-3)
      spec.add_hfield(name="terrain", ncol=H.shape[0], nrow=H.shape[1],
                      size=[(grid.size[0] - grid.cfg.res) / 2, (grid.size[1] - grid.cfg.res) / 2, zmax, 0.1],
                      userdata=((H - zlow) / zmax).T.ravel().astype(np.float32).tolist())
      spec.worldbody.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="terrain",
                              pos=[0, 0, zlow], rgba=[0.5, 0.55, 0.6, 1])
      spec.geom("floor").pos = [0, 0, zlow - 0.5]
      if boxes:  # a height field interpolates linearly between nodes: its "vertical" step is a ramp one node wide
        from go2_mjx import subterrains as ST
        for (cx, cy, _), k in zip(grid.origins.reshape(-1, 3), np.asarray(grid.kind_index).ravel()):
          for a, b, h in ST.COURSES[grid.kind_names[k]]:  # square ring a <= r < b, top at h: 4 boxes (1 if a == 0)
            if h <= 0:
              continue
            hw, mid = (b - a) / 2, (a + b) / 2
            parts = [((0, 0), (b, b))] if a == 0 else [((mid, 0), (hw, b)), ((-mid, 0), (hw, b)), ((0, mid), (a, hw)), ((0, -mid), (a, hw))]
            for (ox, oy), (sx, sy) in parts:
              spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, h / 2],
                                      pos=[cx + ox, cy + oy, h / 2], rgba=[0.6, 0.5, 0.4, 1])
      self.grid = grid
    if "payload" in variant:
      base.mass = base.mass + variant["payload"]
    if "calf_dr" in variant:  # on the spec, so the compiled bounding radii match the new size
      for leg in c.LEGS_SIM:
        for g in spec.body(f"{leg}_calf").geoms:
          if g.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            g.size = [g.size[0] + variant["calf_dr"], g.size[1], g.size[2]]
    self.m = spec.compile()
    m = self.m
    m.dof_damping[6:] = variant.get("damping", UNITREE_DAMPING)
    if "frictionloss" in variant:
      m.dof_frictionloss[6:] = variant["frictionloss"]
    if variant.get("integrator") == "implicitfast":
      m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    self.envelope = GO2HV if variant.get("envelope") == "go2hv" else ("dc" if variant.get("envelope") == "dc" else None)
    self.foot_ids = [m.geom(n).id for n in c.LEGS_SIM]  # menagerie foot geoms are named FL/FR/RL/RR
    if "foot_mu" in variant:
      m.geom_friction[self.foot_ids, 0] = variant["foot_mu"]
    if variant.get("feet_only"):  # robot geoms other than the feet stop colliding (as in MJX training)
      for i in range(m.ngeom):
        if m.geom_bodyid[i] != 0 and i not in self.foot_ids:
          m.geom_contype[i] = m.geom_conaffinity[i] = 0
    self.d = mujoco.MjData(m)
    self.rng = np.random.default_rng(seed)
    # SDK-ordered hardware handles
    self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in c.JOINT_NAMES_SDK])
    self.dadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in c.JOINT_NAMES_SDK])
    self.act = np.array([[i for i in range(m.nu) if m.actuator_trnid[i, 0] == m.joint(n).id][0] for n in c.JOINT_NAMES_SDK])
    self.tau_lim = m.actuator_ctrlrange[self.act, 1].copy()
    self.jrange = m.jnt_range[[m.joint(n).id for n in c.JOINT_NAMES_SDK]].copy()
    self.vel_lim = np.array([VEL_LIMIT_HIP_THIGH_CALF[i % 3] for i in range(12)])  # SDK order: hip, thigh, calf per leg
    self.s_gyro = m.sensor_adr[m.sensor("imu_gyro").id]
    self.s_quat = m.sensor_adr[m.sensor("imu_quat").id]
    self.cmd = None  # last LowCmd
    self.last_tau_cmd = np.zeros(12)
    self.robot_geoms = {i for i in range(m.ngeom) if m.geom_bodyid[i] != 0}  # world geoms = ground (floor, hfield, boxes)
    self.body_geoms = {i for i in self.robot_geoms if m.geom_contype[i] or m.geom_conaffinity[i]} - set(self.foot_ids)
    self.ground = {i for i in range(m.ngeom) if m.geom_bodyid[i] == 0}
    self.trunk_geoms = {i for i in self.body_geoms if m.geom_bodyid[i] == m.body("base").id}  # trunk + head only

  # --- "hardware" -------------------------------------------------------------------------------
  def low_state(self) -> dict:
    d = self.d
    return {"imu_state": {"quaternion": d.sensordata[self.s_quat:self.s_quat + 4].copy(),
                          "gyroscope": d.sensordata[self.s_gyro:self.s_gyro + 3].copy()},
            "motor_state": [{"q": float(d.qpos[a]), "dq": float(d.qvel[b])} for a, b in zip(self.qadr, self.dadr)]}

  def send(self, low_cmd: list):
    self.cmd = low_cmd

  def motor_step(self):
    """Motor board at the physics rate: PD on the latest LowCmd, clamped to the torque limit."""
    d = self.d
    q, dq = d.qpos[self.qadr], d.qvel[self.dadr]
    tau = np.array([mc["kp"] * (mc["q"] - q[i]) + mc["kd"] * (mc["dq"] - dq[i]) + mc["tau"] for i, mc in enumerate(self.cmd)])
    self.last_tau_cmd = tau
    if self.envelope == "dc":  # Isaac DCMotor: tau in [sat(-1 - dq/vmax), sat(1 - dq/vmax)], within +-sat
      sat = self.tau_lim
      tau = np.clip(tau, np.maximum(sat * (-1.0 - dq / self.vel_lim), -sat), np.minimum(sat * (1.0 - dq / self.vel_lim), sat))
    elif self.envelope is not None:
      e = self.envelope
      mx = np.where(dq * tau > 0.0, e["Y1"], e["Y2"])
      mx = np.where(np.abs(dq) < e["X1"], mx, np.maximum(mx * (1.0 - (np.abs(dq) - e["X1"]) / (e["X2"] - e["X1"])), 0.0))
      tau = np.clip(tau, -mx, mx)
    d.ctrl[self.act] = np.clip(tau, -self.tau_lim, self.tau_lim)
    mujoco.mj_step(self.m, d)

  # --- sim truth (scoring only, never given to the policy) ------------------------------------------
  def ground_heights(self, xy):
    """(K, 2) -> (K,) terrain height (nearest hfield node; 0 on flat ground)."""
    xy = np.atleast_2d(xy)
    if self.grid is None:
      return np.zeros(len(xy))
    g = self.grid
    i = np.clip(np.floor((xy[:, 0] + g.size[0] / 2) / g.cfg.res).astype(int), 0, g.heights.shape[0] - 1)
    j = np.clip(np.floor((xy[:, 1] + g.size[1] / 2) / g.cfg.res).astype(int), 0, g.heights.shape[1] - 1)
    return g.heights[i, j].astype(float)

  def imu_pos(self):
    return self.d.site_xpos[self.m.site("imu").id].copy()

  def lidar_scan(self, rng, n=2160, noise=0.01, max_range=30.0):
    """Chin LiDAR (Unitree L1: 360 x 90 deg dome, ~21.6k points/s -> 2160 per 0.1 s, +-2 cm): ray-cast against
    everything in the scene, the robot's own visual meshes included (self-hits are the map's job to filter).
    Returns points in the LiDAR frame."""
    d = self.d
    R = EM.quat_to_mat(d.qpos[3:7])
    R_l = R @ EM.R_BASE_LIDAR
    p_l = d.qpos[:3] + R @ EM.LIDAR_MOUNT_POS
    cos_t = rng.uniform(0.0, 1.0, n)  # uniform on the dome around the sensor z axis
    sin_t = np.sqrt(1 - cos_t ** 2)
    ph = rng.uniform(-np.pi, np.pi, n)
    dirs = np.stack([sin_t * np.cos(ph), sin_t * np.sin(ph), cos_t], -1)
    vec = (dirs @ R_l.T).ravel().astype(np.float64)
    gid = np.zeros(n, np.int32)
    dist = np.zeros(n, np.float64)
    # the sensor sits inside the head shell and looks out through its window: exclude the trunk body itself
    # (the legs are still seen, as on the robot; go2_deploy.elevation_map filters them)
    mujoco.mj_multiRay(self.m, d, p_l.astype(np.float64), vec, None, 1, self.m.body("base").id, gid, dist, None, n,
                       max_range)
    ok = (gid >= 0) & (dist > 0.05)
    r = dist[ok] + rng.normal(0.0, noise, ok.sum())
    return dirs[ok] * r[:, None]

  def ground_height(self, xy):
    if self.grid is None:
      return 0.0
    g = self.grid
    i = int(np.clip(np.floor((xy[0] + g.size[0] / 2) / g.cfg.res), 0, g.heights.shape[0] - 1))
    j = int(np.clip(np.floor((xy[1] + g.size[1] / 2) / g.cfg.res), 0, g.heights.shape[1] - 1))
    return float(g.heights[i, j])

  def truth(self):
    d = self.d
    w, x, y, z = d.qpos[3:7]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    v = d.qvel[:3]
    v_head = np.array([np.cos(yaw) * v[0] + np.sin(yaw) * v[1], -np.sin(yaw) * v[0] + np.cos(yaw) * v[1]])
    wz = (R @ d.qvel[3:6])[2]  # free-joint angular velocity is in the body frame
    contacts = [(d.contact[k].geom1, d.contact[k].geom2) for k in range(d.ncon)]
    feet_in_contact = {gid for pair in contacts for gid in pair if gid in self.foot_ids}
    body_hits = [a if a in self.body_geoms else b for a, b in contacts
                 if (a in self.body_geoms and b in self.ground) or (b in self.body_geoms and a in self.ground)]
    body_contact = bool(body_hits)
    foot_v = []
    for fid in self.foot_ids:
      vel = np.zeros(6)
      mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_GEOM, fid, vel, 0)
      foot_v.append(np.linalg.norm(vel[3:5]) if fid in feet_in_contact else np.nan)
    h = d.qpos[2] - self.ground_height(d.qpos[:2])
    trunk_contact = any((a in self.trunk_geoms and b in self.ground) or (b in self.trunk_geoms and a in self.ground)
                        for a, b in contacts)
    # highest ground under the trunk footprint (5 x 3 points over the +-0.19 x +-0.05 m trunk box): the ascent
    # fall rule asks whether the trunk rests on / sinks into a step, not where its centre is
    fp = (R[:2, :2] @ TRUNK_FOOTPRINT.T).T + d.qpos[:2]
    h_fp = d.qpos[2] - float(np.max(self.ground_heights(fp)))
    return {"xy": d.qpos[:2].copy(), "yaw": yaw, "v_head": v_head, "wz": wz, "up_z": R[2, 2], "height": h,
            "height_footprint": h_fp, "trunk_contact": trunk_contact,
            "body_contact": body_contact, "body_geom": body_hits[0] if body_hits else -1,
            "feet_in_contact": sorted(feet_in_contact), "slip": np.nanmean(foot_v) if feet_in_contact else np.nan,
            "power": float(np.sum(np.abs(d.actuator_force[self.act] * d.qvel[self.dadr]))),
            "tau": d.actuator_force[self.act].copy(), "dq": d.qvel[self.dadr].copy(), "q": d.qpos[self.qadr].copy()}


# Robot-side policy runner: uses only deploy.yaml + LowState / LowCmd
class PolicyRunner:
  """sim2sim adapter around the robot-side policy core (deploy/go2_deploy/policy.py): the same code runs here
  and on the robot; only the LowState/LowCmd plumbing differs."""

  def __init__(self, export_dir: Path, rng, noise=True, break_permutation=False):
    self.pol = Policy(export_dir, noise_rng=rng if noise else None, break_permutation=break_permutation,
                      external=("height_map", "height_map_valid"))
    self.needs_hmap = any(sl["term"] == "height_map" for sl in self.pol.slots)
    self.needs_valid = any(sl["term"] == "height_map_valid" for sl in self.pol.slots)
    self.dep = self.pol.dep
    self.default_sim = self.pol.default_sim
    self.kp, self.kd = self.pol.kp, self.pol.kd

  def observe(self, low_state: dict, command, height_map=None, height_map_valid=None) -> np.ndarray:
    imu = low_state["imu_state"]
    if self.needs_valid and height_map_valid is None and height_map is not None:
      height_map_valid = np.ones_like(height_map)
    return self.pol.observe(imu["quaternion"], imu["gyroscope"], [m["q"] for m in low_state["motor_state"]],
                            [m["dq"] for m in low_state["motor_state"]], command, height_map, height_map_valid)

  def _cmd(self, q_sdk):
    return [{"q": float(q_sdk[i]), "dq": 0.0, "kp": self.kp, "kd": self.kd, "tau": 0.0} for i in range(12)]

  def act(self, obs) -> tuple:
    q_sdk, a = self.pol.step(obs)
    return self._cmd(q_sdk), a

  def stand_cmd(self):
    return self._cmd(self.pol.default_sdk)


# Episodes
def zref_feet(hm, crop, robot, nominal):
  """Shift the map so it matches the height implied by the stance feet' kinematics (median over stance feet).
  A shared z offset cancels exactly; interpolation at step edges does not."""
  d, m = robot.d, robot.m
  p = robot.imu_pos()
  w, x, y, z = d.qpos[3:7]
  yaw = np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
  stance = [g for g in robot.foot_ids if g in robot.truth()["feet_in_contact"]]
  if not stance:
    return hm
  xs, ys = np.unique(np.round(crop[:, 0], 6)), np.unique(np.round(crop[:, 1], 6))
  grid = np.full((len(xs), len(ys)), np.nan)
  grid[np.searchsorted(xs, np.round(crop[:, 0], 6)), np.searchsorted(ys, np.round(crop[:, 1], 6))] = hm
  res = []
  for g in stance:
    fx, fy, fz = d.geom_xpos[g]
    dx, dy = fx - p[0], fy - p[1]
    lx, ly = np.cos(yaw) * dx + np.sin(yaw) * dy, -np.sin(yaw) * dx + np.cos(yaw) * dy
    i = float(np.clip(np.interp(lx, xs, np.arange(len(xs))), 0, len(xs) - 1))
    j = float(np.clip(np.interp(ly, ys, np.arange(len(ys))), 0, len(ys) - 1))
    i0, j0 = min(int(i), len(xs) - 2), min(int(j), len(ys) - 2)
    a, b = i - i0, j - j0
    v = ((1 - a) * (1 - b) * grid[i0, j0] + a * (1 - b) * grid[i0 + 1, j0] + (1 - a) * b * grid[i0, j0 + 1]
         + a * b * grid[i0 + 1, j0 + 1])
    res.append(v - (p[2] - (fz - m.geom_size[g][0]) - nominal))
  return hm - float(np.median(res))


def episode(job):
  export_dir, variant_name, cmd_name, seed, opts = job
  var = {k: v for n in variant_name.split("+") for k, v in ALL_VARIANTS[n].items()}  # "a+b" merges variants
  rng = np.random.default_rng(seed)
  robot = SimGo2(var, seed, terrain=opts.get("terrain"))
  runner = PolicyRunner(Path(export_dir), rng, noise=True, break_permutation=opts.get("break_permutation", False))
  m, d = robot.m, robot.d
  # spawn: default pose, random yaw (on terrain: a random tile with a forward command). Ascent protocol ("face"):
  # frontal to one of the square course's faces, +-10 deg, so every episode meets the risers head-on.
  yaw0 = rng.uniform(-np.pi, np.pi)
  if opts.get("face"):
    face_k, jitter = rng.integers(4), rng.uniform(-np.radians(10), np.radians(10))
    yaw0 = face_k * np.pi / 2 + jitter
  d.qpos[:3] = [0.0, 0.0, 0.30]
  if robot.grid is not None:
    g = robot.grid
    r, col = rng.integers(g.cfg.rows), rng.integers(g.cfg.cols)
    d.qpos[:3] = g.origins[r, col, :2].tolist() + [g.origins[r, col, 2] + 0.33]
    tile_centre = np.array(g.origins[r, col, :2])
    tile_kind = g.kind_names[int(np.asarray(g.kind_index)[r, col])]
    if opts.get("face") and opts.get("ascent") and tile_kind.startswith("asc") and g.cfg.rows * g.cfg.cols > 1:
      # face the neighbouring tile: the other faces' landing ends in a cliff at the scene edge
      oth = g.origins[(r + 1) % g.cfg.rows if g.cfg.rows > 1 else r, (col + 1) % g.cfg.cols if g.cfg.cols > 1 else col, :2]
      v = np.asarray(oth) - tile_centre
      yaw0 = int(np.round(np.arctan2(v[1], v[0]) / (np.pi / 2))) % 4 * np.pi / 2 + jitter
  d.qpos[3:7] = [np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)]
  d.qpos[robot.qadr] = runner.default_sim[np.array(runner.dep["joint_order"]["sdk_from_sim"])]  # physical default pose
  mujoco.mj_forward(m, d)
  command = np.array(opts["command"] if "command" in opts else COMMAND_SETS[cmd_name], dtype=float)
  asc = bool(opts.get("ascent"))  # ascent protocol: new + old fall rules, crossing -> stand on the landing
  asc_st = {"fell_old": False, "reach_old": 0.0, "tip_run": 0, "trunk_run": 0, "trunk_max": 0, "body_steps": 0,
            "body_run": 0, "body_max": 0, "t_cross": None, "landed": False, "first_body_geom": None}
  fall_rule = opts.get("fall_rule", "default")  # "tip_low" ignores the trunk-contact rule
  zref = opts.get("zref", "none")  # "feet" re-zeroes the map height at the stance feet
  latency = var.get("latency", opts.get("latency", 0.010))
  delay = int(round(latency / PHYS_DT))
  decim = int(round(1 / runner.dep["rate_hz"] / PHYS_DT))
  # stand phase: a stand controller holds the default pose, then hands over
  robot.send(runner.stand_cmd())
  for _ in range(int(STAND_S / PHYS_DT)):
    robot.motor_step()
  pending = []  # (activation physics step, LowCmd)
  T = int(EP_S * runner.dep["rate_hz"])
  skip = int(SKIP_S * runner.dep["rate_hz"])
  rec = {k: [] for k in ("lin_err2", "yaw_err2", "speed", "power", "slip", "body_contact")}
  actions, tau_sat, jl_hits, peak_tau, peak_dq, steps_phys = [], 0, 0, np.zeros(12), np.zeros(12), 0
  vl_hits = 0
  vl_run, speed_fault = 0, False  # the runtime's speed fault: over the URDF limit > 10 ms, or > 1.3 x at any sample
  reach = 0.0  # curb worlds: farthest square-ring distance from the spawn tile's centre while upright
  frames_q = []
  fell = False
  start_xy, t_stand_xy = d.qpos[:2].copy(), None
  # pushes as in training: a half-sine force on the base, F = 0.5 sin(pi t / dur) * m_base * mag / dur
  base_id = m.body("base").id
  push_t0 = [int(round(t0 / PHYS_DT)) for t0 in opts.get("push_at", [])]
  push_dir = [rng.uniform(-np.pi, np.pi) for _ in push_t0]
  dur, mag = opts.get("push_dur", 0.1), opts.get("push_mag", 1.0)
  k_phys = 0
  # "perfect": the clean map from sim truth; "lidar": simulated chin LiDAR + drifting odometry through the robot-side
  # go2_deploy.elevation_map. The other lidar_* / perfect_lag modes knock out or add one error source each.
  hmode = opts.get("hmap", "lidar")
  emap = None
  if runner.needs_hmap:
    emap = EM.ElevationMap(dataclasses.replace(EM.ElevationMapCfg(), max_age_s=1e9) if hmode == "lidar_nearest" else None)
  crop = emap.crop if emap is not None else None
  hm, hm_err, hm_holes, hm_unknown = None, [], [], []
  prev_ref = None
  hm_valid = None  # None -> all valid (perfect map); the LiDAR map reports its unknown cells
  drift = np.zeros(3)
  hm_every = max(1, int(round(runner.dep["rate_hz"] / 10)))

  def perfect_hmap(off=(0.0, 0.0, 0.0)):
    q = d.qpos[3:7]
    R = EM.quat_to_mat(q)
    yaw = np.arctan2(R[1, 0], R[0, 0])
    p = robot.imu_pos()
    cx, cy = crop[:, 0] + off[0], crop[:, 1] + off[1]  # off: static map misalignment in the yaw frame
    xy = p[:2] + np.stack([np.cos(yaw) * cx - np.sin(yaw) * cy, np.sin(yaw) * cx + np.cos(yaw) * cy], -1)
    return np.clip(p[2] - robot.ground_heights(xy) - emap.cfg.nominal + off[2], -emap.cfg.clip, emap.cfg.clip)

  delay_steps = int(round(opts.get("map_delay_s", 0.0) * runner.dep["rate_hz"]))
  # map timing options (refresh phase, per-step re-crop, content lag, capture- or arrival-pose registration);
  # the defaults reproduce the 10 Hz hold
  phase = int(np.random.default_rng(seed + 7777).integers(hm_every)) if opts.get("hold_phase") == "random" else 0
  recrop = bool(opts.get("recrop", False))
  off = tuple(float(v) for v in opts.get("map_offset", (0.0, 0.0, 0.0)))
  cl_s = float(opts.get("content_lag_s", 0.0))
  scan_q, ref_hist, pos_hist, map_shift = [], [], [], []
  for t in range(T):
    upd = (t + phase) % hm_every == 0 or t == 0  # the first map is always computed at the start
    if emap is not None and hmode == "perfect" and delay_steps > 0:
      ref_hist.append(perfect_hmap(off))  # the clean map at every policy step; served delay_steps late
      pos_hist.append(robot.imu_pos()[:2].copy())
    if emap is not None and (upd or recrop):
      ref = perfect_hmap()
      if hmode == "perfect":
        if delay_steps == 0:
          hm = ref if off == (0.0, 0.0, 0.0) else perfect_hmap(off)
        else:
          k_ = max(0, len(ref_hist) - 1 - delay_steps)
          hm = ref_hist[k_]
          map_shift.append(float(np.linalg.norm(pos_hist[-1] - pos_hist[k_])))
      elif hmode == "blind":  # every cell "flat at own level" (what an absent map reads)
        hm = np.zeros_like(ref)
      elif hmode == "perfect_lag":  # the clean map one update (1 / 10 Hz) old
        if upd:
          hm = ref if prev_ref is None else prev_ref
          prev_ref = ref
      else:
        ls = robot.low_state()
        quat_now = ls["imu_state"]["quaternion"]
        q_sdk = np.array([mm["q"] for mm in ls["motor_state"]])
        now = t / runner.dep["rate_hz"]
        if upd:
          step = rng.normal(0.0, [0.03, 0.03, 0.01]) * np.sqrt(hm_every / runner.dep["rate_hz"])  # odometry random walk
          drift += 0.0 * step if hmode == "lidar_nodrift" else step  # draw kept either way: episodes stay paired
        odom = robot.imu_pos() + drift
        if upd:
          scan = robot.lidar_scan(rng, noise=0.0 if hmode == "lidar_nonoise" else 0.01)
          if hmode in ("lidar_cl", "lidar_clm"):
            scan_q.append((now, scan, quat_now, odom.copy(), q_sdk))
          else:
            emap.integrate(scan, quat_now, odom, now, q_sdk)
        if hmode in ("lidar_cl", "lidar_clm"):  # content lag: a scan reaches the map cl_s after capture
          while scan_q and scan_q[0][0] <= now - cl_s + 1e-9:
            tc, sc, qc, oc, jc = scan_q.pop(0)
            if hmode == "lidar_cl":  # registered with the pose at capture (correct timestamps)
              emap.integrate(sc, qc, oc, tc, jc)
            else:  # registered with the pose at arrival (misregistered by the motion during the lag)
              emap.integrate(sc, quat_now, odom, now, q_sdk)
        hm, hm_valid = emap.query(quat_now, odom, now, with_valid=True)
        hm_unknown.append(float(1.0 - np.mean(hm_valid)))
        if hmode == "lidar_gtfill":
          hm = np.where(hm_valid > 0, hm, ref)
          hm_valid = np.ones_like(hm_valid)
        elif hmode == "lidar_nearest" and 0 < hm_valid.sum() < len(hm_valid):
          known = hm_valid > 0
          dist = np.linalg.norm(crop[~known][:, None, :2] - crop[known][None, :, :2], axis=-1)
          hm = hm.copy()
          hm[~known] = hm[known][np.argmin(dist, axis=1)]
          hm_valid = np.ones_like(hm_valid)
        hm_err.append(float(np.mean(np.abs(hm - ref))))
        hm_holes.append(float(np.mean(hm == emap.cfg.hole_value)))
    if opts.get("heading_hold") and asc_st["t_cross"] is None:  # as training's heading mode: wz = 0.5 * heading error
      w, x, y, z = d.qpos[3:7]
      yaw = np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
      command[2] = float(np.clip(0.5 * np.arctan2(np.sin(yaw0 - yaw), np.cos(yaw0 - yaw)), -1.0, 1.0))
    if zref == "feet" and hm is not None:  # foot-anchored height reference (robot-side kinematics only)
      hm = zref_feet(hm, crop, robot, emap.cfg.nominal)
    obs = runner.observe(robot.low_state(), command, hm, hm_valid)
    low_cmd, a = runner.act(obs)
    actions.append(a)
    pending.append((k_phys + delay, low_cmd))
    for _ in range(decim):
      while pending and pending[0][0] <= k_phys:
        robot.send(pending.pop(0)[1])
      d.xfrc_applied[base_id, :3] = 0.0
      for t0, ang in zip(push_t0, push_dir):
        tt = (k_phys - t0) * PHYS_DT
        if 0 <= tt < dur:
          f = 0.5 * np.sin(np.pi * tt / dur) * m.body_mass[base_id] * mag / dur
          d.xfrc_applied[base_id, :3] = f * np.array([np.cos(ang), np.sin(ang), 0.0])
      robot.motor_step()
      k_phys += 1
      tau_sat += int(np.any(np.abs(robot.last_tau_cmd) >= robot.tau_lim))
      q = d.qpos[robot.qadr]
      jl_hits += int(np.any((q - robot.jrange[:, 0] < 0.01) | (robot.jrange[:, 1] - q < 0.01)))
      peak_tau = np.maximum(peak_tau, np.abs(d.actuator_force[robot.act]))
      dq_abs = np.abs(d.qvel[robot.dadr])
      peak_dq = np.maximum(peak_dq, dq_abs)
      vl_hits += int(np.any(dq_abs > robot.vel_lim))
      vl_run = vl_run + 1 if np.any(dq_abs > robot.vel_lim) else 0
      speed_fault |= vl_run * PHYS_DT > 0.010 or bool(np.any(dq_abs > 1.3 * robot.vel_lim))
      steps_phys += 1
    tr = robot.truth()
    if opts.get("video") and t % int(opts.get("video_every", 2)) == 0:
      frames_q.append(d.qpos.copy())
    old_fall = tr["up_z"] < 0.0 or tr["height"] < 0.12
    if not asc:
      if old_fall:
        fell = True
        break
    else:
      rate = runner.dep["rate_hz"]
      asc_st["tip_run"] = asc_st["tip_run"] + 1 if tr["up_z"] < FALL_TIP_UPZ else 0
      asc_st["trunk_run"] = asc_st["trunk_run"] + 1 if tr["trunk_contact"] else 0
      asc_st["trunk_max"] = max(asc_st["trunk_max"], asc_st["trunk_run"])
      asc_st["body_steps"] += int(tr["body_contact"])
      # longest continuous body-ground contact (a secondary metric; no effect on the rollout)
      asc_st["body_run"] = asc_st["body_run"] + 1 if tr["body_contact"] else 0
      asc_st["body_max"] = max(asc_st["body_max"], asc_st["body_run"])
      if old_fall and not asc_st["fell_old"]:
        asc_st["fell_old"], asc_st["reach_old"] = True, reach  # old rule: reach frozen at its fall
      if asc_st["first_body_geom"] is None and tr["body_geom"] >= 0:
        gi = tr["body_geom"]
        asc_st["first_body_geom"] = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi)
                                     or f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gi])}:{gi}")
      if (asc_st["tip_run"] / rate > FALL_TIP_S or tr["height_footprint"] < FALL_FOOTPRINT_H
          or (fall_rule != "tip_low" and asc_st["trunk_run"] / rate > FALL_TRUNK_S)):
        fell = True
        # fall anatomy (observation only): which rule fired first, base pitch/roll, how far along the course
        w_, x_, y_, z_ = d.qpos[3:7]
        asc_st["fall_cause"] = ("tipped" if asc_st["tip_run"] / rate > FALL_TIP_S else
                                "trunk_low" if tr["height_footprint"] < FALL_FOOTPRINT_H else "trunk_contact")
        asc_st["fall_pitch_deg"] = float(np.degrees(np.arcsin(np.clip(2 * (w_ * y_ - z_ * x_), -1, 1))))
        asc_st["fall_roll_deg"] = float(np.degrees(np.arctan2(2 * (w_ * x_ + y_ * z_), 1 - 2 * (x_ * x_ + y_ * y_))))
        asc_st["fall_reach"] = float(reach)
        asc_st["fall_t_s"] = t / rate
        break
    if robot.grid is not None:
      reach = max(reach, float(np.max(np.abs(tr["xy"] - tile_centre))))
      if asc:
        if not asc_st["fell_old"]:
          asc_st["reach_old"] = reach
        if asc_st["t_cross"] is None and reach >= ST.COURSE_CROSSED_R[tile_kind]:
          asc_st["t_cross"] = t  # crossed: stand still on the landing (zero command) and must stay up
          if opts.get("stop_on_cross", True):  # --no_stop keeps walking
            command[:] = 0.0
        if asc_st["t_cross"] is not None and t - asc_st["t_cross"] >= LANDING_HOLD_S * rate:
          asc_st["landed"] = True
          break
    if t == int(10.0 * runner.dep["rate_hz"]):
      t_stand_xy = tr["xy"].copy()
    if t >= skip:
      rec["lin_err2"].append(np.sum((command[:2] - tr["v_head"]) ** 2))
      rec["yaw_err2"].append((command[2] - tr["wz"]) ** 2)
      rec["speed"].append(np.linalg.norm(d.qvel[:2]))
      rec["power"].append(tr["power"])
      rec["slip"].append(tr["slip"])
      rec["body_contact"].append(float(tr["body_contact"]))
  A = np.array(actions)
  if len(A) > 50:
    P = np.abs(np.fft.rfft(A - A.mean(0), axis=0)) ** 2
    f = np.fft.rfftfreq(len(A), 1 / runner.dep["rate_hz"])
    hf = float(P[f > 10].sum() / max(P.sum(), 1e-12))
  else:
    hf = float("nan")
  progress = None
  if robot.grid is not None:
    disp = d.qpos[:2] - start_xy  # along the spawn heading, as a fraction of the commanded distance
    progress = float(np.dot(disp, [np.cos(yaw0), np.sin(yaw0)]) / max(command[0] * EP_S, 1e-6))
  out = {"variant": variant_name, "cmd": cmd_name, "seed": seed, "fell": fell, "steps": len(actions),
         "lin_err2": float(np.mean(rec["lin_err2"])) if rec["lin_err2"] else float("nan"),
         "yaw_err2": float(np.mean(rec["yaw_err2"])) if rec["yaw_err2"] else float("nan"),
         "speed": float(np.mean(rec["speed"])) if rec["speed"] else 0.0,
         "power": float(np.mean(rec["power"])) if rec["power"] else 0.0,
         "slip": float(np.nanmean(rec["slip"])) if rec["slip"] else float("nan"),
         "body_contact": float(np.mean(rec["body_contact"])) if rec["body_contact"] else 0.0,
         "torque_sat_frac": tau_sat / max(steps_phys, 1), "joint_limit_frac": jl_hits / max(steps_phys, 1),
         "peak_tau": peak_tau.tolist(), "peak_dq": peak_dq.tolist(), "action_hf_frac": hf,
         "vel_limit_frac": vl_hits / max(steps_phys, 1),
         "stand_drift_10s": float(np.linalg.norm(t_stand_xy - start_xy)) if (cmd_name == "stand" and t_stand_xy is not None) else None,
         "progress": progress, "mass": float(np.sum(m.body_mass)), "reach": reach, "speed_fault": speed_fault,
         "kind": tile_kind if robot.grid is not None else None,
         "hm_err_mae": float(np.mean(hm_err)) if hm_err else None, "hm_hole_frac": float(np.mean(hm_holes)) if hm_holes else None,
         "hm_unknown_frac": float(np.mean(hm_unknown)) if hm_unknown else None,
         "map_shift_xy_mean": float(np.mean(map_shift)) if map_shift else None,
         "hm_unknown_max": float(np.max(hm_unknown)) if hm_unknown else None}
  if asc:
    rate = runner.dep["rate_hz"]
    R = ST.COURSE_CROSSED_R[tile_kind]
    steps_r = ST.COURSE_STEP_R[tile_kind]
    crossed = asc_st["t_cross"] is not None and asc_st["landed"]  # reached the landing and stood there 1 s
    body_s = asc_st["body_steps"] / rate
    climbed = sum(reach >= r_ for r_ in steps_r)
    if crossed and not speed_fault and body_s < CLEAN_BODY_CONTACT_S:
      outcome = "success"
    elif speed_fault:
      outcome = "speed_fault"
    elif fell:
      outcome = "fell"
    elif body_s >= CLEAN_BODY_CONTACT_S:
      outcome = "jam_body_contact"
    elif crossed:
      outcome = "success_dirty"
    else:
      outcome = "stall_before_r1" if climbed == 0 else "stall_midflight"
    out.update({"ascent": True, "crossed_new": crossed, "crossed_old": asc_st["reach_old"] >= R,
                "reached_new": asc_st["t_cross"] is not None,  # like-for-like with crossed_old (no landing hold)
                "steps_climbed": climbed, "steps_climbed_old": sum(asc_st["reach_old"] >= r_ for r_ in steps_r),
                "fell_old": asc_st["fell_old"], "body_contact_s": body_s, "trunk_contact_max_s": asc_st["trunk_max"] / rate,
                "body_contact_max_s": asc_st["body_max"] / rate,
                # secondary, never the gate: crossed, no fall, no speed fault, no CONTINUOUS contact >= 0.5 s
                "clean_cont": bool(crossed and not fell and not speed_fault and asc_st["body_max"] / rate < CLEAN_BODY_CONTACT_S),
                "outcome": outcome, "clean_success": outcome == "success", "yaw0": float(yaw0),
                "fall_cause": asc_st.get("fall_cause"), "fall_pitch_deg": asc_st.get("fall_pitch_deg"),
                "fall_roll_deg": asc_st.get("fall_roll_deg"), "fall_reach": asc_st.get("fall_reach"),
                "fall_t_s": asc_st.get("fall_t_s"), "first_body_geom": asc_st.get("first_body_geom"),
                "t_cross_s": None if asc_st["t_cross"] is None else asc_st["t_cross"] / rate,
                "command_vx": float(opts["command"][0]) if "command" in opts else None})
  if opts.get("video"):
    out["_frames_q"] = (opts.get("terrain"), frames_q)  # world too: terrain clips must be rendered on that terrain
  return out


def aggregate(eps):
  n_steps = sum(e["steps"] for e in eps)
  falls = sum(e["fell"] for e in eps)
  mg = eps[0]["mass"] * 9.81
  ok = [e for e in eps if np.isfinite(e["lin_err2"])]
  speed = np.mean([e["speed"] for e in ok]) if ok else 0
  r = {"episodes": len(eps), "falls_per_1000": falls / max(n_steps, 1) * 1000, "fell_frac": falls / len(eps),
       "lin_rmse": float(np.sqrt(np.mean([e["lin_err2"] for e in ok]))) if ok else float("nan"),
       "yaw_rmse": float(np.sqrt(np.mean([e["yaw_err2"] for e in ok]))) if ok else float("nan"),
       "mean_speed": float(speed), "power_W": float(np.mean([e["power"] for e in ok])) if ok else 0,
       "cot": float(np.mean([e["power"] for e in ok]) / (mg * speed)) if speed > 0.05 else None,
       "slip": float(np.nanmean([e["slip"] for e in ok])) if ok else float("nan"),
       "body_contact_frac": float(np.mean([e["body_contact"] for e in ok])) if ok else 0,
       "torque_sat_frac": float(np.mean([e["torque_sat_frac"] for e in eps])),
       "joint_limit_frac": float(np.mean([e["joint_limit_frac"] for e in eps])),
       "peak_tau_hip_thigh_calf": [float(np.max([e["peak_tau"][j] for e in eps for j in range(k, 12, 3)])) for k in range(3)],
       "peak_dq_hip_thigh_calf": [float(np.max([e["peak_dq"][j] for e in eps for j in range(k, 12, 3)])) for k in range(3)],
       "vel_limit_frac": float(np.mean([e["vel_limit_frac"] for e in eps])),
       "action_hf_frac": float(np.nanmean([e["action_hf_frac"] for e in eps]))}
  drift = [e["stand_drift_10s"] for e in eps if e["stand_drift_10s"] is not None]
  if drift:
    r["stand_drift_10s"] = float(np.median(drift))
  he = [e["hm_err_mae"] for e in eps if e.get("hm_err_mae") is not None]
  if he:
    r["hm_err_mae"] = float(np.mean(he))
    r["hm_hole_frac"] = float(np.mean([e["hm_hole_frac"] for e in eps if e.get("hm_hole_frac") is not None]))
  prog = [e["progress"] for e in eps if e["progress"] is not None]
  if prog:
    r["progress_median"] = float(np.median(prog))
  r["speed_fault_frac"] = float(np.mean([e.get("speed_fault", False) for e in eps]))
  from go2_mjx import subterrains as ST
  kinds = sorted({e.get("kind") for e in eps if e.get("kind") in ST.COURSE_CROSSED_R})
  for k in kinds:  # fixed courses (subterrains.COURSES): crossed = reached the course's end ring, upright
    ek = [e for e in eps if e.get("kind") == k]
    R = ST.COURSE_CROSSED_R[k]
    sfx = "" if len(kinds) == 1 else "_" + k.replace("unitree_", "")
    r["crossed" + sfx] = float(np.mean([e["reach"] >= R for e in ek]))
    r["crossed_no_speed_fault" + sfx] = float(np.mean([e["reach"] >= R and not e["speed_fault"] for e in ek]))
    r["episodes" + sfx] = len(ek)
    r["reach_median" + sfx] = float(np.median([e["reach"] for e in ek]))
    if k == "unitree_curbs":
      r["climbed_curb1"] = float(np.mean([e["reach"] >= 1.25 for e in ek]))
  return r


def wilson(k: int, n: int, z: float = 1.96):
  """Wilson score interval for k successes of n."""
  if n == 0:
    return (float("nan"), float("nan"))
  p = k / n
  den = 1 + z * z / n
  c_ = (p + z * z / (2 * n)) / den
  h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
  return (float(max(0.0, c_ - h)), float(min(1.0, c_ + h)))


def aggregate_ascent(eps):
  """Ascent-protocol cell (one world x collision variant): clean success with a Wilson CI, crossing under the new
  and the old fall rule on the same rollouts (+ discordant pairs for McNemar), steps climbed, outcome counts."""
  n = len(eps)
  k = sum(e["clean_success"] for e in eps)
  sc = np.array([e["steps_climbed"] for e in eps], float)
  boot = np.random.default_rng(0).choice(sc, (2000, n)).mean(1) if n else np.array([np.nan])
  outcomes = {}
  for e in eps:
    outcomes[e["outcome"]] = outcomes.get(e["outcome"], 0) + 1
  return {"n": n, "clean_success": k / max(n, 1), "clean_success_ci": wilson(k, n),
          "crossed_new": float(np.mean([e["crossed_new"] for e in eps])),
          "reached_new": float(np.mean([e["reached_new"] for e in eps])),
          "crossed_old": float(np.mean([e["crossed_old"] for e in eps])),
          "old_only": int(sum(e["crossed_old"] and not e["reached_new"] for e in eps)),
          "new_only": int(sum(e["reached_new"] and not e["crossed_old"] for e in eps)),
          "steps_climbed_mean": float(sc.mean()) if n else float("nan"),
          "steps_climbed_ci": (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))),
          "steps_climbed_old_mean": float(np.mean([e["steps_climbed_old"] for e in eps])) if n else float("nan"),
          "speed_fault_frac": float(np.mean([e["speed_fault"] for e in eps])),
          "fell_frac": float(np.mean([e["fell"] for e in eps])),
          "body_contact_s_mean": float(np.mean([e["body_contact_s"] for e in eps])),
          # secondary metrics; absent in older result files
          "body_contact_max_s_mean": float(np.mean([e.get("body_contact_max_s", np.nan) for e in eps])),
          "clean_cont": float(np.mean([e.get("clean_cont", np.nan) for e in eps])),
          "crossed_no_fall": float(np.mean([e["crossed_new"] and not e["fell"] and not e["speed_fault"] for e in eps])),
          "outcomes": outcomes}


def ascent_md(res):
  L = [f"# Ascent protocol: `{res['run']}`", "",
       f"Frontal approach (yaw k*90 deg +-10, heading hold), vx {res['vx']} m/s, height map **{res['hmap']}**, "
       f"physics variant **{res.get('physics_variant', 'nominal')}**, "
       f"{res['n']} episodes per cell, seeds {res.get('seed_base', 9000)}+e (paired across policies). Clean success = crossed and stood "
       f"{LANDING_HOLD_S:g} s on the landing, no speed fault, body contact < {CLEAN_BODY_CONTACT_S} s. "
       "Old rule = the legacy fall rule on the same rollouts.", "",
       "| world | collision | clean success [95% CI] | crossed | reached (new) | crossed (old) | old-only / new-only | "
       "steps climbed [95% CI] | speed fault | fell | outcomes |",
       "|---|---|---|---:|---:|---:|---|---|---:|---:|---|"]
  for c_ in res["cells"]:
    a = c_["agg"]
    lo, hi = a["clean_success_ci"]
    slo, shi = a["steps_climbed_ci"]
    oc = ", ".join(f"{k} {v}" for k, v in sorted(a["outcomes"].items(), key=lambda kv: -kv[1]))
    L.append(f"| {c_['world']} | {c_['collision']} | **{a['clean_success']:.2f}** [{lo:.2f}, {hi:.2f}] | "
             f"{a['crossed_new']:.2f} | {a['reached_new']:.2f} | {a['crossed_old']:.2f} | {a['old_only']} / {a['new_only']} | "
             f"{a['steps_climbed_mean']:.2f} [{slo:.2f}, {shi:.2f}] | {a['speed_fault_frac']:.2f} | {a['fell_frac']:.2f} | {oc} |")
  return "\n".join(L) + "\n"


def run_ascent(a, run, exp, cfg):
  """--ascent / --descent: the stair ascent / descent protocol."""
  env_cfg = cfg.get("env_config", {})
  hmap = a.hmap or ("perfect" if env_cfg.get("clean_actor_map") else "lidar")
  sfx = "" if abs(a.tread - 0.28) < 1e-6 else "_t22"
  worlds = [f"eval_asc{h}{sfx}" for h in a.ascent] + [f"eval_desc{h}{sfx}" for h in a.descent]
  reprs = ["box", "hfield"] if a.repr == "both" else [a.repr]
  colls = ["full", "feet_only"] if a.collision == "both" else [a.collision]
  jobs, keys = [], []
  for w in worlds:
    for rp in reprs:
      wname = w + ("_boxes" if rp == "box" else "")
      for cl in colls:
        var = (f"feet_only_collision+{a.terrain_variant}" if a.terrain_variant != "nominal" else "feet_only_collision") \
            if cl == "feet_only" else a.terrain_variant
        for e in range(a.n_asc):
          jobs.append((str(exp), var, f"asc_{wname}_{cl}", a.seed_base + e,
                       {"break_permutation": a.break_permutation, "hmap": hmap, "terrain": wname,
                        "command": [a.fixed_vx, 0.0, 0.0], "face": True, "heading_hold": True, "ascent": True,
                        "map_delay_s": a.map_delay_s, "stop_on_cross": not a.no_stop,
                        "hold_phase": a.hold_phase, "recrop": a.recrop, "content_lag_s": a.content_lag_s,
                        "map_offset": [float(v) for v in a.map_offset.split(",")],
                        "fall_rule": a.fall_rule, "zref": a.zref,
                        "video": a.video and e < 2}))
        keys.append((wname, cl))
  ctx = mp.get_context("spawn")
  with ctx.Pool(a.workers) as pool:
    eps = pool.map(episode, jobs, chunksize=1)
  clips = [e.pop("_frames_q") for e in eps if "_frames_q" in e]
  res = {"run": str(run), "hmap": hmap, "vx": a.fixed_vx, "n": a.n_asc, "tread": a.tread, "protocol": "ascent-v2",
         "physics_variant": a.terrain_variant, "seed_base": a.seed_base, "map_delay_s": a.map_delay_s,
         "stop_on_cross": not a.no_stop, "hold_phase": a.hold_phase, "recrop": a.recrop,
         "content_lag_s": a.content_lag_s, "map_offset": a.map_offset, "fall_rule": a.fall_rule, "zref": a.zref,
         "break_permutation": a.break_permutation, "cells": []}
  for wname, cl in keys:
    ce = [e for e in eps if e["cmd"] == f"asc_{wname}_{cl}"]
    res["cells"].append({"world": wname, "collision": cl, "agg": aggregate_ascent(ce),
                         "episodes": [{k: e[k] for k in ("seed", "clean_success", "crossed_new", "reached_new", "crossed_old",
                                                          "steps_climbed", "steps_climbed_old", "outcome", "speed_fault",
                                                          "fell", "fell_old", "body_contact_s", "body_contact_max_s",
                                                          "clean_cont", "yaw0", "hm_unknown_frac", "hm_unknown_max",
                                                          "fall_cause", "fall_pitch_deg", "fall_roll_deg", "fall_reach", "first_body_geom", "t_cross_s",
                                                          "fall_t_s", "map_shift_xy_mean", "speed")}
                                      for e in ce]})
  stem = run / f"sim2sim_ascent{a.tag}"
  Path(f"{stem}.json").write_text(json.dumps(res, indent=2, default=float))
  md = ascent_md(res)
  Path(f"{stem}.md").write_text(md)
  print(md)
  if clips:
    render(exp, clips, run / f"sim2sim_ascent{a.tag}.mp4")


def render(export_dir: Path, clips, path: Path):
  """clips: [(world or None, [qpos, ...]), ...]; each clip is drawn in its own world (eval worlds are fixed)."""
  import mediapy
  ff = Path(sys.executable).parent / "ffmpeg"
  if ff.exists():
    mediapy.set_ffmpeg(str(ff))
  else:
    try:  # hosts without a system ffmpeg: imageio-ffmpeg's bundled binary
      import imageio_ffmpeg
      mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    except ImportError:
      pass
  frames, sims = [], {}
  for world, qs in clips:
    if world not in sims:
      sims[world] = SimGo2({}, 0, terrain=world)
    m, d = sims[world].m, sims[world].d
    with mujoco.Renderer(m, 360, 640) as r:
      for q in qs:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera="track")
        frames.append(r.render())
  try:
    mediapy.write_video(str(path), frames, fps=25)
  except Exception as e:  # noqa: BLE001  (video is optional; metrics are already written)
    print("WARNING: video not written:", e)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("run", type=Path)
  p.add_argument("--variants", nargs="*", default=list(VARIANTS))
  p.add_argument("--episodes", type=int, default=8)
  p.add_argument("--terrain", default=None, help="also run an eval world (e.g. eval_rough) for rough policies")
  p.add_argument("--break_permutation", action="store_true", help="negative control: skip the SDK<->sim permutation")
  p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
  p.add_argument("--tag", default="")
  p.add_argument("--terrain_vx", type=float, default=None, help="fixed forward command on terrain (default U(0.3, 1.0))")
  p.add_argument("--terrain_only", action="store_true", help="only the terrain worlds (no variants, no pushes); use with --tag")
  p.add_argument("--extra_terrain", nargs="*", default=[], help="more eval worlds, reported separately (e.g. eval_curbs)")
  p.add_argument("--terrain_variant", default="nominal", choices=list(ALL_VARIANTS), help="model variant for terrain episodes")
  p.add_argument("--hmap", choices=["lidar", "perfect", "lidar_gtfill", "lidar_nearest", "lidar_nodrift", "lidar_nonoise",
                                    "perfect_lag", "blind", "lidar_cl", "lidar_clm"], default=None,
                 help="height-map policies: simulated LiDAR + go2_deploy.elevation_map, or training's clean map "
                      "(default: lidar; in the ascent protocol, perfect for clean_actor_map teachers)")
  # stair ascent / descent protocol; replaces the default suite when given
  p.add_argument("--ascent", type=lambda s: [int(x) for x in s.split(",") if x], default=[],
                 help="ascent courses by riser cm, e.g. 10,13,15,17,20")
  p.add_argument("--descent", type=lambda s: [int(x) for x in s.split(",") if x], default=[],
                 help="descent courses by riser cm (guardrails)")
  p.add_argument("--tread", type=float, default=0.28, choices=[0.28, 0.22])
  p.add_argument("--n_asc", type=int, default=100, help="episodes per (world, collision) cell")
  p.add_argument("--hold_phase", choices=["fixed", "random"], default="fixed", help="map refresh phase")
  p.add_argument("--recrop", action="store_true", help="query / refresh the policy map every policy step")
  p.add_argument("--content_lag_s", type=float, default=0.0, help="lidar_cl / lidar_clm: scan arrival delay (s)")
  p.add_argument("--fall_rule", default="default", choices=["default", "tip_low"],
                 help="ascent fall rule; tip_low drops the trunk-contact rule")
  p.add_argument("--zref", default="none", choices=["none", "feet"],
                 help="feet: re-zero the map height at the stance feet each step")
  p.add_argument("--map_offset", default="0,0,0", help="perfect map static offset dx,dy,dz in m (yaw frame)")
  p.add_argument("--no_stop", action="store_true",
                 help="diagnostic: keep the walking command after crossing instead of stopping on the landing")
  p.add_argument("--map_delay_s", type=float, default=0.0,
                 help="--hmap perfect only: serve the clean map this many seconds late (on top of the 10 Hz hold)")
  p.add_argument("--seed_base", type=int, default=9000,
                 help="ascent protocol episode seeds are seed_base + e")
  p.add_argument("--fixed_vx", type=float, default=0.5)
  p.add_argument("--repr", choices=["box", "hfield", "both"], default="box", help="stairs as box geoms or the hfield")
  p.add_argument("--collision", choices=["full", "feet_only", "both"], default="full",
                 help="full menagerie leg collisions, or feet only (training's physics)")
  p.add_argument("--video", action="store_true", help="ascent protocol: render 2 episodes per cell")
  a = p.parse_args()
  run = a.run.resolve()
  exp = run / "exported"
  assert (exp / "deploy.yaml").exists(), f"run tools/export_onnx.py {run} first"
  cfg = json.loads((run / "config.json").read_text())
  if a.ascent or a.descent:
    run_ascent(a, run, exp, cfg)
    return
  a.hmap = a.hmap or "lidar"
  is_rough = cfg["env"] == "Go2JoystickRough"
  terrain = a.terrain or ("eval_rough" if is_rough else None)
  if a.terrain_only:
    a.variants = []
  tag = a.tag or ("_negctrl" if a.break_permutation else "")
  base_opts = {"break_permutation": a.break_permutation, "hmap": a.hmap}

  jobs = []
  for v in a.variants:
    for cn in COMMAND_SETS:
      for e in range(a.episodes):
        jobs.append((str(exp), v, cn, 1000 * e + list(COMMAND_SETS).index(cn), dict(base_opts, video=(v == "nominal" and e == 0 and cn in ("fwd_1.0", "yaw_+1", "stand")))))
  for e in range(0 if a.terrain_only else a.episodes):  # push recovery at fwd 0.5 m/s: 3 pushes (5 / 10 / 15 s), training-max and 3x
    jobs.append((str(exp), "nominal", "push", 7000 + e, dict(base_opts, command=[0.5, 0, 0], push_at=[5 + STAND_S, 10 + STAND_S, 15 + STAND_S], push_mag=1.0, video=(e == 0))))
    jobs.append((str(exp), "nominal", "push3x", 7500 + e, dict(base_opts, command=[0.5, 0, 0], push_at=[5 + STAND_S, 10 + STAND_S, 15 + STAND_S], push_mag=3.0)))
  worlds = ([terrain] if terrain else []) + [w for w in a.extra_terrain if w != terrain]
  for w in worlds:
    for e in range(4 * a.episodes):
      rng = np.random.default_rng(9000 + e)
      jobs.append((str(exp), a.terrain_variant, f"terrain_{w}", 9000 + e,
                   dict(base_opts, terrain=w, command=[a.terrain_vx if a.terrain_vx else float(rng.uniform(0.3, 1.0)), 0, 0],
                        video=(e < 2 and w == terrain))))
  ctx = mp.get_context("spawn")
  with ctx.Pool(a.workers) as pool:
    eps = pool.map(episode, jobs, chunksize=1)

  clips = [e.pop("_frames_q") for e in eps if "_frames_q" in e]
  res = {"run": str(run), "onnx": str(exp / "policy.onnx"), "physics_dt": PHYS_DT, "model": "menagerie go2.xml + scene.xml",
         "break_permutation": a.break_permutation, "variants": {}, "push": None, "terrain": None, "hmap": a.hmap}
  for v in a.variants:
    res["variants"][v] = {"sets": {cn: aggregate([e for e in eps if e["variant"] == v and e["cmd"] == cn]) for cn in COMMAND_SETS}}
    allv = [e for e in eps if e["variant"] == v and e["cmd"] in COMMAND_SETS]
    moving = [e for e in allv if e["cmd"] != "stand"]
    s = aggregate(allv)
    s["lin_rmse"] = aggregate(moving)["lin_rmse"]
    s["yaw_rmse"] = aggregate(moving)["yaw_rmse"]
    s["stand_drift_10s"] = res["variants"][v]["sets"]["stand"].get("stand_drift_10s")
    res["variants"][v]["summary"] = s
  if not a.terrain_only:
    res["push"] = aggregate([e for e in eps if e["cmd"] == "push"])
    res["push3x"] = aggregate([e for e in eps if e["cmd"] == "push3x"])
  if terrain:
    res["terrain"] = {"world": terrain, **aggregate([e for e in eps if e["cmd"] == f"terrain_{terrain}"])}
  res["extra_terrains"] = {w: {"world": w, **aggregate([e for e in eps if e["cmd"] == f"terrain_{w}"])}
                           for w in worlds if w != terrain}

  # gates vs the run's MJX eval at the same damping: eval_flat_jd0.1.json if present, else eval_flat.json
  ref = next((f for f in (run / f"eval_flat_jd{UNITREE_DAMPING:g}.json", run / "eval_flat.json") if f.exists()), None)
  mjx = json.loads(ref.read_text())["summary"] if ref else None
  res["mjx_eval_file"] = ref.name if ref else None
  nom = res["variants"].get("nominal", {}).get("summary")
  if nom:
    g = {"falls_per_1000": nom["falls_per_1000"] <= GATES["falls_per_1000"],
         "torque_sat_frac": nom["torque_sat_frac"] < GATES["torque_sat_frac"],
         "joint_limit_frac": nom["joint_limit_frac"] < GATES["joint_limit_frac"],
         "vel_limit_frac": nom["vel_limit_frac"] < GATES["vel_limit_frac"],
         "lin_rmse_abs": nom["lin_rmse"] <= GATES["lin_rmse_abs"]}
    if mjx:
      res["mjx_eval"] = mjx
      g["lin_rmse_ratio"] = nom["lin_rmse"] <= GATES["lin_rmse_ratio"] * mjx["lin_rmse"]
    res["gates"], res["gates_pass"] = g, all(g.values())

  stem = run / f"sim2sim{tag}"
  Path(f"{stem}.json").write_text(json.dumps(res, indent=2, default=float))
  md = to_md(res)
  Path(f"{stem}.md").write_text(md)
  print(md)
  if clips:
    render(exp, clips, run / f"sim2sim{tag}.mp4")


def course_md(t):
  """Fixed-course metrics (subterrains.COURSES) of one terrain aggregate, for the markdown summary."""
  out = ""
  if "crossed" in t:
    out += (f", **crossed both curbs {t['crossed']:.2f}** (without a speed fault {t['crossed_no_speed_fault']:.2f}), "
            f"climbed curb 1 {t['climbed_curb1']:.2f}")
  for k in sorted(x[len("crossed_"):] for x in t if x.startswith("crossed_") and not x.startswith("crossed_no_")):
    if f"crossed_{k}" in t:
      out += (f", **{k.replace('_', ' ')} crossed {t[f'crossed_{k}']:.2f}** (without a speed fault "
              f"{t[f'crossed_no_speed_fault_{k}']:.2f}, {t[f'episodes_{k}']} ep.)")
  return out


def to_md(r):
  cols = ["falls_per_1000", "lin_rmse", "yaw_rmse", "mean_speed", "cot", "torque_sat_frac", "joint_limit_frac",
          "peak_tau_hip_thigh_calf", "peak_dq_hip_thigh_calf", "vel_limit_frac", "action_hf_frac", "slip", "body_contact_frac", "stand_drift_10s"]
  fmt = lambda v: "—" if v is None else (" / ".join(f"{x:.1f}" for x in v) if isinstance(v, list) else f"{v:.3g}")
  L = [f"# Sim-to-sim: `{r['run']}`", "",
       f"ONNX policy in CPU MuJoCo ({r['model']}, {r['physics_dt'] * 1e3:.0f} ms), LowState/LowCmd interface, SDK joint order,",
       "PD at the physics rate clamped to the Go2 torque limits, 10 ms action latency (unless the variant says otherwise),",
       "training observation noise, 1 s stand phase. Tracking metrics exclude the first second and the stand set.",
       f"break_permutation (negative control): **{r['break_permutation']}**", "",
       "| variant | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
  for v, d in r["variants"].items():
    L.append(f"| {v} | " + " | ".join(fmt(d["summary"].get(k)) for k in cols) + " |")
  if r.get("mjx_eval"):
    mj = r["mjx_eval"]
    L.append("| *MJX eval (training sim)* | " + " | ".join(fmt(mj.get(k)) if k in ("falls_per_1000", "lin_rmse", "yaw_rmse", "stand_drift_10s", "cot") else "" for k in cols) + " |")
  if r.get("push"):
    L += ["", f"Push recovery (fwd 0.5 m/s, 3 training-profile pushes per episode): training max (mag 1): fell "
          f"{r['push']['fell_frac']:.2f} of {r['push']['episodes']}; 3x training max: fell {r['push3x']['fell_frac']:.2f} of {r['push3x']['episodes']}."]
  if r.get("terrain"):
    t = r["terrain"]
    L.append(f"Terrain `{t['world']}` (fwd 0.3-1.0 m/s, {t['episodes']} episodes): falls/1000 {t['falls_per_1000']:.2f}, "
             f"fell {t['fell_frac']:.2f}, progress median {t.get('progress_median', float('nan')):.2f}, body contact {t['body_contact_frac']:.3f}"
             + course_md(t) + f", speed fault {t['speed_fault_frac']:.2f}.")
    if t.get("hm_err_mae") is not None:
      L.append(f"Height map: **{r.get('hmap')}** (LiDAR chain error vs the clean map: mean |dh| {t['hm_err_mae']:.3f} m, "
               f"unknown cells {t['hm_hole_frac']:.2f}).")
  for w, t in (r.get("extra_terrains") or {}).items():
    L.append(f"Terrain `{w}` (fwd 0.3-1.0 m/s, {t['episodes']} episodes): fell {t['fell_frac']:.2f}, speed fault "
             f"{t['speed_fault_frac']:.2f}" + course_md(t) + ".")
  if "gates" in r:
    L += ["", "Gates: " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in r["gates"].items()) + f" -> **{'PASS' if r['gates_pass'] else 'FAIL'}**"]
  L += ["", "Per command set (nominal):", "", "| set | " + " | ".join(cols[:6]) + " |", "|---|" + "---:|" * 6]
  for cn, s in r["variants"].get("nominal", {"sets": {}})["sets"].items():
    L.append(f"| {cn} | " + " | ".join(fmt(s.get(k)) for k in cols[:6]) + " |")
  return "\n".join(L) + "\n"


if __name__ == "__main__":
  main()
