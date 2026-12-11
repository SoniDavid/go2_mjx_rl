"""Go2 sensor models: what the real robot measures, computed from `mjx.Data` (or `mujoco.MjData`).

Every reader is a pure JAX function, so it works under `jax.jit` / `jax.vmap` inside an MJX env.
All arrays are in **sim joint/foot order** (see go2_constants). Real-robot sources, per reader:

| reader               | Go2 source (unitree_go LowState)                         | availability |
|----------------------|-----------------------------------------------------------|--------------|
| imu()                | imu_state.{quaternion, gyroscope, accelerometer}          | all variants |
| joints()             | motor_state[0:12].{q, dq, tau_est}  (SDK order!)          | all variants |
| foot_normal_force()  | foot_force[4]  (raw, uncalibrated pressure counts)        | EDU only     |
| height_map()         | elevation map built from the 4D LiDAR (L1/L2) point cloud | needs mapping pipeline on the robot |
| privileged()         | none -- simulator ground truth, critic only               | sim only     |

The front camera (`front_camera` in the MJCF) is for rendering only, not an observation.
"""

import dataclasses
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from . import go2_constants as c


# Configs
@dataclass(frozen=True)
class HeightGridCfg:
  """Yaw-aligned grid around the base: 1.2 x 0.8 m at 0.1 m (13 x 9 cells), shifted forward because the
  LiDAR sits on the chin and looks forward-down."""

  x_range: tuple = (-0.5, 0.7)
  y_range: tuple = (-0.4, 0.4)
  resolution: float = 0.1
  nominal_base_height: float = 0.30  # subtracted so flat ground at standing height reads ~0
  clip: float = 1.0

  def points(self) -> np.ndarray:
    xs = np.arange(self.x_range[0], self.x_range[1] + 1e-6, self.resolution)
    ys = np.arange(self.y_range[0], self.y_range[1] + 1e-6, self.resolution)
    X, Y = np.meshgrid(xs, ys, indexing="ij")  # (nx, ny), x-major
    return np.stack([X.ravel(), Y.ravel()], axis=-1).astype(np.float32)

  @property
  def shape(self) -> tuple:
    nx = int(round((self.x_range[1] - self.x_range[0]) / self.resolution)) + 1
    ny = int(round((self.y_range[1] - self.y_range[0]) / self.resolution)) + 1
    return (nx, ny)


@dataclass(frozen=True)
class FootForceCfg:
  """Go2 `foot_force` is a raw int16 from an air-pressure pad. Scale and offset are NOT published and
  drift between feet and robots -> calibrate on the robot, randomise in sim. Policies should
  consume the thresholded contact bit, not raw counts."""

  counts_per_newton: float = 1.0  # UNCALIBRATED placeholder -- measure on the robot
  offset_counts: float = 0.0
  gain_dr: tuple = (0.7, 1.3)  # per-episode, per-foot multiplicative
  offset_dr: tuple = (-5.0, 5.0)  # per-episode, per-foot additive (counts)
  noise_counts: float = 2.0  # per-step uniform
  contact_threshold_newton: float = 10.0  # > |offset_dr| + noise, << ~35 N per foot when standing


@dataclass(frozen=True)
class ElevationNoiseCfg:
  """Elevation-map imperfections (LiDAR + mapping), applied to `height_map` output."""

  cell_noise: float = 0.02  # m, per-step uniform per cell
  offset_dr: float = 0.03  # m, per-episode vertical offset (map drift / base height error)
  hole_prob: float = 0.05  # per-cell dropout probability (occlusion, no returns)
  hole_value: float = 0.0  # what a missing cell reads (0 == "flat at nominal height")
  update_period_steps: int = 5  # policy steps between map updates (50 Hz policy, ~10 Hz LiDAR)


# Index lookup (done once on the host, from the MjModel)
def _sensor_slice(m: mujoco.MjModel, name: str) -> np.ndarray:
  sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name)
  if sid < 0:
    raise KeyError(f"sensor {name!r} not in model")
  adr, dim = m.sensor_adr[sid], m.sensor_dim[sid]
  return np.arange(adr, adr + dim)


@dataclass(frozen=True)
class Go2Sensors:
  """Holds static indices and the terrain array; methods are pure functions of `data`."""

  imu_quat: np.ndarray
  imu_gyro: np.ndarray
  imu_acc: np.ndarray
  base_pos: np.ndarray
  base_linvel: np.ndarray
  base_local_linvel: np.ndarray
  foot_pos: np.ndarray  # (4, 3)
  foot_linvel: np.ndarray  # (4, 3)
  foot_contact: np.ndarray  # (4, 4): found, fn, ft1, ft2
  hfield: jax.Array | None  # (nrow, ncol) surface height in metres (already * zmax + geom z)
  hfield_size: tuple  # (rx, ry)
  grid: HeightGridCfg = field(default_factory=HeightGridCfg)
  total_mass: float = 15.2
  # None: foot force from the contact sensors. Else (foot geom ids, static-geom mask, cone 0/1): from the contact
  # solution, for box terrain, where pure-JAX MJX can't match sensors by body.
  contact_feet: tuple | None = None

  def with_contact_feet(self, m: mujoco.MjModel) -> "Go2Sensors":
    """Same sensors, but foot_normal_force() reads the MJX contact solution (any static geom: floor or boxes)."""
    feet = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in c.FEET_GEOMS])
    static = np.asarray(m.geom_bodyid == 0)
    return dataclasses.replace(self, contact_feet=(feet, static, int(m.opt.cone)))

  @classmethod
  def from_model(cls, m: mujoco.MjModel, grid: HeightGridCfg = HeightGridCfg(),
                 surface: np.ndarray | None = None) -> "Go2Sensors":
    """`surface`: true terrain heights (nrow, ncol) on the hfield's nodes, when part of the terrain is built from
    box geoms and the hfield under them was lowered (terrain.grid_slabs). None reads the hfield itself."""
    s = lambda n: _sensor_slice(m, n)
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, c.FLOOR_GEOM)
    hfield, size = None, (0.0, 0.0)
    if m.geom_type[floor] == mujoco.mjtGeom.mjGEOM_HFIELD:
      hid = m.geom_dataid[floor]
      nrow, ncol = m.hfield_nrow[hid], m.hfield_ncol[hid]
      rx, ry, zmax, _ = m.hfield_size[hid]
      adr = m.hfield_adr[hid]
      raw = np.asarray(m.hfield_data[adr : adr + nrow * ncol]).reshape(nrow, ncol)
      hfield = jnp.asarray(m.geom_pos[floor, 2] + raw * zmax if surface is None else surface, dtype=jnp.float32)
      size = (float(rx), float(ry))
    return cls(
        imu_quat=s(c.SENSOR_IMU_QUAT),
        imu_gyro=s(c.SENSOR_IMU_GYRO),
        imu_acc=s(c.SENSOR_IMU_ACC),
        base_pos=s(c.SENSOR_BASE_POS),
        base_linvel=s(c.SENSOR_BASE_LINVEL),
        base_local_linvel=s(c.SENSOR_BASE_LOCAL_LINVEL),
        foot_pos=np.stack([s(n) for n in c.SENSOR_FOOT_POS]),
        foot_linvel=np.stack([s(n) for n in c.SENSOR_FOOT_LINVEL]),
        foot_contact=np.stack([s(n) for n in c.SENSOR_FOOT_CONTACT]),
        hfield=hfield,
        hfield_size=size,
        grid=grid,
        total_mass=float(np.sum(m.body_mass)),
    )

  # --- IMU -------------------------------------------------------------------------------------
  def imu(self, data) -> dict:
    sd = jnp.asarray(data.sensordata)
    return {"quat": sd[self.imu_quat], "gyro": sd[self.imu_gyro], "acc": sd[self.imu_acc]}

  # --- joint encoders --------------------------------------------------------------------------
  def joints(self, data) -> dict:
    return {
        "q": jnp.asarray(data.qpos)[7:19],
        "dq": jnp.asarray(data.qvel)[6:18],
        "tau": jnp.asarray(data.actuator_force)[:12],
    }

  # --- foot force pads -------------------------------------------------------------------------
  def foot_normal_force(self, data) -> jax.Array:
    """True normal contact force per foot (N), >= 0. Sim truth behind `foot_force`."""
    if self.contact_feet is not None:
      return self._foot_normal_force_contacts(data)
    sd = jnp.asarray(data.sensordata)
    fc = sd[self.foot_contact]  # (4, 4)
    return jnp.where(fc[:, 0] > 0, jnp.abs(fc[:, 1]), 0.0)

  def _foot_normal_force_contacts(self, data) -> jax.Array:
    """Per foot, the normal force of its strongest contact with a static geom: the contact sensor's maxforce
    semantics, rebuilt from the contact solution. Pure-JAX MJX only."""
    feet, static, cone = self.contact_feet
    con = data._impl.contact
    efc = data._impl.efc_force
    nfc = efc.shape[0]
    adr = con.efc_address  # (ncon,), -1 = not in the constraint set
    dim = con.dim
    k = jnp.arange(10)
    rows = efc[jnp.clip(adr[:, None] + k[None], 0, nfc - 1)]  # (ncon, 10)
    if cone == 0:  # pyramidal: normal = sum of the 2*(dim-1) pyramid rows; tangent_i = (r_2i - r_2i+1) * mu_i
      n_rows = jnp.where(dim == 1, 1, 2 * (dim - 1))
      fn = jnp.sum(jnp.where(k[None] < n_rows[:, None], rows, 0.0), axis=1)
      mu = con.friction
      t1 = jnp.where(dim >= 3, (rows[:, 0] - rows[:, 1]) * mu[:, 0], 0.0)
      t2 = jnp.where(dim >= 3, (rows[:, 2] - rows[:, 3]) * mu[:, 1], 0.0)
    else:  # elliptic: rows are (normal, tangent1, tangent2, ...)
      fn = rows[:, 0]
      t1 = jnp.where(dim >= 3, rows[:, 1], 0.0)
      t2 = jnp.where(dim >= 3, rows[:, 2], 0.0)
    valid = adr >= 0
    fn = jnp.where(valid, fn, 0.0)
    fmag = jnp.where(valid, jnp.sqrt(fn**2 + t1**2 + t2**2), -1.0)
    g = con.geom  # (ncon, 2)
    static = jnp.asarray(static)
    other_static = jnp.stack([static[g[:, 1]], static[g[:, 0]]], axis=1)  # (ncon, 2): is the OTHER geom static
    feet = jnp.asarray(feet)
    match = jnp.any((g[None, :, :] == feet[:, None, None]) & other_static[None], axis=-1)  # (4, ncon)
    best = jnp.argmax(jnp.where(match, fmag[None], -2.0), axis=1)  # (4,)
    return jnp.where(jnp.any(match & valid[None], axis=1), jnp.abs(fn[best]), 0.0)

  # --- terrain ---------------------------------------------------------------------------------
  def terrain_height(self, xy: jax.Array) -> jax.Array:
    """Bilinear surface height at world xy (..., 2). Flat plane -> 0."""
    if self.hfield is None:
      return jnp.zeros(xy.shape[:-1])
    rx, ry = self.hfield_size
    nrow, ncol = self.hfield.shape
    u = (xy[..., 0] + rx) / (2 * rx) * (ncol - 1)
    v = (xy[..., 1] + ry) / (2 * ry) * (nrow - 1)
    u = jnp.clip(u, 0.0, ncol - 1.000001)
    v = jnp.clip(v, 0.0, nrow - 1.000001)
    c0, r0 = jnp.floor(u).astype(jnp.int32), jnp.floor(v).astype(jnp.int32)
    fu, fv = u - c0, v - r0
    h = self.hfield
    h00, h01 = h[r0, c0], h[r0, c0 + 1]
    h10, h11 = h[r0 + 1, c0], h[r0 + 1, c0 + 1]
    return (1 - fv) * ((1 - fu) * h00 + fu * h01) + fv * ((1 - fu) * h10 + fu * h11)

  def height_map(self, data) -> jax.Array:
    """Elevation-map crop around the base, flattened x-major: base_z - terrain_z - nominal height, clipped.
    Positive means ground below nominal (a step down), negative ground above it (an obstacle)."""
    sd = jnp.asarray(data.sensordata)
    base = sd[self.base_pos]
    q = sd[self.imu_quat]
    yaw = jnp.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    cy, sy = jnp.cos(yaw), jnp.sin(yaw)
    pts = jnp.asarray(self.grid.points())
    world_xy = base[:2] + jnp.stack([cy * pts[:, 0] - sy * pts[:, 1], sy * pts[:, 0] + cy * pts[:, 1]], -1)
    hm = base[2] - self.terrain_height(world_xy) - self.grid.nominal_base_height
    return jnp.clip(hm, -self.grid.clip, self.grid.clip)

  def lidar_occlusion(self, data, n_samples: int = 10, tol: float = 0.01) -> jax.Array:
    """Cells of the height-map grid hidden from the chin LiDAR (one scan, no map memory): the segment from the
    sensor to the cell's surface point passes below the terrain somewhere. On stairs going up this hides the treads
    above the sensor; behind an edge going down it hides the floor. Returns a bool (nx*ny,) mask, True = occluded."""
    sd = jnp.asarray(data.sensordata)
    base = sd[self.base_pos]
    q = sd[self.imu_quat]
    w, x, y, z = q[0], q[1], q[2], q[3]
    Rm = jnp.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    sensor = base + Rm @ jnp.asarray(c.LIDAR_MOUNT_POS)
    yaw = jnp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    cy, sy = jnp.cos(yaw), jnp.sin(yaw)
    pts = jnp.asarray(self.grid.points())
    xy = base[:2] + jnp.stack([cy * pts[:, 0] - sy * pts[:, 1], sy * pts[:, 0] + cy * pts[:, 1]], -1)
    target = jnp.concatenate([xy, self.terrain_height(xy)[:, None]], -1)  # (N, 3)
    t = jnp.linspace(0.05, 0.95, n_samples)
    seg = sensor[None, None] + t[None, :, None] * (target - sensor)[:, None]  # (N, S, 3)
    ground = self.terrain_height(seg[..., :2].reshape(-1, 2)).reshape(seg.shape[:2])
    return jnp.any(ground > seg[..., 2] + tol, axis=-1)

  # --- privileged (critic only) ----------------------------------------------------------------
  def privileged(self, data) -> dict:
    sd = jnp.asarray(data.sensordata)
    base = sd[self.base_pos]
    return {
        "base_local_linvel": sd[self.base_local_linvel],
        "base_linvel_world": sd[self.base_linvel],
        "base_height": base[2] - self.terrain_height(base[:2]),
        "foot_pos_world": sd[self.foot_pos],
        "foot_linvel_world": sd[self.foot_linvel],
        "foot_force_norm": self.foot_normal_force(data) / (self.total_mass * c.GRAVITY),
    }


# Pure helpers
def projected_gravity(quat: jax.Array) -> jax.Array:
  """Unit gravity direction in the IMU/body frame from a wxyz quaternion (body->world).
  Level and upright -> (0, 0, -1). Real robot: same formula on imu_state.quaternion."""
  w, x, y, z = quat[0], quat[1], quat[2], quat[3]
  # R^T @ (0, 0, -1)  ==  -(third row of R)
  return -jnp.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def foot_force_raw(normal_force: jax.Array, key: jax.Array, gain: jax.Array, offset: jax.Array,
                   cfg: FootForceCfg = FootForceCfg()) -> jax.Array:
  """Simulated `LowState.foot_force` counts (int16 range) from the true normal force."""
  noise = jax.random.uniform(key, normal_force.shape, minval=-cfg.noise_counts, maxval=cfg.noise_counts)
  raw = gain * cfg.counts_per_newton * normal_force + cfg.offset_counts + offset + noise
  return jnp.clip(jnp.round(raw), -32768, 32767)


def sample_foot_force_dr(key: jax.Array, cfg: FootForceCfg = FootForceCfg()) -> tuple:
  """Per-episode, per-foot calibration error (gain, offset)."""
  k1, k2 = jax.random.split(key)
  gain = jax.random.uniform(k1, (4,), minval=cfg.gain_dr[0], maxval=cfg.gain_dr[1])
  offset = jax.random.uniform(k2, (4,), minval=cfg.offset_dr[0], maxval=cfg.offset_dr[1])
  return gain, offset


def foot_contact_from_raw(raw: jax.Array, cfg: FootForceCfg = FootForceCfg()) -> jax.Array:
  """Contact bit as the robot would compute it: raw counts above the calibrated threshold."""
  thr = cfg.counts_per_newton * cfg.contact_threshold_newton + cfg.offset_counts
  return (raw > thr).astype(jnp.float32)


def corrupt_height_map(hm: jax.Array, key: jax.Array, episode_offset: jax.Array,
                       cfg: ElevationNoiseCfg = ElevationNoiseCfg(), clip: float = 1.0) -> jax.Array:
  """Per-step cell noise + per-episode offset + random holes."""
  k1, k2 = jax.random.split(key)
  noisy = hm + episode_offset + jax.random.uniform(k1, hm.shape, minval=-cfg.cell_noise, maxval=cfg.cell_noise)
  holes = jax.random.bernoulli(k2, cfg.hole_prob, hm.shape)
  return jnp.clip(jnp.where(holes, cfg.hole_value, noisy), -clip, clip)


def corrupt_height_map_masked(hm: jax.Array, key: jax.Array, episode_offset: jax.Array, invalid: jax.Array,
                              cfg: ElevationNoiseCfg = ElevationNoiseCfg(), clip: float = 1.0) -> tuple:
  """`corrupt_height_map` plus a validity mask: random holes and `invalid` cells (e.g. occluded) read
  `cfg.hole_value` and are 0 in the mask. Returns (map, valid)."""
  k1, k2 = jax.random.split(key)
  noisy = hm + episode_offset + jax.random.uniform(k1, hm.shape, minval=-cfg.cell_noise, maxval=cfg.cell_noise)
  holes = jax.random.bernoulli(k2, cfg.hole_prob, hm.shape) | invalid
  return jnp.clip(jnp.where(holes, cfg.hole_value, noisy), -clip, clip), (~holes).astype(jnp.float32)


def hold_update(prev: jax.Array, new: jax.Array, step: jax.Array, period: int) -> jax.Array:
  """Sample-and-hold: the map only refreshes every `period` policy steps (LiDAR/mapping rate)."""
  return jnp.where(step % period == 0, new, prev)
