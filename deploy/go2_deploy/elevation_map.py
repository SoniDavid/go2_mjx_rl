"""Robot-side elevation map: LiDAR points + odometry -> the policy's `height_map` observation.

The policy was trained on (src/go2_mjx/sensors.py HeightGridCfg / height_map):
  13 x 9 yaw-aligned points around the IMU, x in [-0.5, 0.7] m, y in [-0.4, 0.4] m, 0.1 m apart, x-major;
  value = z_imu - z_ground - 0.30, clipped to +-1 m; a missing cell reads 0 (training holes, 5 %);
  refreshed at ~10 Hz (sample-and-hold every 5 policy steps).

It rebuilds that from chin-LiDAR clouds (`utlidar/cloud`, LiDAR frame), the IMU attitude and an odometry position,
fused into a rolling 5 cm grid in the odom frame. Cells under the hind legs come from memory, hence the odometry.

numpy only. Python >= 3.8.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# unitree_ros go2_description.urdf: link "radar" relative to "base"; IMU link relative to "base"
LIDAR_MOUNT_POS = np.array([0.28945, 0.0, -0.046825])
LIDAR_MOUNT_PITCH = 2.8782  # rad about y: faces forward-down
IMU_MOUNT_POS = np.array([-0.02557, 0.0, 0.04232])


def rot_y(a):
  c, s = np.cos(a), np.sin(a)
  return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def quat_to_mat(q):
  w, x, y, z = q
  return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                   [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                   [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


R_BASE_LIDAR = rot_y(LIDAR_MOUNT_PITCH)

# Go2 leg kinematics (unitree_ros go2_description.urdf), SDK leg order FR, FL, RR, RL
HIP_POS = np.array([[0.1934, -0.0465, 0.0], [0.1934, 0.0465, 0.0], [-0.1934, -0.0465, 0.0], [-0.1934, 0.0465, 0.0]])
THIGH_OFFSET_Y = np.array([-0.0955, 0.0955, -0.0955, 0.0955])
LINK = 0.213  # thigh and calf length


def rot_x(a):
  c, s = np.cos(a), np.sin(a)
  return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def leg_segments(q_sdk) -> np.ndarray:
  """(8, 2, 3) base-frame segments (thigh, calf per leg) from the 12 joint angles in SDK order."""
  q = np.asarray(q_sdk).reshape(4, 3)
  seg = []
  for leg in range(4):
    Rh = rot_x(q[leg, 0])
    p_thigh = HIP_POS[leg] + Rh @ np.array([0.0, THIGH_OFFSET_Y[leg], 0.0])
    Rt = Rh @ rot_y(q[leg, 1])
    p_knee = p_thigh + Rt @ np.array([0.0, 0.0, -LINK])
    p_foot = p_knee + Rt @ rot_y(q[leg, 2]) @ np.array([0.0, 0.0, -LINK])
    seg += [(p_thigh, p_knee), (p_knee, p_foot)]
  return np.array(seg)


def near_segments(pts, seg, radius) -> np.ndarray:
  a, b = seg[:, 0], seg[:, 1]  # (S, 3)
  ab = b - a
  t = np.clip(np.einsum("ksd,sd->ks", pts[:, None, :] - a[None], ab) / np.sum(ab * ab, -1)[None], 0.0, 1.0)
  closest = a[None] + t[..., None] * ab[None]
  return np.any(np.linalg.norm(pts[:, None, :] - closest, axis=-1) < radius, axis=1)


@dataclass
class ElevationMapCfg:
  res: float = 0.05  # m per map cell
  size: float = 4.0  # m, square window centred on the robot (recentred as it moves)
  alpha: float = 0.5  # EMA weight of a new scan for a cell already seen
  jump: float = 0.05  # m: a new scan this much higher than the cell replaces it (obstacle appeared)
  max_age_s: float = 4.0  # cells older than this are forgotten (odometry drift)
  trunk_box: tuple = ((-0.40, 0.40), (-0.16, 0.16), (-0.10, 0.15))  # base frame: trunk + hips + head
  leg_radius: float = 0.05  # m around each thigh / calf segment (self-hits of the legs)
  # policy crop (must match training HeightGridCfg)
  x_range: tuple = (-0.5, 0.7)
  y_range: tuple = (-0.4, 0.4)
  step: float = 0.1
  nominal: float = 0.30
  clip: float = 1.0
  hole_value: float = 0.0


class PoseBuffer:
  """Recent IMU poses and joint angles by time, so a scan is registered at its capture pose, not its arrival pose.
  Interpolates linearly in time (normalised for the quaternion)."""

  def __init__(self, size: int = 1000):
    self.t = np.full(size, -np.inf)
    self.quat = np.zeros((size, 4))
    self.pos = np.zeros((size, 3))
    self.q = np.zeros((size, 12))
    self.k = 0
    self.n = 0

  def push(self, t: float, quat_wxyz, imu_pos_odom, q_sdk=None):
    i = self.k % len(self.t)
    self.t[i], self.quat[i], self.pos[i] = t, quat_wxyz, imu_pos_odom
    self.q[i] = q_sdk if q_sdk is not None else 0.0
    self.k += 1
    self.n = min(self.n + 1, len(self.t))

  def at(self, t: float):
    """(quat, imu_pos, q_sdk) at time t, interpolated; clamped to the oldest / newest sample; None if empty."""
    if self.n == 0:
      return None
    idx = np.argsort(self.t[: self.n] if self.n < len(self.t) else self.t)
    ts = self.t[idx]
    if t <= ts[0]:
      j = idx[0]
      return self.quat[j].copy(), self.pos[j].copy(), self.q[j].copy()
    if t >= ts[-1]:
      j = idx[-1]
      return self.quat[j].copy(), self.pos[j].copy(), self.q[j].copy()
    hi = int(np.searchsorted(ts, t))
    a, b = idx[hi - 1], idx[hi]
    w = (t - self.t[a]) / max(self.t[b] - self.t[a], 1e-9)
    qa, qb = self.quat[a], self.quat[b]
    if np.dot(qa, qb) < 0:  # same hemisphere
      qb = -qb
    quat = (1 - w) * qa + w * qb
    quat /= np.linalg.norm(quat)
    return quat, (1 - w) * self.pos[a] + w * self.pos[b], (1 - w) * self.q[a] + w * self.q[b]


class ElevationMap:
  def __init__(self, cfg: ElevationMapCfg | None = None):
    self.cfg = cfg or ElevationMapCfg()
    c = self.cfg
    self.n = int(round(c.size / c.res))
    self.h = np.full((self.n, self.n), np.nan)
    self.t = np.full((self.n, self.n), -np.inf)
    self.origin = None  # odom xy of cell (0, 0) corner
    xs = np.arange(c.x_range[0], c.x_range[1] + 1e-6, c.step)
    ys = np.arange(c.y_range[0], c.y_range[1] + 1e-6, c.step)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    self.crop = np.stack([X.ravel(), Y.ravel()], -1)  # (117, 2), x-major like training
    self.last_points = 0

  # --- map frame bookkeeping ---------------------------------------------------------------------
  def _recentre(self, xy):
    c = self.cfg
    want = np.floor((np.asarray(xy) - c.size / 2) / c.res) * c.res
    if self.origin is None:
      self.origin = want
      return
    shift = np.round((want - self.origin) / c.res).astype(int)
    if np.all(np.abs(shift) < self.n // 4):  # only scroll when the robot left the central half
      return
    h, t = np.full_like(self.h, np.nan), np.full_like(self.t, -np.inf)
    sx, sy = shift
    src_x = slice(max(sx, 0), self.n + min(sx, 0))
    dst_x = slice(max(-sx, 0), self.n + min(-sx, 0))
    src_y = slice(max(sy, 0), self.n + min(sy, 0))
    dst_y = slice(max(-sy, 0), self.n + min(-sy, 0))
    h[dst_x, dst_y], t[dst_x, dst_y] = self.h[src_x, src_y], self.t[src_x, src_y]
    self.h, self.t = h, t
    self.origin = self.origin + shift * c.res

  # --- integration ------------------------------------------------------------------------------
  def integrate(self, pts_lidar, quat_wxyz, imu_pos_odom, now: float, q_sdk=None):
    """pts_lidar (K, 3) in the LiDAR frame; IMU attitude; IMU position in the odom frame; time (s); joint angles
    (SDK order) for the leg self-filter."""
    c = self.cfg
    pts_base = LIDAR_MOUNT_POS + np.asarray(pts_lidar) @ R_BASE_LIDAR.T
    (x0, x1), (y0, y1), (z0, z1) = c.trunk_box
    body = ((pts_base[:, 0] > x0) & (pts_base[:, 0] < x1) & (pts_base[:, 1] > y0) & (pts_base[:, 1] < y1)
            & (pts_base[:, 2] > z0) & (pts_base[:, 2] < z1))
    if q_sdk is not None and len(pts_base):
      body |= near_segments(pts_base, leg_segments(q_sdk), c.leg_radius)
    pts_base = pts_base[~body]
    R = quat_to_mat(quat_wxyz)
    base_pos = np.asarray(imu_pos_odom) - R @ IMU_MOUNT_POS
    pts = base_pos + pts_base @ R.T
    self._recentre(base_pos[:2])
    ij = np.floor((pts[:, :2] - self.origin) / c.res).astype(int)
    ok = np.all((ij >= 0) & (ij < self.n), 1)
    ij, z = ij[ok], pts[ok, 2]
    self.last_points = len(z)
    if not len(z):
      return
    scan = np.full((self.n, self.n), -np.inf)
    np.maximum.at(scan, (ij[:, 0], ij[:, 1]), z)  # top surface seen in this scan
    hit = np.isfinite(scan)
    old = self.h
    fresh = hit & (~np.isfinite(old) | (now - self.t > c.max_age_s) | (scan > old + c.jump))
    blend = hit & ~fresh
    self.h = np.where(fresh, scan, np.where(blend, c.alpha * scan + (1 - c.alpha) * old, old))
    self.t = np.where(hit, now, self.t)

  # --- policy observation -------------------------------------------------------------------------
  def query(self, quat_wxyz, imu_pos_odom, now: float, with_valid: bool = False):
    """The policy's height_map (117,) at the current pose; unknown cells read hole_value.
    with_valid: also return the validity mask (1 = measured, 0 = unknown/stale), the `height_map_valid` slot."""
    c = self.cfg
    R = quat_to_mat(quat_wxyz)
    yaw = np.arctan2(R[1, 0], R[0, 0])
    cy, sy = np.cos(yaw), np.sin(yaw)
    p = np.asarray(imu_pos_odom)
    xy = p[:2] + np.stack([cy * self.crop[:, 0] - sy * self.crop[:, 1], sy * self.crop[:, 0] + cy * self.crop[:, 1]], -1)
    if self.origin is None:
      hm0 = np.full(len(xy), c.hole_value)
      return (hm0, np.zeros(len(xy))) if with_valid else hm0
    # bilinear over the 4 cells around each point, ignoring unknown / stale cells
    u = (xy - self.origin) / c.res - 0.5
    i0 = np.floor(u).astype(int)
    f = u - i0
    acc, wsum = np.zeros(len(xy)), np.zeros(len(xy))
    for di, dj in ((0, 0), (1, 0), (0, 1), (1, 1)):
      ii, jj = i0[:, 0] + di, i0[:, 1] + dj
      w = (f[:, 0] if di else 1 - f[:, 0]) * (f[:, 1] if dj else 1 - f[:, 1])
      inside = (ii >= 0) & (ii < self.n) & (jj >= 0) & (jj < self.n)
      hv = np.full(len(xy), np.nan)
      tv = np.full(len(xy), -np.inf)
      hv[inside], tv[inside] = self.h[ii[inside], jj[inside]], self.t[ii[inside], jj[inside]]
      good = np.isfinite(hv) & (now - tv <= c.max_age_s)
      acc += np.where(good, w * np.nan_to_num(hv), 0.0)
      wsum += np.where(good, w, 0.0)
    ground = np.where(wsum > 1e-6, acc / np.maximum(wsum, 1e-6), np.nan)
    hm = np.clip(p[2] - ground - c.nominal, -c.clip, c.clip)
    out = np.where(np.isfinite(hm), hm, c.hole_value)
    return (out, np.isfinite(hm).astype(float)) if with_valid else out
