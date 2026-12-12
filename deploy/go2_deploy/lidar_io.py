"""LiDAR / odometry messages -> numpy, for the height-map arm on the robot.

UNVERIFIED ON HARDWARE: topics (`rt/utlidar/cloud`, `rt/utlidar/robot_pose`) and frames come from Unitree's IDL.
Record each topic once and check the cloud's frame_id; use `cloud_frame="odom"` if it is already in the odom frame.
"""

from __future__ import annotations

import numpy as np

from .elevation_map import IMU_MOUNT_POS, LIDAR_MOUNT_POS, R_BASE_LIDAR, quat_to_mat

_DTYPES = {1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16, 5: np.int32, 6: np.uint32, 7: np.float32, 8: np.float64}


def parse_pointcloud2(msg) -> np.ndarray:
  """sensor_msgs PointCloud2 (unitree_sdk2py idl) -> (K, 3) float64 x, y, z; NaN / inf points dropped."""
  n = int(msg.width) * int(msg.height)
  if n == 0:
    return np.zeros((0, 3))
  fields = {f.name: (int(f.offset), _DTYPES[int(f.datatype)]) for f in msg.fields}
  raw = np.frombuffer(bytes(bytearray(msg.data)), dtype=np.uint8)
  step = int(msg.point_step)
  raw = raw[: n * step].reshape(n, step)
  order = ">" if msg.is_bigendian else "<"
  cols = []
  for name in ("x", "y", "z"):
    off, dt = fields[name]
    size = np.dtype(dt).itemsize
    cols.append(raw[:, off:off + size].copy().view(np.dtype(dt).newbyteorder(order)).ravel().astype(np.float64))
  pts = np.stack(cols, -1)
  return pts[np.all(np.isfinite(pts), 1)]


def odom_to_lidar_frame(pts_odom, quat_wxyz, imu_pos_odom) -> np.ndarray:
  """Inverse of ElevationMap's chain, for clouds published in the odom frame."""
  R = quat_to_mat(quat_wxyz)
  base_pos = np.asarray(imu_pos_odom) - R @ IMU_MOUNT_POS
  pts_base = (np.asarray(pts_odom) - base_pos) @ R  # R^T (p - base)
  return (pts_base - LIDAR_MOUNT_POS) @ R_BASE_LIDAR  # R_BL^T (p_base - mount)


def pose_from_msg(msg):
  """geometry_msgs PoseStamped -> (position (3,), quaternion wxyz (4,))."""
  p, q = msg.pose.position, msg.pose.orientation
  return np.array([p.x, p.y, p.z]), np.array([q.w, q.x, q.y, q.z])
