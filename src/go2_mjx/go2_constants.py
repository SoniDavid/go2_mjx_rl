"""Unitree Go2 constants shared by the simulator, the observation contract and the robot runtime.

Joint order: the MJCF uses FL, FR, RL, RR; the SDK (`LowState` / `LowCmd`, `foot_force`) uses FR, FL, RR, RL,
each leg (hip, thigh, calf). This package is in sim order; convert only at the robot with `sim_to_sdk` / `sdk_to_sim`.
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
XML_DIR = ROOT / "xmls"
FLAT_SCENE_XML = XML_DIR / "scene_flat.xml"
ROUGH_SCENE_XML = XML_DIR / "scene_rough.xml"

# Joints
LEGS_SIM = ("FL", "FR", "RL", "RR")
LEGS_SDK = ("FR", "FL", "RR", "RL")
JOINT_KINDS = ("hip", "thigh", "calf")

JOINT_NAMES_SIM = tuple(f"{leg}_{kind}_joint" for leg in LEGS_SIM for kind in JOINT_KINDS)
JOINT_NAMES_SDK = tuple(f"{leg}_{kind}_joint" for leg in LEGS_SDK for kind in JOINT_KINDS)
# Joint speed limits, unitree_ros go2_description.urdf <limit velocity>: the calf is geared lower.
VEL_LIMIT_BY_KIND = {"hip": 30.1, "thigh": 30.1, "calf": 15.70}  # rad/s
VEL_LIMITS_SIM = np.array([VEL_LIMIT_BY_KIND[n.split("_")[1]] for n in JOINT_NAMES_SIM])

# sdk_vec = sim_vec[SDK_FROM_SIM];  sim_vec = sdk_vec[SIM_FROM_SDK]
SDK_FROM_SIM = np.array([JOINT_NAMES_SIM.index(n) for n in JOINT_NAMES_SDK], dtype=np.int32)
SIM_FROM_SDK = np.array([JOINT_NAMES_SDK.index(n) for n in JOINT_NAMES_SIM], dtype=np.int32)
# Same permutation for the 4 feet (leg-level).
FEET_SDK_FROM_SIM = np.array([LEGS_SIM.index(l) for l in LEGS_SDK], dtype=np.int32)
FEET_SIM_FROM_SDK = np.array([LEGS_SDK.index(l) for l in LEGS_SIM], dtype=np.int32)


def sim_to_sdk(x_sim, per="joint"):
  """Reorder a sim-ordered vector (last axis) into SDK order. per='joint' (12) or 'foot' (4)."""
  idx = SDK_FROM_SIM if per == "joint" else FEET_SDK_FROM_SIM
  return x_sim[..., idx]


def sdk_to_sim(x_sdk, per="joint"):
  idx = SIM_FROM_SDK if per == "joint" else FEET_SIM_FROM_SDK
  return x_sdk[..., idx]


# Nominal standing pose (sim order), from menagerie's `home` keyframe.
DEFAULT_POSE = np.array([0.0, 0.9, -1.8] * 4, dtype=np.float32)

# Joint limits (rad), sim order, from menagerie go2.xml (== Unitree spec: body ±60°,
# thigh -90..200° front / -30..260° rear, calf -156..-48°).
_HIP = (-1.0472, 1.0472)
_FRONT_THIGH = (-1.5708, 3.4907)
_REAR_THIGH = (-0.5236, 4.5379)
_CALF = (-2.7227, -0.83776)
JOINT_RANGE = np.array(
    [_HIP, _FRONT_THIGH, _CALF, _HIP, _FRONT_THIGH, _CALF, _HIP, _REAR_THIGH, _CALF, _HIP, _REAR_THIGH, _CALF],
    dtype=np.float32,
)

# Peak torque (N·m). Unitree: ~45 N·m is the largest (calf) motor; hip/thigh 23.7.
TORQUE_LIMIT = np.array([23.7, 23.7, 45.43] * 4, dtype=np.float32)

# Motor PD in sim (menagerie actuator kp 50, kd 0.5); the robot runs the same law from LowCmd.{q, dq, kp, kd, tau}.
KP_DEFAULT = 50.0
KD_DEFAULT = 0.5

# Bodies, feet, sites
ROOT_BODY = "base"
FEET_GEOMS = ("FL", "FR", "RL", "RR")  # collision spheres, sim leg order
FEET_SITES = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
FLOOR_GEOM = "floor"

IMU_SITE = "imu"
LIDAR_SITE = "lidar"
FRONT_CAMERA = "front_camera"

# Sensor mounts relative to `base` (from unitree_ros go2_description.urdf).
IMU_MOUNT_POS = (-0.02557, 0.0, 0.04232)
LIDAR_MOUNT_POS = (0.28945, 0.0, -0.046825)  # link "radar"
LIDAR_MOUNT_RPY = (0.0, 2.8782, 0.0)  # pitched ~165°: faces forward-down from the chin
FRONT_CAMERA_MOUNT_POS = (0.32715, -0.00003, 0.04297)

# MJCF sensor names (see xmls/go2_mjx_feetonly.xml and xmls/sensors_feet.xml)
SENSOR_IMU_QUAT = "imu_quat"
SENSOR_IMU_GYRO = "imu_gyro"
SENSOR_IMU_ACC = "imu_acc"
SENSOR_BASE_POS = "base_pos"  # privileged
SENSOR_BASE_LINVEL = "base_linvel"  # privileged, world frame
SENSOR_BASE_LOCAL_LINVEL = "base_local_linvel"  # privileged, IMU frame
SENSOR_FOOT_POS = tuple(f"{f}_pos" for f in FEET_GEOMS)  # privileged, world frame
SENSOR_FOOT_LINVEL = tuple(f"{f}_linvel" for f in FEET_GEOMS)  # privileged, world frame
SENSOR_FOOT_CONTACT = tuple(f"{f}_contact" for f in FEET_GEOMS)  # found + normal force

GRAVITY = 9.81
