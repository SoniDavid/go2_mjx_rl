"""Reward terms for the Go2 joystick task, as pure JAX functions on plain arrays.

The env weights each term by `reward_config.scales`, sums, multiplies by ctrl_dt and clips at 0 (Playground Go1).
Unlike Go1: velocity is tracked in the yaw frame and yaw rate in the world frame (body-frame tracking rewards
vertical motion on slopes), and foot heights are measured above the terrain. Terms return magnitudes >= 0.
"""

import jax
import jax.numpy as jnp


# Frames
def quat_to_mat(q: jax.Array) -> jax.Array:
  """wxyz quaternion (body->world) to a 3x3 rotation matrix."""
  w, x, y, z = q[0], q[1], q[2], q[3]
  return jnp.array([
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ])


def yaw_of(q: jax.Array) -> jax.Array:
  w, x, y, z = q[0], q[1], q[2], q[3]
  return jnp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def heading_frame_xy(q: jax.Array, v_world: jax.Array) -> jax.Array:
  """World velocity expressed in the yaw-only (gravity-aligned heading) frame, xy components."""
  yaw = yaw_of(q)
  c, s = jnp.cos(yaw), jnp.sin(yaw)
  return jnp.array([c * v_world[0] + s * v_world[1], -s * v_world[0] + c * v_world[1]])


def world_angvel(q: jax.Array, gyro_body: jax.Array) -> jax.Array:
  return quat_to_mat(q) @ gyro_body


# Tracking (rewards, in [0, 1])
def tracking_lin_vel(cmd: jax.Array, vel_xy_heading: jax.Array, sigma: float) -> jax.Array:
  err = jnp.sum(jnp.square(cmd[:2] - vel_xy_heading))
  return jnp.exp(-err / sigma)


def tracking_ang_vel(cmd: jax.Array, yaw_rate_world: jax.Array, sigma: float) -> jax.Array:
  return jnp.exp(-jnp.square(cmd[2] - yaw_rate_world) / sigma)


# Base (costs)
def lin_vel_z(linvel_world: jax.Array) -> jax.Array:
  return jnp.square(linvel_world[2])


def ang_vel_xy(angvel_world: jax.Array) -> jax.Array:
  return jnp.sum(jnp.square(angvel_world[:2]))


def orientation(gravity_body: jax.Array) -> jax.Array:
  """sin^2(tilt): squared xy of the projected gravity (== squared xy of the world up-vector)."""
  return jnp.sum(jnp.square(gravity_body[:2]))


# Pose / posture
_POSE_WEIGHT = jnp.array([1.0, 1.0, 0.1] * 4)  # hip, thigh, calf


def pose(q: jax.Array, default_pose: jax.Array) -> jax.Array:
  """Reward in (0, 1]: stay near the default pose (calves weighted down, as in Go1)."""
  return jnp.exp(-jnp.sum(jnp.square(q - default_pose) * _POSE_WEIGHT))


def stand_still(cmd: jax.Array, q: jax.Array, default_pose: jax.Array) -> jax.Array:
  """Cost: joint deviation from the default pose, only while the command is zero."""
  return jnp.sum(jnp.abs(q - default_pose)) * (jnp.linalg.norm(cmd) < 0.01)


def termination(done: jax.Array) -> jax.Array:
  return done.astype(jnp.float32)


def dof_pos_limits(q: jax.Array, soft_lower: jax.Array, soft_upper: jax.Array) -> jax.Array:
  below = -jnp.clip(q - soft_lower, None, 0.0)
  above = jnp.clip(q - soft_upper, 0.0, None)
  return jnp.sum(below + above)


def dof_vel_limits(dq: jax.Array, limit: jax.Array, soft: float = 0.9) -> jax.Array:
  """legged_gym `_reward_dof_vel_limits`: rad/s above soft x the URDF speed limit, clipped at 1 per joint."""
  return jnp.sum(jnp.clip(jnp.abs(dq) - soft * limit, 0.0, 1.0))


def dof_vel_over(dq_peak: jax.Array, limit: jax.Array, soft: float = 0.9) -> jax.Array:
  """Squared rad/s above soft x the URDF speed limit, unclipped, so bursts past `dof_vel_limits`' cap still cost.
  Fed the substep peak |dq|, since the runtime checks every 2 ms."""
  return jnp.sum(jnp.square(jnp.maximum(dq_peak - soft * limit, 0.0)))


# Effort / smoothness (costs)
def torques(tau: jax.Array) -> jax.Array:
  return jnp.sqrt(jnp.sum(jnp.square(tau))) + jnp.sum(jnp.abs(tau))


def action_rate(act: jax.Array, last_act: jax.Array) -> jax.Array:
  return jnp.sum(jnp.square(act - last_act))


def energy(dq: jax.Array, tau: jax.Array) -> jax.Array:
  """Mechanical power magnitude sum |dq * tau| (W). Also the numerator of cost of transport."""
  return jnp.sum(jnp.abs(dq) * jnp.abs(tau))


# Feet
def feet_slip(cmd: jax.Array, foot_linvel_world: jax.Array, contact: jax.Array) -> jax.Array:
  """Cost: squared horizontal speed of feet in contact, while a nonzero command is active."""
  v2 = jnp.sum(jnp.square(foot_linvel_world[:, :2]), axis=-1)
  return jnp.sum(v2 * contact) * (jnp.linalg.norm(cmd) > 0.01)


def feet_clearance(foot_linvel_world: jax.Array, foot_height: jax.Array, max_foot_height: float) -> jax.Array:
  """Cost: moving feet should be at `max_foot_height` (weighted by sqrt of horizontal speed)."""
  speed = jnp.sqrt(jnp.linalg.norm(foot_linvel_world[:, :2], axis=-1))
  return jnp.sum(jnp.abs(foot_height - max_foot_height) * speed)


def feet_height(cmd: jax.Array, swing_peak: jax.Array, first_contact: jax.Array, max_foot_height: float) -> jax.Array:
  """Cost: at touchdown, the swing apex should have been `max_foot_height`."""
  err = swing_peak / max_foot_height - 1.0
  return jnp.sum(jnp.square(err) * first_contact) * (jnp.linalg.norm(cmd) > 0.01)


def feet_air_time(cmd: jax.Array, air_time: jax.Array, first_contact: jax.Array, threshold: float = 0.1) -> jax.Array:
  """Reward (can be negative for very short steps): air time beyond `threshold`, paid at touchdown."""
  return jnp.sum((air_time - threshold) * first_contact) * (jnp.linalg.norm(cmd) > 0.01)


def feet_swing_apex(cmd: jax.Array, swing_rise: jax.Array, target: jax.Array, first_contact: jax.Array) -> jax.Array:
  """Cost at touchdown for a swing that rose less than its target (m above liftoff): sum of the squared relative
  shortfall, clipped at 1 per foot. Over-lifting is free. The target is terrain-adaptive (env `_swing_target`)."""
  short = jnp.clip((target - swing_rise) / jnp.maximum(target, 1e-3), 0.0, 1.0)
  return jnp.sum(jnp.square(short) * first_contact) * (jnp.linalg.norm(cmd) > 0.01)
