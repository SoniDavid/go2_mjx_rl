"""Safety checks for the runtime. Any fault latches the DAMP state (kp = 0, small kd: the robot sinks slowly)
until the operator resets. Thresholds are deliberately conservative for first hardware tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .policy import projected_gravity


@dataclass
class SafetyCfg:
  max_tilt_deg: float = 60.0  # angle between body z and world z
  joint_margin_rad: float = 0.05  # distance to the URDF joint range
  vel_margin: float = 1.0  # fault if |dq| > vel_margin * URDF velocity limit for longer than vel_persist_s ...
  vel_persist_s: float = 0.01
  vel_hard_margin: float = 1.3  # ... or above vel_hard_margin * limit at any sample (encoder dq is noisy)
  state_timeout_s: float = 0.05  # LowState older than this -> fault


class SafetyMonitor:
  def __init__(self, joint_range_sdk, vel_limit_sdk, torque_limit_sdk, cfg: SafetyCfg | None = None):
    self.cfg = cfg or SafetyCfg()
    self.lo = np.asarray(joint_range_sdk)[:, 0]
    self.hi = np.asarray(joint_range_sdk)[:, 1]
    self.vel_limit = np.asarray(vel_limit_sdk, float)
    self.torque_limit = np.asarray(torque_limit_sdk, float)
    self._cos_tilt = float(np.cos(np.deg2rad(self.cfg.max_tilt_deg)))
    self._fast_since = None

  def check(self, now: float, stamp: float | None, quat_wxyz, q_sdk, dq_sdk, check_joints: bool = True) -> str | None:
    """Returns a fault reason or None. check_joints=False during stand-up from a lying pose (joints may start
    near their limits); tilt and staleness are always checked."""
    c = self.cfg
    if stamp is None or now - stamp > c.state_timeout_s:
      return f"LowState stale ({'never received' if stamp is None else f'{(now - stamp) * 1e3:.0f} ms'})"
    up = -projected_gravity(quat_wxyz)[2]  # body z . world z
    if up < self._cos_tilt:
      return f"tilt {np.rad2deg(np.arccos(np.clip(up, -1, 1))):.0f} deg"
    if check_joints:
      q, dq = np.asarray(q_sdk), np.asarray(dq_sdk)
      near = (q < self.lo + c.joint_margin_rad) | (q > self.hi - c.joint_margin_rad)
      if near.any():
        return f"joint {int(np.argmax(near))} within {c.joint_margin_rad} rad of its limit"
      over = np.abs(dq) / self.vel_limit
      i = int(np.argmax(over))
      if over[i] > c.vel_hard_margin:
        return f"joint {i} speed {abs(dq[i]):.1f} > {c.vel_hard_margin} x {self.vel_limit[i]:.1f} rad/s"
      if over[i] > c.vel_margin:
        self._fast_since = now if self._fast_since is None else self._fast_since
        if now - self._fast_since > c.vel_persist_s:
          return f"joint {i} speed {abs(dq[i]):.1f} > {self.vel_limit[i]:.1f} rad/s for > {c.vel_persist_s * 1e3:.0f} ms"
      else:
        self._fast_since = None
    return None
