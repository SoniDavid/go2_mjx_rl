"""Unitree wireless remote, from the 40 bytes of `LowState.wireless_remote`.

Layout (unitree_rl_gym deploy/deploy_real/common/remote_controller.py; unitree_mujoco's bridge packs the same):
  bytes 2-3: key bitfield (uint16, little endian), bits R1 0, L1 1, start 2, select 3, R2 4, L2 5, F1 6, F2 7,
             A 8, B 9, X 10, Y 11, up 12, right 13, down 14, left 15
  bytes 4-8: lx, 8-12: rx, 12-16: ry, 20-24: ly (float32; sticks in [-1, 1], up / right positive)
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

KEYS = {"R1": 0, "L1": 1, "start": 2, "select": 3, "R2": 4, "L2": 5, "F1": 6, "F2": 7, "A": 8, "B": 9, "X": 10,
        "Y": 11, "up": 12, "right": 13, "down": 14, "left": 15}


@dataclass
class Remote:
  keys: int = 0
  lx: float = 0.0
  ly: float = 0.0
  rx: float = 0.0
  ry: float = 0.0

  @classmethod
  def parse(cls, data) -> "Remote":
    b = bytes(bytearray(int(x) & 0xFF for x in data))
    if len(b) < 24:
      return cls()
    keys = struct.unpack("<H", b[2:4])[0]
    lx, rx, ry = struct.unpack("<fff", b[4:16])
    ly = struct.unpack("<f", b[20:24])[0]
    f = lambda v: float(v) if np.isfinite(v) else 0.0  # noqa: E731
    return cls(keys, f(lx), f(ly), f(rx), f(ry))

  def pressed(self, *names) -> bool:
    return all(self.keys >> KEYS[n] & 1 for n in names)

  def command(self, vmax_x=1.0, vmax_y=0.5, wmax=1.0, deadband=0.1) -> np.ndarray:
    """(vx, vy, wz): left stick up = forward, left stick left = +y (left), right stick left = +yaw."""
    db = lambda v: 0.0 if abs(v) < deadband else v  # noqa: E731
    return np.array([vmax_x * db(self.ly), -vmax_y * db(self.lx), -wmax * db(self.rx)])
