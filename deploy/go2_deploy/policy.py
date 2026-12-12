"""The exported policy behind a robot-shaped interface, shared by the robot runtime and `tools/sim2sim.py`.
numpy + onnxruntime + pyyaml only; Python >= 3.8 (the Go2 EDU's Jetson).

Configured by `<run>/exported/deploy.yaml` (from `tools/export_onnx.py`, or hand-written for an external
TorchScript policy with `policy.backend: torchscript`):
  obs  = slots filled from LowState signals (IMU quaternion + gyro, motor q / dq in SDK order, the command,
         the previous action), in the slot order of deploy.yaml;
  q*   = default_pose_sim + action_scale * action  (sim order) -> SDK order via sdk_from_sim;
  send = LowCmd.motor_cmd[i] = {mode 0x01, q: q*_sdk[i], dq: 0, kp: Kp, kd: Kd, tau: 0}.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

PROPRIO_DIM = 45  # the leading proprio slots, repeated by proprio_history
ALLOWED_TERMS = {"base_ang_vel", "projected_gravity", "command", "joint_pos_rel", "joint_vel", "last_action",
                 "gait_clock"}  # gait_clock: generated here (deploy.yaml `gait`), like the history


def projected_gravity(quat_wxyz) -> np.ndarray:
  """Gravity direction in the body frame from the IMU quaternion (w, x, y, z; Unitree LowState order)."""
  w, x, y, z = quat_wxyz
  return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


class Policy:
  """observe(LowState signals, command) -> obs;  step(obs) -> joint targets in SDK order.

  noise_rng: add the training observation noise (simulation only; None on the robot).
  break_permutation: negative control, skips the SDK <-> sim joint permutation (must fail its tests).
  """

  def __init__(self, export_dir, noise_rng=None, break_permutation: bool = False, external=()):
    export_dir = Path(export_dir)
    dep = yaml.safe_load((export_dir / "deploy.yaml").read_text())
    self.dep = dep
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1  # a 45-512-256-128-12 MLP: threads only add scheduling jitter
    so.inter_op_num_threads = 1
    self.backend = dep["policy"].get("backend", "onnx")
    if self.backend == "torchscript":  # external policies only (torch is not a robot-side dependency of ours)
      import torch
      torch.set_num_threads(1)
      self._torch = torch
      self.ts = torch.jit.load(str(export_dir / dep["policy"]["file"]), map_location="cpu").eval()
      if hasattr(self.ts, "reset"):
        self.ts.reset()
    else:
      self.sess = ort.InferenceSession(str(export_dir / dep["policy"]["file"]), so, providers=["CPUExecutionProvider"])
    self.slots = dep["obs"]["slots"]
    self.dim = int(dep["obs"]["dim"])
    names = {s["term"] for s in self.slots}
    # proprio_history: built here from this policy's own previous proprio slots (training: env config `history`)
    hs = [s for s in self.slots if s["term"] == "proprio_history"]
    self.hist_slot = hs[0] if hs else None
    self.hist = None
    missing = names - ALLOWED_TERMS - {"proprio_history"} - set(external)  # external: terms the caller supplies (e.g. height_map)
    assert not missing, f"policy needs signals this runner does not provide (or that are sim-only): {missing}"
    jo = dep["joint_order"]
    self.sim_from_sdk = np.arange(12) if break_permutation else np.array(jo["sim_from_sdk"])
    self.sdk_from_sim = np.arange(12) if break_permutation else np.array(jo["sdk_from_sim"])
    self.joint_names_sdk = list(jo["sdk"])
    self.default_sim = np.array(dep["action"]["default_pose_sim"], dtype=float)
    self.default_sdk = self.default_sim[np.array(jo["sdk_from_sim"])]  # physical pose: always the true permutation
    self.scale = float(dep["action"]["action_scale"])
    self.action_clip = float(dep["action"].get("clip", 1.0))  # ours: [-1, 1]; legged_gym-style exports: 100
    m = dep["motor"]
    self.kp, self.kd = float(m["Kp"]), float(m["Kd"])
    self.rate_hz = int(dep["rate_hz"])
    self.joint_range_sdk = np.array([m["joint_range_rad"][n] for n in self.joint_names_sdk], dtype=float)
    vl = m.get("velocity_limits_rad_s") or {n: (15.70 if "calf" in n else 30.1) for n in self.joint_names_sdk}
    self.vel_limit_sdk = np.array([vl[n] for n in self.joint_names_sdk], dtype=float)
    tl = m["torque_limits_Nm"]  # keyed by actuator name (FL_hip, ...)
    self.torque_limit_sdk = np.array([tl[n.replace("_joint", "")] for n in self.joint_names_sdk], dtype=float)
    self.rng = noise_rng
    self.last_action = np.zeros(12, np.float32)
    # gait clock (PGTT): phase per leg (sim order) from phase0, advanced 2 pi f / rate after every observation
    g = dep.get("gait")
    assert ("gait_clock" not in names) or g, "policy observes a gait clock but deploy.yaml has no `gait` section"
    self.gait_freq = float(g["freq_hz"]) if g else 0.0
    self.gait_phase0 = np.array(g["phase0_sim"], float) if g else np.zeros(4)
    self.gait_phase = self.gait_phase0.copy()

  def reset(self):
    self.last_action = np.zeros(12, np.float32)
    self.hist = None
    self.gait_phase = self.gait_phase0.copy()
    if self.backend == "torchscript" and hasattr(self.ts, "reset"):
      self.ts.reset()

  def observe(self, quat_wxyz, gyro, q_sdk, dq_sdk, command, height_map=None, height_map_valid=None) -> np.ndarray:
    q_sdk, dq_sdk = np.asarray(q_sdk, float), np.asarray(dq_sdk, float)
    sig = {"base_ang_vel": np.asarray(gyro, float), "projected_gravity": projected_gravity(quat_wxyz),
           "command": np.asarray(command, float), "joint_pos_rel": q_sdk[self.sim_from_sdk] - self.default_sim,
           "joint_vel": dq_sdk[self.sim_from_sdk], "last_action": self.last_action, "height_map": height_map,
           "height_map_valid": height_map_valid,
           "gait_clock": np.concatenate([np.cos(self.gait_phase), np.sin(self.gait_phase), [self.gait_freq]])}
    obs = np.zeros(self.dim, np.float32)
    for s in self.slots:
      if s["term"] == "proprio_history":
        continue
      v = np.asarray(sig[s["term"]], float)
      if self.rng is not None and s["train_noise_halfwidth"]:
        v = v + self.rng.uniform(-s["train_noise_halfwidth"], s["train_noise_halfwidth"], v.shape)
      if "scale" in s:  # external policies: their observation scaling (ours bake normalisation into the ONNX)
        v = v * np.asarray(s["scale"], float)
      obs[s["start"]:s["end"]] = v
    if self.hist_slot is not None:  # previous proprio frames as the policy saw them, oldest first (as in training)
      cur = obs[:PROPRIO_DIM].copy()
      if self.hist is None:
        self.hist = np.tile(cur, (self.hist_slot["frames"], 1))
      obs[self.hist_slot["start"]:self.hist_slot["end"]] = self.hist.ravel()
      self.hist = np.concatenate([self.hist[1:], cur[None]])
    self.gait_phase = np.mod(self.gait_phase + 2 * np.pi * self.gait_freq / self.rate_hz, 2 * np.pi)
    return obs

  def step(self, obs):
    """Returns (q_target_sdk (12,), action (12,) in sim order)."""
    if self.backend == "torchscript":
      with self._torch.inference_mode():
        out = self.ts(self._torch.from_numpy(obs[None].astype(np.float32)))
      if isinstance(out, dict):
        out = out.get("action", out.get("actions"))
      elif isinstance(out, (tuple, list)):
        out = out[0]
      a = out.detach().cpu().numpy().reshape(-1)
    else:
      a = self.sess.run(["action"], {"obs": obs[None].astype(np.float32)})[0][0]
    self.last_action = a.astype(np.float32)  # as before: the raw action is fed back, only the target is clipped
    q_sim = self.default_sim + self.scale * np.clip(a, -self.action_clip, self.action_clip)
    return q_sim[self.sdk_from_sim], a
