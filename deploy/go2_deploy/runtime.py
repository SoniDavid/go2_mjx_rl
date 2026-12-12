"""Go2 policy runtime over unitree_sdk2 (Python): rt/lowstate in, rt/lowcmd out.

  # simulation (Unitree's unitree_mujoco bridge on this machine, domain 1, loopback):
  python deploy/run_policy.py <run>/exported --sim [--auto --script cmds.json]
  # real robot (operator present, robot suspended for the first test):
  python deploy/run_policy.py <run>/exported --robot --iface eth0

Timing:
  - LowCmd is streamed at 500 Hz: Unitree's MuJoCo bridge recomputes the PD torque only when a LowCmd arrives.
  - The policy runs at deploy.yaml's rate (50 Hz) on the same clock, every 10th tick.

States: PASSIVE (kp 0, kd 0) -> STAND_UP (interpolate to the default pose) -> STAND (hold) -> POLICY.
DAMP (kp 0, kd DAMP_KD) on any fault or operator stop; it latches until reset to PASSIVE.
  remote: start = stand up, A = walk (policy), X = back to stand, L2+B = damp, select = reset (damp -> passive)
  keyboard (type + Enter): s stand up | w walk | h stand | d damp | p reset | v vx vy wz | q quit
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .elevation_map import IMU_MOUNT_POS, ElevationMap, PoseBuffer, quat_to_mat
from .policy import Policy
from .remote import Remote
from .safety import SafetyCfg, SafetyMonitor

PASSIVE, STAND_UP, STAND, POLICY, DAMP = range(5)
MODE_NAMES = ["PASSIVE", "STAND_UP", "STAND", "POLICY", "DAMP"]
TICK_HZ = 500
DAMP_KD = 1.0
STAND_UP_S = 2.5
POS_STOP_F, VEL_STOP_F = 2.146e9, 16000.0  # unitree_sdk2 "no position / velocity target" sentinels


class StateBuffer:
  """Latest LowState, written by the DDS callback thread, read by the control loop."""

  def __init__(self):
    self.lock = threading.Lock()
    self.stamp = None  # time.monotonic() at receipt
    self.quat = np.array([1.0, 0, 0, 0])
    self.gyro = np.zeros(3)
    self.q = np.zeros(12)
    self.dq = np.zeros(12)
    self.tau = np.zeros(12)
    self.remote = Remote()
    self.count = 0

  def on_lowstate(self, msg):
    with self.lock:
      self.quat = np.array(msg.imu_state.quaternion, float)
      self.gyro = np.array(msg.imu_state.gyroscope, float)
      ms = msg.motor_state
      self.q = np.array([ms[i].q for i in range(12)], float)
      self.dq = np.array([ms[i].dq for i in range(12)], float)
      self.tau = np.array([ms[i].tau_est for i in range(12)], float)
      self.remote = Remote.parse(msg.wireless_remote)
      self.stamp = time.monotonic()
      self.count += 1

  def snapshot(self):
    with self.lock:
      return self.stamp, self.quat.copy(), self.gyro.copy(), self.q.copy(), self.dq.copy(), self.tau.copy(), self.remote


class Log:
  """Preallocated full-rate log, saved as .npz (time.time() stamps for alignment with other processes)."""

  def __init__(self, max_s: float, policy_dim: int):
    n, m = int(max_s * TICK_HZ), int(max_s * 50) + 10
    self.t = np.zeros(n)
    self.mode = np.zeros(n, np.int8)
    self.state_age = np.zeros(n, np.float32)
    self.q = np.zeros((n, 12), np.float32)
    self.dq = np.zeros((n, 12), np.float32)
    self.tau = np.zeros((n, 12), np.float32)
    self.quat = np.zeros((n, 4), np.float32)
    self.gyro = np.zeros((n, 3), np.float32)
    self.q_target = np.zeros((n, 12), np.float32)
    self.kp = np.zeros(n, np.float32)
    self.kd = np.zeros(n, np.float32)
    self.tick_late = np.zeros(n, np.float32)  # s behind schedule when the tick started
    self.pt = np.zeros(m)
    self.cmd = np.zeros((m, 3), np.float32)
    self.obs = np.zeros((m, policy_dim), np.float32)
    self.act = np.zeros((m, 12), np.float32)
    self.infer_s = np.zeros(m, np.float32)
    self.i = self.j = 0
    self.events = []

  def event(self, msg):
    self.events.append((time.time(), msg))
    print(f"[runtime {time.strftime('%H:%M:%S')}] {msg}", flush=True)

  def save(self, path: Path, meta: dict):
    i, j = self.i, self.j
    np.savez_compressed(path, t=self.t[:i], mode=self.mode[:i], state_age=self.state_age[:i], q=self.q[:i],
                        dq=self.dq[:i], tau=self.tau[:i], quat=self.quat[:i], gyro=self.gyro[:i],
                        q_target=self.q_target[:i], kp=self.kp[:i], kd=self.kd[:i], tick_late=self.tick_late[:i],
                        policy_t=self.pt[:j], cmd=self.cmd[:j], obs=self.obs[:j], act=self.act[:j],
                        infer_s=self.infer_s[:j], events=np.array([f"{t:.6f} {m}" for t, m in self.events]),
                        meta=json.dumps(meta))


class Runtime:
  def __init__(self, export_dir: Path, args):
    self.args = args
    self.pol = Policy(export_dir, break_permutation=args.break_permutation,
                      external=("height_map", "height_map_valid") if args.hmap_source != "none" else ())
    self.needs_hmap = any(sl["term"] == "height_map" for sl in self.pol.slots)
    if self.needs_hmap and args.hmap_source == "none":
      raise SystemExit("this policy needs a height map: pass --hmap_source cloud (see go2_deploy/lidar_io.py)")
    self.emap = ElevationMap() if self.needs_hmap else None
    self.pose_buf = PoseBuffer(size=2 * TICK_HZ) if self.needs_hmap else None  # 2 s of tick-rate poses
    self.hm = None
    self.hm_valid = None
    self.cloud = {"pts": None, "stamp": None, "new": False}
    self.pose = {"pos": None, "quat": None, "stamp": None}
    self.map_lock = threading.Lock()
    self.safety = SafetyMonitor(self.pol.joint_range_sdk, self.pol.vel_limit_sdk, self.pol.torque_limit_sdk,
                                SafetyCfg(max_tilt_deg=args.max_tilt_deg))
    self.state = StateBuffer()
    self.log = Log(args.max_s, self.pol.dim)
    self.mode = PASSIVE
    self.fault = None
    self.command = np.zeros(3)
    self.q_target = self.pol.default_sdk.copy()
    self.kp = self.kd = 0.0
    self.stand_from = None
    self.t_mode = time.monotonic()
    self.quit = False
    self.script = json.loads(Path(args.script).read_text()) if args.script else None
    self.script_t0 = None
    self.decim = TICK_HZ // self.pol.rate_hz

  # --- DDS ------------------------------------------------------------------------------------------
  def connect(self):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC
    ChannelFactoryInitialize(self.args.domain, self.args.iface)
    if self.args.robot:
      self.release_sport_mode()
    self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    self.pub.Init()
    self.sub = ChannelSubscriber("rt/lowstate", LowState_)
    self.sub.Init(self.state.on_lowstate, 10)
    self.crc = CRC()
    if self.needs_hmap:
      from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import PoseStamped_
      from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
      from .lidar_io import parse_pointcloud2, pose_from_msg

      def on_cloud(msg):
        pts = parse_pointcloud2(msg)
        with self.map_lock:
          self.cloud.update(pts=pts, stamp=time.monotonic(), new=True)

      def on_pose(msg):
        pos, quat = pose_from_msg(msg)
        with self.map_lock:
          self.pose.update(pos=pos, quat=quat, stamp=time.monotonic())
      self.sub_cloud = ChannelSubscriber(self.args.cloud_topic, PointCloud2_)
      self.sub_cloud.Init(on_cloud, 2)
      self.sub_pose = ChannelSubscriber(self.args.pose_topic, PoseStamped_)
      self.sub_pose.Init(on_pose, 10)
      threading.Thread(target=self.map_worker, daemon=True).start()
    cmd = unitree_go_msg_dds__LowCmd_()
    cmd.head[0], cmd.head[1] = 0xFE, 0xEF
    cmd.level_flag, cmd.gpio = 0xFF, 0
    for i in range(20):
      mc = cmd.motor_cmd[i]
      mc.mode, mc.q, mc.dq, mc.kp, mc.kd, mc.tau = 0x01, POS_STOP_F, VEL_STOP_F, 0.0, 0.0, 0.0
    self.cmd = cmd

  def release_sport_mode(self):
    """ROBOT ONLY: Unitree's sport controller must be off before low-level control (go2_stand_example.py)."""
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    sc, msc = SportClient(), MotionSwitcherClient()
    for c in (sc, msc):
      c.SetTimeout(5.0)
      c.Init()
    _, result = msc.CheckMode()
    while result["name"]:
      self.log.event(f"releasing sport mode '{result['name']}' (stand down first)")
      sc.StandDown()
      msc.ReleaseMode()
      time.sleep(1.0)
      _, result = msc.CheckMode()
    self.log.event("sport mode released")

  def imu_pos_odom(self, quat_imu):
    """IMU position in the odom frame from the odometry pose (assumed to be the base frame; see lidar_io.py)."""
    with self.map_lock:
      pos = self.pose["pos"]
    if pos is None:
      return None
    return pos + quat_to_mat(quat_imu) @ IMU_MOUNT_POS

  def map_worker(self):
    """Integrates each new cloud into the elevation map (off the 500 Hz loop)."""
    from .lidar_io import odom_to_lidar_frame
    while not self.quit:
      with self.map_lock:
        new, pts, arrival = self.cloud["new"], self.cloud["pts"], self.cloud["stamp"]
        self.cloud["new"] = False
      if not new or pts is None:
        time.sleep(0.005)
        continue
      # register at the CAPTURE pose: arrival minus the sensor + transport latency
      t_cap = arrival - self.args.cloud_latency_s
      pose = self.pose_buf.at(t_cap)
      if pose is None:
        continue
      quat, p, q = pose
      if self.args.cloud_frame == "odom":
        pts = odom_to_lidar_frame(pts, quat, p)
      self.emap.integrate(pts, quat, p, t_cap, q)

  def send(self):
    for i in range(12):
      mc = self.cmd.motor_cmd[i]
      mc.q, mc.dq, mc.kp, mc.kd, mc.tau = float(self.q_target[i]), 0.0, self.kp, self.kd, 0.0
    self.cmd.crc = self.crc.Crc(self.cmd)
    self.pub.Write(self.cmd)

  # --- state machine --------------------------------------------------------------------------------
  def set_mode(self, mode, why=""):
    if mode == self.mode:
      return
    self.log.event(f"{MODE_NAMES[self.mode]} -> {MODE_NAMES[mode]}" + (f" ({why})" if why else ""))
    self.mode, self.t_mode = mode, time.monotonic()
    if mode == STAND_UP:
      self.stand_from = self.state.snapshot()[3]
    if mode == POLICY:
      self.pol.reset()
      self.script_t0 = time.monotonic()

  def operator(self, rem: Remote):
    if rem.pressed("L2", "B"):
      self.fault = "operator damp (L2+B)"
    elif rem.pressed("select") and self.mode == DAMP:
      self.fault = None
      self.set_mode(PASSIVE, "reset")
    elif rem.pressed("start") and self.mode == PASSIVE:
      self.set_mode(STAND_UP, "remote start")
    elif rem.pressed("A") and self.mode == STAND:
      self.set_mode(POLICY, "remote A")
    elif rem.pressed("X") and self.mode == POLICY:
      self.set_mode(STAND_UP, "remote X")
    if self.args.command == "remote":
      self.command = rem.command(self.args.vmax_x, self.args.vmax_y, self.args.wmax)

  def keyboard(self):
    for line in sys.stdin:
      k = line.strip().split()
      if not k:
        continue
      if k[0] == "s" and self.mode == PASSIVE:
        self.set_mode(STAND_UP, "key s")
      elif k[0] == "w" and self.mode == STAND:
        self.set_mode(POLICY, "key w")
      elif k[0] == "h" and self.mode == POLICY:
        self.set_mode(STAND_UP, "key h")
      elif k[0] == "d":
        self.fault = "operator damp (key d)"
      elif k[0] == "p" and self.mode == DAMP:
        self.fault = None
        self.set_mode(PASSIVE, "key p")
      elif k[0] == "v" and len(k) == 4:
        self.command = np.clip(np.array([float(x) for x in k[1:]]), [-1, -0.5, -1], [1, 0.5, 1])
        self.log.event(f"command {self.command.tolist()}")
      elif k[0] == "q":
        self.quit = True
        return

  def auto(self, now):
    """--auto (simulation tests): stand up, walk the scripted commands, stand, quit."""
    if self.mode == PASSIVE and now - self.t_mode > 0.5 and self.fault is None:
      self.set_mode(STAND_UP, "auto")
    elif self.mode == STAND and now - self.t_mode > 1.0 and self.script_t0 is None:
      self.set_mode(POLICY, "auto")
    elif self.mode == POLICY and self.script is not None:
      ts = now - self.script_t0
      seg = [s for s in self.script["segments"] if s["t"] <= ts]
      if seg:
        self.command = np.array(seg[-1]["cmd"], float)
      if ts > self.script["duration"]:
        self.set_mode(STAND_UP, "script done")
    elif self.mode == STAND and self.script_t0 is not None and now - self.t_mode > 1.0:
      self.quit = True
    elif self.mode == DAMP and now - self.t_mode > 2.0:
      self.quit = True

  # --- main loop ----------------------------------------------------------------------------------------
  def run(self):
    self.connect()
    if not self.args.auto and self.args.command != "script":
      threading.Thread(target=self.keyboard, daemon=True).start()
    self.log.event(f"running: domain {self.args.domain}, iface {self.args.iface}, policy {self.pol.rate_hz} Hz, "
                   f"LowCmd {TICK_HZ} Hz")
    dt = 1.0 / TICK_HZ
    t_next = time.perf_counter()
    tick = 0
    lg = self.log
    t_end = time.monotonic() + self.args.max_s - 1.0
    try:
      while not self.quit and time.monotonic() < t_end:
        late = time.perf_counter() - t_next
        now = time.monotonic()
        stamp, quat, gyro, q, dq, tau, rem = self.state.snapshot()
        if self.pose_buf is not None:
          p_tick = self.imu_pos_odom(quat)
          if p_tick is not None:
            self.pose_buf.push(now, quat, p_tick, q)
        self.operator(rem)
        if self.args.auto:
          self.auto(now)
        # safety (always on outside PASSIVE / DAMP)
        if self.mode in (STAND_UP, STAND, POLICY) and self.fault is None:
          self.fault = self.safety.check(now, stamp, quat, q, dq, check_joints=self.mode != STAND_UP)
        if self.fault is not None and self.mode != DAMP:
          self.set_mode(DAMP, self.fault)
        # targets
        if self.mode == PASSIVE:
          self.kp, self.kd, self.q_target = 0.0, 0.0, q.copy()
        elif self.mode == DAMP:
          self.kp, self.kd, self.q_target = 0.0, DAMP_KD, q.copy()
        elif self.mode == STAND_UP:
          s = min((now - self.t_mode) / STAND_UP_S, 1.0)
          self.kp, self.kd = self.pol.kp, self.pol.kd
          self.q_target = (1 - s) * self.stand_from + s * self.pol.default_sdk
          if s >= 1.0:
            self.set_mode(STAND, "standing")
        elif self.mode == STAND:
          self.kp, self.kd, self.q_target = self.pol.kp, self.pol.kd, self.pol.default_sdk.copy()
        elif self.mode == POLICY and tick % self.decim == 0:
          t0 = time.perf_counter()
          if self.needs_hmap:
            with self.map_lock:
              c_stamp = self.cloud["stamp"]
            if c_stamp is None or now - c_stamp > 0.5:
              self.fault = "LiDAR cloud stale (> 0.5 s)"
            # re-crop every policy tick; --map_hold_10hz restores the training-style hold
            if self.hm is None or not self.args.map_hold_10hz or tick % (self.decim * 5) == 0:
              p = self.imu_pos_odom(quat)
              if p is not None:
                self.hm, self.hm_valid = self.emap.query(quat, p, now, with_valid=True)
              else:
                self.hm, self.hm_valid = np.zeros(len(self.emap.crop)), np.zeros(len(self.emap.crop))
          obs = self.pol.observe(quat, gyro, q, dq, self.command, self.hm, self.hm_valid)
          self.q_target, a = self.pol.step(obs)
          self.kp, self.kd = self.pol.kp, self.pol.kd
          j = lg.j
          if j < len(lg.pt):
            lg.pt[j], lg.cmd[j], lg.obs[j], lg.act[j] = time.time(), self.command, obs, a
            lg.infer_s[j] = time.perf_counter() - t0
            lg.j += 1
        self.send()
        i = lg.i
        if i < len(lg.t):
          lg.t[i], lg.mode[i], lg.state_age[i] = time.time(), self.mode, (now - stamp) if stamp else -1
          lg.q[i], lg.dq[i], lg.tau[i], lg.quat[i], lg.gyro[i] = q, dq, tau, quat, gyro
          lg.q_target[i], lg.kp[i], lg.kd[i], lg.tick_late[i] = self.q_target, self.kp, self.kd, late
          lg.i += 1
        tick += 1
        t_next += dt
        rest = t_next - time.perf_counter()
        if rest > 0.0005:
          time.sleep(rest - 0.0005)
        while time.perf_counter() < t_next:
          pass
        if rest < -0.1:  # far behind (machine stalled): resynchronise instead of bursting
          t_next = time.perf_counter()
    except KeyboardInterrupt:
      self.log.event("Ctrl-C")
    finally:
      # leave the motors damped
      self.kp, self.kd = 0.0, DAMP_KD
      for _ in range(50):
        self.q_target = self.state.snapshot()[3]
        self.send()
        time.sleep(dt)
      meta = {"export_dir": str(self.args.export_dir), "args": {k: str(v) for k, v in vars(self.args).items()},
              "fault": self.fault, "policy_sha256": self.pol.dep["policy"]["sha256"]}
      out = Path(self.args.log or f"runtime_{time.strftime('%Y%m%d_%H%M%S')}.npz")
      lg.save(out, meta)
      print(f"[runtime] log -> {out}", flush=True)


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("export_dir", type=Path, help="<run>/exported (policy.onnx + deploy.yaml)")
  g = p.add_mutually_exclusive_group(required=True)
  g.add_argument("--sim", action="store_true", help="unitree_mujoco on this machine: domain 1, interface lo")
  g.add_argument("--robot", action="store_true", help="REAL ROBOT: releases sport mode, domain 0")
  p.add_argument("--iface", default=None, help="network interface (default: lo with --sim, required with --robot)")
  p.add_argument("--domain", type=int, default=None)
  p.add_argument("--command", choices=["remote", "keyboard", "script"], default="keyboard")
  p.add_argument("--script", default=None, help="JSON {duration, segments: [{t, cmd: [vx, vy, wz]}]} (policy time)")
  p.add_argument("--auto", action="store_true", help="simulation tests only: automatic stand-up / walk / stop")
  p.add_argument("--vmax_x", type=float, default=0.5, help="remote: m/s at full stick (start low on hardware)")
  p.add_argument("--vmax_y", type=float, default=0.3)
  p.add_argument("--wmax", type=float, default=0.5)
  p.add_argument("--max_tilt_deg", type=float, default=60.0)
  p.add_argument("--max_s", type=float, default=600.0, help="hard stop and log size")
  p.add_argument("--log", default=None)
  p.add_argument("--break_permutation", action="store_true", help="negative control (simulation only)")
  p.add_argument("--hmap_source", choices=["none", "cloud"], default="none",
                 help="height-map policies: LiDAR cloud + odometry pose -> go2_deploy.elevation_map (UNVERIFIED on hardware)")
  p.add_argument("--cloud_topic", default="rt/utlidar/cloud")
  p.add_argument("--cloud_frame", choices=["lidar", "odom"], default="lidar")
  p.add_argument("--cloud_latency_s", type=float, default=0.0,
                 help="capture-to-arrival latency of a LiDAR cloud (s); scans are registered at the pose at arrival - "
                      "this. MUST be measured on the robot")
  p.add_argument("--map_hold_10hz", action="store_true",
                 help="legacy: hold the policy map at 10 Hz instead of re-querying every policy tick")
  p.add_argument("--pose_topic", default="rt/utlidar/robot_pose")
  a = p.parse_args(argv)
  if a.robot:
    if a.auto or a.break_permutation:
      p.error("--auto / --break_permutation are simulation-only")
    if not a.iface:
      p.error("--robot needs --iface (the interface on the robot's 192.168.123.x network)")
    print("REAL ROBOT. The robot must be suspended or lying with clear space; an operator must hold the remote "
          "(L2+B = damp). Type 'yes' to continue:", flush=True)
    if input().strip() != "yes":
      sys.exit("aborted")
  a.domain = a.domain if a.domain is not None else (1 if a.sim else 0)
  a.iface = a.iface or ("lo" if a.sim else None)
  if a.script:
    a.command = "script"
  Runtime(a.export_dir, a).run()


if __name__ == "__main__":
  main()
