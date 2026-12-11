"""End-to-end check of the Go2 sensor layer (CPU MuJoCo vs MJX, terrain vs ray-cast, SDK order).

  MUJOCO_GL=egl python tools/check_sensors.py      # writes tools/out/*.png and contract/*.yaml

Exit code 1 if any check fails.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from go2_mjx import go2_constants as c
from go2_mjx import obs as O
from go2_mjx import sensors as S
from go2_mjx.terrain import TerrainCfg, load_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tools" / "out"
CONTRACT = ROOT / "contract"
OUT.mkdir(parents=True, exist_ok=True)
CONTRACT.mkdir(exist_ok=True)

results = []


def check(name, ok, detail=""):
  results.append((name, bool(ok)))
  print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def settle_cpu(m, seconds=2.0):
  d = mujoco.MjData(m)
  mujoco.mj_resetDataKeyframe(m, d, 0)
  d.ctrl[:] = c.DEFAULT_POSE
  for _ in range(int(seconds / m.opt.timestep)):
    mujoco.mj_step(m, d)
  return d


def settle_mjx(m, seconds=2.0):
  mx = mjx.put_model(m)
  d0 = mujoco.MjData(m)
  mujoco.mj_resetDataKeyframe(m, d0, 0)
  dx = mjx.put_data(m, d0).replace(ctrl=jnp.asarray(c.DEFAULT_POSE))
  n = int(seconds / m.opt.timestep)
  step = jax.jit(lambda d: jax.lax.fori_loop(0, n, lambda i, d: mjx.step(mx, d), d))
  return mx, step(dx)


# ---------------------------------------------------------------------------------------------
print("== 1. flat ground, standing at home pose (CPU MuJoCo) ==")
m = load_model("flat")
sens = S.Go2Sensors.from_model(m)
d = settle_cpu(m)
imu = sens.imu(d)
g = np.asarray(S.projected_gravity(imu["quat"]))
fn = np.asarray(sens.foot_normal_force(d))
mg = sens.total_mass * c.GRAVITY
base_z = float(d.sensordata[sens.base_pos][2])
print(f"   total mass {sens.total_mass:.3f} kg, base (imu site) height {base_z:.3f} m, foot Fn {fn.round(1)} N")
check("gravity ~ (0,0,-1)", np.allclose(g, [0, 0, -1], atol=0.02), g.round(4))
check("gyro ~ 0", np.allclose(imu["gyro"], 0, atol=0.02), np.asarray(imu["gyro"]).round(4))
check("accelerometer ~ (0,0,+9.81)", np.allclose(imu["acc"], [0, 0, 9.81], atol=0.3), np.asarray(imu["acc"]).round(3))
check("4 feet in contact", np.all(fn > S.FootForceCfg().contact_threshold_newton), fn.round(1))
check("sum foot normal force ~ m g (+-10%)", abs(fn.sum() - mg) / mg < 0.10, f"{fn.sum():.1f} vs {mg:.1f} N")
hm = np.asarray(sens.height_map(d))
check("flat height map ~ 0 (base at nominal +-5 cm)", np.all(np.abs(hm) < 0.05),
      f"mean {hm.mean():+.3f} (nominal_base_height={sens.grid.nominal_base_height}, measured imu z={base_z:.3f})")

print("== 2. MJX agrees with CPU MuJoCo ==")
mx, dx = settle_mjx(m)
sd_cpu, sd_mjx = d.sensordata, np.asarray(dx.sensordata)
idx = np.concatenate([sens.imu_quat, sens.imu_gyro, sens.imu_acc, sens.base_pos])
err = np.max(np.abs(sd_cpu[idx] - sd_mjx[idx]))
check("IMU + base pos CPU vs MJX (<=1e-2)", err <= 1e-2, f"max abs diff {err:.2e}")
fn_mjx = np.asarray(sens.foot_normal_force(dx))
check("foot normal force CPU vs MJX (<=5%)", np.allclose(fn, fn_mjx, rtol=0.05, atol=1.0), f"{fn.round(1)} vs {fn_mjx.round(1)}")

terms = O.make_terms(sens.grid)
names = O.term_names(("proprio", "contact", "terrain", "privileged"))
ctx_fn = lambda dd: O.sensor_context(sens, dd, jnp.zeros(3), jnp.zeros(12))
obs_fn = jax.jit(jax.vmap(lambda dd, k: O.build_obs(terms, names, ctx_fn(dd), k)))
batch = jax.tree.map(lambda x: jnp.broadcast_to(x, (1024,) + x.shape), dx)
o = obs_fn(batch, jax.random.split(jax.random.PRNGKey(0), 1024))
check("jit(vmap) obs over 1024 envs", o.shape[0] == 1024 and bool(jnp.all(jnp.isfinite(o))), f"obs shape {tuple(o.shape)}")

print("== 3. SDK joint order ==")
sim = np.arange(12)
check("sdk<->sim round trip", np.array_equal(c.sdk_to_sim(c.sim_to_sdk(sim)), sim))
d2 = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d2, 0)
d2.ctrl[:] = c.DEFAULT_POSE
fr_thigh = c.JOINT_NAMES_SIM.index("FR_thigh_joint")
d2.ctrl[fr_thigh] += 0.4
for _ in range(100):
  mujoco.mj_step(m, d2)
moved = np.abs(c.sim_to_sdk(np.asarray(sens.joints(d2)["q"]) - c.DEFAULT_POSE))
check("FR_thigh wiggle lands at SDK index 1 (FR_1)", int(np.argmax(moved)) == 1, f"SDK |dq| {moved.round(2)}")
check("feet sim->SDK order FR,FL,RR,RL", [c.FEET_GEOMS[i] for i in c.FEET_SDK_FROM_SIM] == list(c.LEGS_SDK))

print("== 4. rough heightfield ==")
mr = load_model("rough", TerrainCfg(seed=1))
sr = S.Go2Sensors.from_model(mr)
dr = mujoco.MjData(mr)
mujoco.mj_forward(mr, dr)
rng = np.random.default_rng(0)
errs = []
for _ in range(200):
  xy = rng.uniform(-9.5, 9.5, 2)
  start = np.array([xy[0], xy[1], 2.0])
  geomid = np.zeros(1, np.int32)
  dist = mujoco.mj_ray(mr, dr, start, np.array([0, 0, -1.0]), None, 1, -1, geomid)
  errs.append(abs((2.0 - dist) - float(sr.terrain_height(jnp.asarray(xy)))))
errs = np.array(errs)
check("hfield bilinear lookup vs mj_ray (200 pts, max <=1.5 cm)", errs.max() <= 0.015,
      f"mean {errs.mean()*1000:.1f} mm, max {errs.max()*1000:.1f} mm")
mxr, dxr = settle_mjx(mr, 3.0)
fn_r = np.asarray(sr.foot_normal_force(dxr))
gr = np.asarray(S.projected_gravity(sr.imu(dxr)["quat"]))
check("MJX: robot stands on rough scene spawn pad", gr[2] < -0.95 and np.all(fn_r > S.FootForceCfg().contact_threshold_newton), f"gravity z {gr[2]:.3f}, Fn {fn_r.round(1)}")

print("== 5. foot-force and elevation-map corruption models ==")
k = jax.random.PRNGKey(1)
gain, off = S.sample_foot_force_dr(k)
raw = S.foot_force_raw(jnp.asarray(fn), k, gain, off)
contact = S.foot_contact_from_raw(raw)
check("raw foot_force -> contact bits all 1 when standing", bool(jnp.all(contact == 1)), f"raw {np.asarray(raw)}")
raw0 = S.foot_force_raw(jnp.zeros(4), k, gain, off)
check("raw foot_force -> contact bits all 0 in the air", bool(jnp.all(S.foot_contact_from_raw(raw0) == 0)), f"raw {np.asarray(raw0)}")
hm_c = S.corrupt_height_map(jnp.asarray(hm), k, jnp.asarray(0.02))
check("corrupted height map finite and clipped", bool(jnp.all(jnp.abs(hm_c) <= 1.0)))

print("== 6. contracts, images ==")
for name, groups in {"proprio": ("proprio",), "proprio_contact": ("proprio", "contact"),
                     "proprio_contact_terrain": ("proprio", "contact", "terrain"),
                     "critic": ("proprio", "contact", "terrain", "imu_acc", "effort", "privileged")}.items():
  ct = O.export_contract(terms, groups, CONTRACT / f"obs_{name}.yaml",
                         extra={"height_grid": {"shape": list(sens.grid.shape), "x_range": list(sens.grid.x_range),
                                                "y_range": list(sens.grid.y_range), "resolution": sens.grid.resolution,
                                                "nominal_base_height": sens.grid.nominal_base_height}})
  print(f"   contract/obs_{name}.yaml: {ct['obs_dim']} dims")
  if name == "proprio":
    check("proprio contract is 45 dims, every slot has an sdk_source",
          ct["obs_dim"] == 45 and all(s["sdk_source"] for s in ct["slots"]))

try:
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  dr2 = mujoco.MjData(mr)
  mujoco.mj_resetDataKeyframe(mr, dr2, 0)
  # stand the robot (no sim, just placed) just in front of the nearest staircase patch, facing +x
  X, Y = np.meshgrid(np.linspace(-9, 9, 181), np.linspace(-9, 9, 181))
  Hs = np.asarray(sr.terrain_height(jnp.stack([X, Y], -1)))
  edge = (Hs > 0.09) & (Hs < 0.11) & (np.hypot(X, Y) > 1.2)  # first stair riser
  j = np.argmin(np.where(edge, np.hypot(X, Y), np.inf))
  ex, ey = X.ravel()[j], Y.ravel()[j]
  dr2.qpos[:3] = [ex - 0.35, ey, float(sr.terrain_height(jnp.asarray([ex - 0.35, ey]))) + 0.30]
  mujoco.mj_forward(mr, dr2)
  with mujoco.Renderer(mr, 480, 640) as r:
    r.update_scene(dr2, camera="front_camera")
    plt.imsave(OUT / "front_camera.png", r.render())
    r.update_scene(dr2, camera="track")
    plt.imsave(OUT / "track_camera.png", r.render())
  hm2 = np.asarray(sr.height_map(dr2)).reshape(sr.grid.shape)
  fig, ax = plt.subplots(1, 2, figsize=(10, 4))
  x = np.linspace(-9.5, 9.5, 400)
  X, Y = np.meshgrid(x, x)
  H = np.asarray(sr.terrain_height(jnp.stack([X, Y], -1)))
  ax[0].imshow(H, origin="lower", extent=[-9.5, 9.5, -9.5, 9.5], cmap="terrain")
  ax[0].plot(*dr2.qpos[:2], "r^")
  ax[0].set_title("rough terrain (m), robot = red")
  im = ax[1].imshow(hm2.T, origin="lower", extent=[*sr.grid.x_range, *sr.grid.y_range], cmap="coolwarm", vmin=-0.3, vmax=0.3)
  ax[1].set_title("height_map obs (base frame, +x forward)")
  fig.colorbar(im, ax=ax[1])
  fig.savefig(OUT / "height_map.png", dpi=110, bbox_inches="tight")
  check("rendered front_camera.png, track_camera.png, height_map.png", True, str(OUT))
except Exception as e:  # rendering needs a GL context; not a sensor failure
  print(f"[SKIP] rendering: {e!r}")

failed = [n for n, ok in results if not ok]
print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
sys.exit(1 if failed else 0)
