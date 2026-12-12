"""Seeded, deterministic evaluation of a trained Go2 joystick policy in MJX.

  python tools/eval_policy.py logs/Go2JoystickFlat/<run>
  python tools/eval_policy.py logs/Go2JoystickRough/<run> --terrain eval_rough eval_extended eval_heldout

Per frozen command set: N envs x 20 s, fixed-seed DR and latency, no pushes, first second excluded.
Writes <run>/eval_<tag>.json and a CPU MuJoCo render of the best-scoring env (<run>/eval_<tag>.mp4).

Metrics: CoT = sum(|tau*dq|) / (m g sum(speed))  [primary; moving commands only]
         falls / 1000 steps, lin/yaw tracking RMSE, foot slip (m/s, summed over feet in contact),
         stand drift (horizontal base displacement over 10 s with a zero command).
"""

import argparse
import functools
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")
os.environ.setdefault("MUJOCO_GL", "egl")

import jax
import jax.numpy as jnp
import mediapy
import mujoco
import numpy as np
from brax.io import model as brax_model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from mujoco_playground._src import wrapper

import go2_mjx.compat  # noqa: F401
from go2_mjx.envs import EVAL_SCENES, make_env, randomizer_for

_FFMPEG = Path(sys.executable).parent / "ffmpeg"  # conda-forge ffmpeg inside the env (no system install needed)
if _FFMPEG.exists():
  mediapy.set_ffmpeg(str(_FFMPEG))


def write_video(path: Path, frames, fps: int):
  """Videos are optional: a missing encoder must never cost the metrics (JSON is written before this)."""
  try:
    try:  # hosts without a system ffmpeg: imageio-ffmpeg's bundled binary
      import imageio_ffmpeg
      mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    except ImportError:
      pass
    mediapy.write_video(str(path), frames, fps=fps)
    return True
  except Exception as e:  # noqa: BLE001
    print(f"WARNING: video {path.name} not written: {e}")
    return False

COMMAND_SETS = {
    "stand": [0.0, 0.0, 0.0],
    "fwd_0.5": [0.5, 0.0, 0.0],
    "fwd_1.0": [1.0, 0.0, 0.0],
    "back_0.5": [-0.5, 0.0, 0.0],
    "lat_0.5": [0.0, 0.5, 0.0],
    "yaw_+1": [0.0, 0.0, 1.0],
    "yaw_-1": [0.0, 0.0, -1.0],
}
VIDEO_SETS = ("fwd_1.0", "lat_0.5", "yaw_+1", "stand")
GATES = {"falls_per_1000": 1.0, "lin_rmse": 0.2, "yaw_rmse": 0.3, "stand_drift_10s": 0.1}


def eval_overrides(cfg: dict, joint_damping: float | None = None) -> dict:
  """Env overrides for evaluation: the run's actor groups and nominal joint damping (no DR on it), no pushes,
  fixed commands. `joint_damping` evaluates at another nominal damping (e.g. Unitree's 0.1 for runs trained at
  menagerie's 2.0)."""
  jd = cfg["env_config"].get("joint_damping", -1.0) if joint_damping is None else joint_damping
  return {"actor_groups": cfg["env_config"]["actor_groups"], "pert_config.enable": False,
          "command_config.mean_resample_s": 1e9, "command_config.heading_mode": False, "joint_damping": float(jd)}


def load_policy(run: Path, env, checkpoint: str | None = None):
  cfg = json.loads((run / "config.json").read_text())
  nf = cfg["ppo"]["network_factory"]
  net = ppo_networks.make_ppo_networks(
      env.observation_size, env.action_size,
      preprocess_observations_fn=running_statistics.normalize if cfg["ppo"]["normalize_observations"] else
      (lambda x, y: x),
      policy_hidden_layer_sizes=tuple(nf["policy_hidden_layer_sizes"]),
      value_hidden_layer_sizes=tuple(nf["value_hidden_layer_sizes"]),
      policy_obs_key=nf["policy_obs_key"], value_obs_key=nf["value_obs_key"])
  if checkpoint:
    from brax.training.agents.ppo import checkpoint as ppo_ckpt
    params = ppo_ckpt.load(str((run / "checkpoints" / checkpoint).resolve()))
  else:
    params = brax_model.load_params(str(run / "params.pkl"))
  return ppo_networks.make_inference_fn(net)(params, deterministic=True), cfg


def evaluate(run: Path, n: int, seed: int, tag: str, video: bool, checkpoint: str | None = None,
             joint_damping: float | None = None):
  cfg = json.loads((run / "config.json").read_text())
  overrides = eval_overrides(cfg, joint_damping)
  # rough runs on flat ground: without a task the rough env would load its curriculum grid
  task = "eval_flat" if cfg["env"] == "Go2JoystickRough" else None
  env = make_env(cfg["env"], overrides=overrides, task=task)
  policy, _ = load_policy(run, env, checkpoint)
  rf = functools.partial(randomizer_for(env), rng=jax.random.split(jax.random.PRNGKey(seed + 1000), n))
  venv = wrapper.BraxDomainRandomizationVmapWrapper(env, rf)  # no autoreset: we track `alive` ourselves
  T, skip = env.config.episode_length, int(round(1.0 / env.dt))
  mg = float(np.sum(env.mj_model.body_mass)) * 9.81

  @jax.jit
  def run_set(cmd):
    s = venv.reset(jax.random.split(jax.random.PRNGKey(seed), n))
    s = s.replace(info={**s.info, "command": jnp.tile(cmd, (n, 1))})
    xy0 = s.data.qpos[:, :2]

    def body(carry, t):
      s, alive = carry
      a, _ = jax.vmap(policy)(s.obs, jax.random.split(jax.random.PRNGKey(0), n))
      s = venv.step(s, a)
      m = s.metrics
      w = (alive & (t >= skip)).astype(jnp.float32)
      rec = {"alive_steps": alive.astype(jnp.float32), "falls": s.done * alive, "w": w,
             "lin_se": m["lin_vel_err"] ** 2 * w, "yaw_se": m["ang_vel_err"] ** 2 * w,
             "power": m["power"] * w, "speed": m["speed"] * w, "slip": m["slip"] * w}
      alive = alive & (s.done == 0)
      return (s, alive), (rec, s.data.qpos)

    (s, alive), (rec, qpos) = jax.lax.scan(body, (s, jnp.ones(n, bool)), jnp.arange(T))
    per_env = jax.tree.map(lambda x: x.sum(0), rec)
    drift = jnp.linalg.norm(qpos[T // 2 - 1, :, :2] - xy0, axis=-1)  # after 10 s
    return per_env, alive, drift, qpos

  results, clips = {}, []
  for name, cmd in COMMAND_SETS.items():
    per_env, alive, drift, qpos = run_set(jnp.asarray(cmd))
    pe = {k: np.asarray(v) for k, v in per_env.items()}
    W = pe["w"].sum()
    r = {
        "command": cmd,
        "falls_per_1000": float(pe["falls"].sum() / pe["alive_steps"].sum() * 1000),
        "fell_frac": float(1 - np.asarray(alive).mean()),
        "lin_rmse": float(np.sqrt(pe["lin_se"].sum() / W)),
        "yaw_rmse": float(np.sqrt(pe["yaw_se"].sum() / W)),
        "slip": float(pe["slip"].sum() / W),
        "mean_speed": float(pe["speed"].sum() / W),
        "mean_power_W": float(pe["power"].sum() / W),
    }
    if np.linalg.norm(cmd) > 0:
      r["cot"] = float(pe["power"].sum() / (mg * pe["speed"].sum()))
    else:
      r["stand_drift_10s"] = float(np.median(np.asarray(drift)))
    results[name] = r
    print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    if video and name in VIDEO_SETS:
      score = (pe["lin_se"] + pe["yaw_se"]) / np.maximum(pe["w"], 1) + 1e3 * (~np.asarray(alive))
      best = int(np.argmin(score))
      clips.append((name, best, np.asarray(qpos[:, best])))

  translating = [results[k] for k in ("fwd_0.5", "fwd_1.0", "back_0.5", "lat_0.5")]  # CoT is meaningless for turning in place
  summary = {
      "cot_mean": float(np.mean([r["cot"] for r in translating])),
      "falls_per_1000": float(np.mean([r["falls_per_1000"] for r in results.values()])),
      "lin_rmse": float(np.mean([results[k]["lin_rmse"] for k in ("fwd_0.5", "fwd_1.0", "back_0.5", "lat_0.5")])),
      "yaw_rmse": float(np.mean([results[k]["yaw_rmse"] for k in ("yaw_+1", "yaw_-1")])),
      "stand_drift_10s": results["stand"]["stand_drift_10s"],
  }
  gates = {k: summary[k] < v for k, v in GATES.items()}
  out = {"run": str(run), "seed": seed, "num_envs": n, "dr": True, "pushes": False,
         "summary": summary, "gates": gates, "gates_pass": all(gates.values()), "sets": results}
  (run / f"eval_{tag}.json").write_text(json.dumps(out, indent=2))
  print(json.dumps({"summary": summary, "gates": gates}, indent=2))

  if video:
    m = env.mj_model
    d = mujoco.MjData(m)
    frames = []
    with mujoco.Renderer(m, 360, 640) as r:
      for name, best, qp in clips:
        for q in qp[: env.config.episode_length // 2 : 2]:  # 10 s at 25 fps
          d.qpos[:] = q
          mujoco.mj_forward(m, d)
          r.update_scene(d, camera="track")
          frames.append(r.render())
    write_video(run / f"eval_{tag}.mp4", frames, int(round(1 / (2 * env.dt))))
    print("video:", run / f"eval_{tag}.mp4", "| clips:", [(c[0], c[1]) for c in clips])
  return out


# Terrain worlds (frozen, seed 20260914): the ANYmal eval_rough / eval_extended / eval_heldout protocol
TERRAIN_T = 500  # 10 s: long enough to cross ~2 tiles at the commanded speed
DIFF_BINS = (0.0, 1 / 3, 2 / 3, 1.0001)


def evaluate_terrain(run: Path, scene: str, n: int, seed: int, video: bool, checkpoint: str | None = None,
                     joint_damping: float | None = None):
  """Envs spread over every tile (env i -> tile i % (rows*cols)), each with a fixed seeded forward command
  vx ~ U(0.3, 1.0) in its random spawn heading. Every step is attributed to the terrain kind and difficulty
  bin *under the robot* (not the spawn tile), so falls / CoT / slip are per terrain, as in the ANYmal evals."""
  cfg = json.loads((run / "config.json").read_text())
  overrides = eval_overrides(cfg, joint_damping)
  env = make_env("Go2JoystickRough", overrides=overrides, task=scene)
  policy, _ = load_policy(run, env, checkpoint)
  g = env.grid
  rf = functools.partial(randomizer_for(env), rng=jax.random.split(jax.random.PRNGKey(seed + 1000), n))
  venv = wrapper.BraxDomainRandomizationVmapWrapper(env, rf)
  mg = float(np.sum(env.mj_model.body_mass)) * 9.81
  K = len(g.kind_names)
  kind_idx = jnp.asarray(g.kind_index)
  diff_bin = jnp.asarray(np.digitize(g.difficulty, DIFF_BINS) - 1)
  nb = len(DIFF_BINS) - 1
  tiles = np.arange(n) % (g.cfg.rows * g.cfg.cols)
  rows_, cols_ = jnp.asarray(tiles // g.cfg.cols), jnp.asarray(tiles % g.cfg.cols)
  x0 = -g.size[0] / 2 + g.cfg.border
  y0 = -g.size[1] / 2 + g.cfg.border
  cmds = jnp.zeros((n, 3)).at[:, 0].set(jax.random.uniform(jax.random.PRNGKey(seed + 7), (n,), minval=0.3, maxval=1.0))

  def where_am_i(xy):
    r = jnp.floor((xy[:, 0] - x0) / g.cfg.tile).astype(int)
    c = jnp.floor((xy[:, 1] - y0) / g.cfg.tile).astype(int)
    inside = (r >= 0) & (r < g.cfg.rows) & (c >= 0) & (c < g.cfg.cols)
    r, c = jnp.clip(r, 0, g.cfg.rows - 1), jnp.clip(c, 0, g.cfg.cols - 1)
    return jnp.where(inside, kind_idx[r, c], K), jnp.where(inside, diff_bin[r, c], nb)  # K / nb = border

  @jax.jit
  def run_all():
    s = venv.reset(jax.random.split(jax.random.PRNGKey(seed), n))
    q = jax.vmap(env._place)(rows_, cols_, jax.random.split(jax.random.PRNGKey(seed + 3), n))
    s = s.replace(data=s.data.replace(qpos=q, qvel=jnp.zeros_like(s.data.qvel)),
                  info={**s.info, "command": cmds, "terrain_level": rows_, "terrain_col": cols_})
    start = q[:, :2]

    def body(carry, t):
      s, alive = carry
      a, _ = jax.vmap(policy)(s.obs, jax.random.split(jax.random.PRNGKey(0), n))
      k, b = where_am_i(s.data.qpos[:, :2])
      s = venv.step(s, a)
      m = s.metrics
      w = alive.astype(jnp.float32)
      ok = jax.nn.one_hot(k, K + 1) * w[:, None]
      ob = jax.nn.one_hot(b, nb + 1) * w[:, None]
      fell = s.done * w
      rec = {"steps_k": ok.sum(0), "falls_k": (ok * fell[:, None]).sum(0),
             "power_k": (ok * m["power"][:, None]).sum(0), "speed_k": (ok * m["speed"][:, None]).sum(0),
             "slip_k": (ok * m["slip"][:, None]).sum(0), "linse_k": (ok * (m["lin_vel_err"] ** 2)[:, None]).sum(0),
             "steps_b": ob.sum(0), "falls_b": (ob * fell[:, None]).sum(0)}
      alive = alive & (s.done == 0)
      return (s, alive), (rec, s.data.qpos, alive)

    (s, alive), (rec, qpos, alive_t) = jax.lax.scan(body, (s, jnp.ones(n, bool)), jnp.arange(TERRAIN_T))
    rec = jax.tree.map(lambda x: x.sum(0), rec)
    heading = jnp.stack([jnp.cos(jax.vmap(lambda qq: 2 * jnp.arctan2(qq[6], qq[3]))(q)),
                         jnp.sin(jax.vmap(lambda qq: 2 * jnp.arctan2(qq[6], qq[3]))(q))], -1)
    progress = jnp.sum((qpos[-1, :, :2] - start) * heading, -1) / (cmds[:, 0] * TERRAIN_T * env.dt)
    # curb worlds: farthest square-ring distance from the spawn tile's centre reached while still alive
    centre = jnp.asarray(g.origins)[rows_, cols_, :2]
    cheb = jnp.max(jnp.abs(qpos[:, :, :2] - centre[None]), -1)
    reach = jnp.max(jnp.where(alive_t, cheb, 0.0), 0)
    return rec, alive, progress, qpos, reach

  rec, alive, progress, qpos, reach = run_all()
  rec = {k: np.asarray(v) for k, v in rec.items()}
  names = list(g.kind_names) + ["border"]
  per_kind = {}
  for i, nm in enumerate(names):
    st = rec["steps_k"][i]
    if st < 1:
      continue
    per_kind[nm] = {"steps": int(st), "falls_per_1000": float(rec["falls_k"][i] / st * 1000),
                    "cot": float(rec["power_k"][i] / (mg * max(rec["speed_k"][i], 1e-6))),
                    "slip": float(rec["slip_k"][i] / st), "lin_rmse": float(np.sqrt(rec["linse_k"][i] / st))}
  per_bin = {f"d{DIFF_BINS[i]:.2f}-{min(DIFF_BINS[i + 1], 1):.2f}": float(rec["falls_b"][i] / max(rec["steps_b"][i], 1) * 1000)
             for i in range(nb)}
  tot = {k: rec[k][:K].sum() for k in ("steps_k", "falls_k", "power_k", "speed_k", "slip_k", "linse_k")}
  summary = {"falls_per_1000": float(tot["falls_k"] / tot["steps_k"] * 1000),
             "cot": float(tot["power_k"] / (mg * tot["speed_k"])),
             "slip": float(tot["slip_k"] / tot["steps_k"]),
             "lin_rmse": float(np.sqrt(tot["linse_k"] / tot["steps_k"])),
             "fell_frac": float(1 - np.asarray(alive).mean()),
             "progress_median": float(np.median(np.asarray(progress)))}
  from go2_mjx import subterrains as ST
  reach = np.asarray(reach)
  v = np.asarray(cmds[:, 0])
  tile_kind = np.asarray(g.kind_index)[tiles // g.cfg.cols, tiles % g.cfg.cols]
  course_kinds = [k for k in range(K) if g.kind_names[k] in ST.COURSE_CROSSED_R]
  for k in course_kinds:  # fixed courses (subterrains.COURSES): crossed = reached the end ring before any fall
    nm, m = g.kind_names[k], tile_kind == k
    sfx = "" if len(course_kinds) == 1 else "_" + nm.replace("unitree_", "")
    R = ST.COURSE_CROSSED_R[nm]
    summary["crossed" + sfx] = float(np.mean(reach[m] >= R))
    summary["crossed_vx_le_0.6" + sfx] = float(np.mean(reach[m & (v <= 0.6)] >= R))
    summary["reach_median" + sfx] = float(np.median(reach[m]))
    if nm == "unitree_curbs":
      summary["climbed_curb1"] = float(np.mean(reach[m] >= 1.25))
  out = {"run": str(run), "scene": scene, "terrain_seed": g.cfg.seed, "seed": seed, "num_envs": n,
         "horizon_s": TERRAIN_T * env.dt, "dr": True, "pushes": False, "summary": summary,
         "falls_per_1000_by_difficulty": per_bin, "by_kind": per_kind}
  tag = scene + (f"_{checkpoint}" if checkpoint else "") + (f"_jd{joint_damping:g}" if joint_damping is not None else "")
  (run / f"eval_{tag}.json").write_text(json.dumps(out, indent=2))
  print(f"== {scene}:", json.dumps(summary))
  print("   falls/1000 by difficulty:", {k: round(v, 2) for k, v in per_bin.items()})
  for nm, r in per_kind.items():
    print(f"   {nm:20s} " + " ".join(f"{k}={v:.3g}" for k, v in r.items()))

  if video:  # per kind (up to 4), the best-progress surviving env that spawned on a hard tile
    prog, al = np.asarray(progress), np.asarray(alive)
    hard = np.asarray(g.difficulty)[tiles // g.cfg.cols, tiles % g.cfg.cols] > 0.5
    kinds_spawn = np.asarray(g.kind_index)[tiles // g.cfg.cols, tiles % g.cfg.cols]
    clips = []
    for ki in np.unique(kinds_spawn)[:4]:
      cand = np.where((kinds_spawn == ki) & hard & al)[0]
      if len(cand):
        clips.append((names[ki], int(cand[np.argmax(prog[cand])])))
    m, d = env.mj_model, mujoco.MjData(env.mj_model)
    frames = []
    with mujoco.Renderer(m, 360, 640) as r:
      for _, i in clips:
        for q in np.asarray(qpos[::2, i]):
          d.qpos[:] = q
          mujoco.mj_forward(m, d)
          r.update_scene(d, camera="track")
          frames.append(r.render())
    write_video(run / f"eval_{tag}.mp4", frames, int(round(1 / (2 * env.dt))))
    print("   video:", run / f"eval_{tag}.mp4", clips)
  return out


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("run", type=Path)
  p.add_argument("--num_envs", type=int, default=512)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--tag", default="flat")
  p.add_argument("--no_video", action="store_true")
  p.add_argument("--checkpoint", default=None, help="checkpoint dir name under <run>/checkpoints (default: params.pkl)")
  p.add_argument("--terrain", nargs="*", default=None, choices=["flat", *EVAL_SCENES],
                 help="evaluate on these worlds instead of (or, with 'flat', besides) the flat command sets")
  p.add_argument("--joint_damping", type=float, default=None,
                 help="nominal joint damping for the eval (default: the run's; Unitree go2.xml: 0.1)")
  a = p.parse_args()
  if a.joint_damping is not None and a.tag == "flat":
    a.tag = f"flat_jd{a.joint_damping:g}"
  scenes = a.terrain or ["flat"]
  for sc in scenes:
    if sc == "flat":
      evaluate(a.run, a.num_envs, a.seed, a.tag, not a.no_video, a.checkpoint, a.joint_damping)
    else:
      evaluate_terrain(a.run, sc, max(a.num_envs, 1000), a.seed, not a.no_video, a.checkpoint, a.joint_damping)
