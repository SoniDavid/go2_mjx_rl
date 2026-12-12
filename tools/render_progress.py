"""Work-in-progress video of a run: one robot per chosen training tile (terrain kind + curriculum level), walking
forward, rendered from a checkpoint. Use it while a run trains (latest checkpoint) or on a finished run.

  python tools/render_progress.py logs/Go2JoystickRough/<run> [--checkpoint latest|final|<step>]
         [--clips gaps:0 stairs_up:5 ...] [--vx 0.6] [--seconds 6] [--out video.mp4]

Uses the run's training grid, nominal dynamics and a fixed forward command; set JAX_PLATFORMS=cpu while the run
trains. --style pretty (default) colours terrain by height for presentation; --style plain is the training look.
"""

import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import go2_mjx.compat  # noqa: F401,E402
from eval_policy import eval_overrides, load_policy, write_video  # noqa: E402
from go2_mjx import go2_constants as GC  # noqa: E402
from go2_mjx.envs import make_env  # noqa: E402
from go2_mjx.terrain import load_terrain_model  # noqa: E402

# height -> colour (m): holes dark blue, ground grey-green, steps/boxes orange -> light yellow
PALETTE = [(-0.5, (20, 30, 70)), (-0.15, (40, 90, 160)), (-0.02, (120, 160, 150)), (0.0, (150, 170, 140)),
           (0.02, (170, 175, 130)), (0.15, (220, 140, 60)), (0.5, (240, 210, 120)), (0.9, (250, 240, 200))]


def height_texture(H, res, up=2):
  """(Nx, Ny) node heights -> RGB image, `up` px per node, darker lines every 0.5 m."""
  hs = np.array([h for h, _ in PALETTE])
  cs = np.array([c for _, c in PALETTE], float)
  img = np.stack([np.interp(H, hs, cs[:, k]) for k in range(3)], -1)
  img = np.repeat(np.repeat(img, up, 0), up, 1)
  n = int(round(0.5 / res)) * up
  img[::n, :] *= 0.75
  img[:, ::n] *= 0.75
  return np.clip(img, 0, 255).astype(np.uint8)


def pretty_style(spec, grid):
  import mujoco as mj
  img = height_texture(grid.heights, grid.cfg.res)  # rows = x, cols = y
  img = np.ascontiguousarray(np.flipud(img.transpose(1, 0, 2)))  # texture: rows = y (top = +y), cols = x
  t = spec.add_texture(name="height_colour", type=mj.mjtTexture.mjTEXTURE_2D, width=img.shape[1],
                       height=img.shape[0], nchannel=3)
  t.data = img.tobytes()
  m = spec.add_material(name="height_colour", texuniform=False, texrepeat=[1, 1], reflectance=0.0,
                        specular=0.1, shininess=0.1)
  m.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "height_colour"
  spec.geom("floor").material = "height_colour"
  for lt in spec.worldbody.lights:  # the top-down light flattens everything
    lt.diffuse = [0.15, 0.15, 0.15]
    lt.castshadow = False
  spec.visual.headlight.diffuse = [0.3, 0.3, 0.3]
  spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
  spec.visual.headlight.specular = [0.05, 0.05, 0.05]
  spec.worldbody.add_light(type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, dir=[-0.45, 0.35, -0.8],
                           diffuse=[0.5, 0.5, 0.5], specular=[0.05, 0.05, 0.05], castshadow=True)

DEFAULT_CLIPS = ["gaps:0", "gaps:3", "stepping_stones:1", "stairs_up:5", "stairs_down:5", "boxes:5",
                 "discrete_obstacles:6", "random_rough:7", "slope_up:8", "pit:2"]


def pick_checkpoint(run: Path, which: str):
  ck = sorted(p.name for p in (run / "checkpoints").iterdir()) if (run / "checkpoints").exists() else []
  if which == "final" or not ck:
    return None, "final"
  if which == "latest":
    return ck[-1], ck[-1]
  name = next((c for c in ck if int(c) >= int(float(which))), ck[-1])
  return name, name


def label(frame, lines):
  im = Image.fromarray(frame)
  dr = ImageDraw.Draw(im)
  size = max(11, frame.shape[0] // 32)
  try:
    font = ImageFont.load_default(size=size)
  except TypeError:  # Pillow < 10.1
    font = ImageFont.load_default()
  y = 6
  for txt, col in lines:
    x0, y0, x1, y1 = dr.textbbox((8, y), txt, font=font)
    dr.rectangle([x0 - 4, y0 - 3, x1 + 4, y1 + 3], fill=(0, 0, 0))
    dr.text((8, y), txt, fill=col, font=font)
    y += int(size * 1.45)
  return np.asarray(im)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("run", type=Path)
  p.add_argument("--checkpoint", default="latest", help="latest | final (params.pkl) | env steps (nearest after)")
  p.add_argument("--clips", nargs="*", default=DEFAULT_CLIPS, help="kind:level on the run's training grid")
  p.add_argument("--vx", type=float, default=0.6)
  p.add_argument("--seconds", type=float, default=6.0)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--out", type=Path, default=None)
  p.add_argument("--style", choices=["pretty", "plain"], default="pretty")
  a = p.parse_args()
  run = a.run.resolve()
  cfg = json.loads((run / "config.json").read_text())
  ov = eval_overrides(cfg)
  for k in ("terrain_set", "terrain_res"):
    if k in cfg["env_config"]:
      ov[k] = cfg["env_config"][k]
  env = make_env(cfg["env"], overrides=ov, task="train")
  ck, ck_name = pick_checkpoint(run, a.checkpoint)
  policy, _ = load_policy(run, env, ck)
  g = env.grid
  names = list(g.kind_names)
  levels, cols, labels = [], [], []
  for c in a.clips:
    kind, lvl = c.split(":")
    lvl = int(lvl)
    cand = np.where(np.asarray(g.kind_index)[lvl] == names.index(kind))[0]
    if not len(cand):
      print(f"skip {c}: no {kind} column")
      continue
    col = int(cand[0])
    levels.append(lvl)
    cols.append(col)
    labels.append(f"{kind}  level {lvl}  (difficulty {g.difficulty[lvl, col]:.2f})")
  n = len(levels)
  T = int(round(a.seconds / env.dt))
  rows_, cols_ = jnp.asarray(levels), jnp.asarray(cols)
  cmds = jnp.zeros((n, 3)).at[:, 0].set(a.vx)

  @jax.jit
  def rollout():
    s = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(a.seed), n))
    q = jax.vmap(env._place)(rows_, cols_, jax.random.split(jax.random.PRNGKey(a.seed + 3), n))
    s = s.replace(data=s.data.replace(qpos=q, qvel=jnp.zeros_like(s.data.qvel)),
                  info={**s.info, "command": cmds, "terrain_level": rows_, "terrain_col": cols_})

    def body(carry, _):
      s, alive = carry
      act, _ = jax.vmap(policy)(s.obs, jax.random.split(jax.random.PRNGKey(0), n))
      s = jax.vmap(env.step)(s, act)
      alive = alive & (s.done == 0)
      return (s, alive), (s.data.qpos, alive)

    _, (qpos, alive) = jax.lax.scan(body, (s, jnp.ones(n, bool)), jnp.arange(T))
    return qpos, alive

  print(f"rolling out {n} clips x {a.seconds} s on {jax.devices()[0].platform} ...", flush=True)
  qpos, alive = map(np.asarray, rollout())
  step = int(ck_name) if ck_name.isdigit() else None
  title = f"{cfg['tag']}_s{cfg['seed']}  checkpoint {f'{step / 1e6:.0f} M steps' if step else 'final'}"
  if a.style == "pretty":
    m, _ = load_terrain_model("train", g.cfg, body_collisions=env.config.get("body_collisions", True), style=pretty_style)
    m.vis.quality.offsamples = 8
    W, Hh, every = 1280, 720, 1
  else:
    m, W, Hh, every = env.mj_model, 854, 480, 2
  assert m.nq == env.mj_model.nq
  d = mujoco.MjData(m)
  base = m.body(GC.ROOT_BODY).id
  frames = []
  with mujoco.Renderer(m, Hh, W) as r:
    for i in range(n):
      fell_at = int(np.argmin(alive[:, i])) if not alive[-1, i] else None
      q0 = qpos[0, i]
      heading = np.degrees(2 * np.arctan2(q0[6], q0[3]))
      cam = mujoco.MjvCamera()
      if a.style == "pretty":  # side-on, slightly ahead, at the robot's height; fixed per clip
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = base
        cam.distance, cam.elevation, cam.azimuth = 1.9, -12.0, heading + 70.0
      for t in range(0, T, every):
        d.qpos[:] = qpos[t, i]
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera=cam if a.style == "pretty" else "track")
        status = ("FELL", (255, 90, 90)) if fell_at is not None and t >= fell_at else (f"walking, cmd {a.vx} m/s", (150, 255, 150))
        frames.append(label(r.render(), [(title, (255, 255, 255)), (labels[i], (255, 220, 120)), status]))
  out = a.out or run / f"progress_{ck_name}.mp4"
  write_video(out, frames, int(round(1 / (every * env.dt))))
  print("video:", out)
  for i in range(n):
    print(f"  {labels[i]:55s} {'fell' if not alive[-1, i] else 'ok'}")


if __name__ == "__main__":
  main()
