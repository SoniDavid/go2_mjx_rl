"""Pictures of the terrain worlds: top-down height maps (all scenes) and a 3D MuJoCo overview (train).

  MUJOCO_GL=egl python tools/render_terrain.py   # -> tools/out/terrain_*.png
"""

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from go2_mjx.terrain import SCENES, load_terrain_model, make_grid

OUT = Path(__file__).resolve().parent / "out"
ABBR = {"stairs_up": "st+", "stairs_down": "st-", "boxes": "box", "random_rough": "rgh", "slope_up": "sl+",
        "slope_down": "sl-", "discrete_obstacles": "obs", "gaps": "gap", "stepping_stones": "stn", "pit": "pit",
        "rails": "rai", "waves": "wav", "rubble_cones": "rCo", "rubble_boxes": "rBx", "rubble_cylinders": "rCy",
        "single_box": "1bx", "flat": "flt"}


def top_down(scene):
  g = make_grid(SCENES[scene])
  cfg = g.cfg
  Lx, Ly = g.size
  fig, ax = plt.subplots(figsize=(14, 8.5))
  im = ax.imshow(g.heights, origin="lower", extent=(-Ly / 2, Ly / 2, -Lx / 2, Lx / 2), cmap="terrain",
                 vmin=-0.6, vmax=0.6)
  for r in range(cfg.rows):
    for c in range(cfg.cols):
      x, y, _ = g.origins[r, c]
      ax.text(y, x, f"{ABBR[g.kinds[r][c]]}\n{g.difficulty[r, c]:.1f}", ha="center", va="center", fontsize=6)
  ax.set_xlabel("y (m)  -> terrain columns")
  ax.set_ylabel("x (m)  -> rows" + (" = difficulty levels" if cfg.curriculum else " (random kind/difficulty)"))
  ax.set_title(f"{scene}: set={cfg.set}, curriculum={cfg.curriculum}, seed={cfg.seed}, "
               f"{cfg.rows}x{cfg.cols} tiles of {cfg.tile} m, {cfg.res} m/node")
  fig.colorbar(im, ax=ax, label="height (m)", shrink=0.8)
  fig.tight_layout()
  fig.savefig(OUT / f"terrain_{scene}.png", dpi=110)
  plt.close(fig)


def overview_3d():
  m, g = load_terrain_model("train")
  d = mujoco.MjData(m)
  d.qpos[:3] = g.origins[5, 0] + np.array([0, 0, 0.33])
  d.qpos[3] = 1
  mujoco.mj_forward(m, d)
  cam = mujoco.MjvCamera()
  cam.lookat[:] = [0.0, -20.0, 0.0]
  cam.distance, cam.azimuth, cam.elevation = 38.0, 200.0, -35.0
  with mujoco.Renderer(m, 720, 1280) as r:
    r.update_scene(d, cam)
    plt.imsave(OUT / "terrain_train_3d.png", r.render())
  # close-up of the hardest row of each kind
  cam.distance, cam.elevation = 4.5, -45.0
  frames = []
  with mujoco.Renderer(m, 360, 480) as r:
    seen = set()
    for c in range(g.cfg.cols):
      k = g.kinds[9][c]
      if k in seen:
        continue
      seen.add(k)
      cam.lookat[:] = g.origins[9, c]
      cam.azimuth = 135.0
      r.update_scene(d, cam)
      img = r.render().copy()
      frames.append((k, img))
  fig, axs = plt.subplots(3, 4, figsize=(16, 9))
  for ax, (k, img) in zip(axs.ravel(), frames):
    ax.imshow(img)
    ax.set_title(f"{k} (level 9)")
    ax.axis("off")
  fig.tight_layout()
  fig.savefig(OUT / "terrain_train_kinds.png", dpi=90)
  plt.close(fig)


if __name__ == "__main__":
  OUT.mkdir(exist_ok=True)
  for s in SCENES:
    top_down(s)
  overview_3d()
  print("wrote", sorted(p.name for p in OUT.glob("terrain_*.png")))
