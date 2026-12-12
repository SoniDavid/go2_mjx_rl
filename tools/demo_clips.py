"""Re-run chosen ascent-protocol episodes (deterministic) and render each with jam_review's two-side view, checking
that the outcome matches.

  MUJOCO_GL=egl python tools/demo_clips.py <run> --world eval_asc15_boxes --seeds 10226 10031 \
      --hmap lidar_cl --content_lag_s 0.1 --recrop --out logs/demo/asc15
  -> <out>_<seed>.mp4
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim2sim as S  # noqa: E402
from jam_review import render_clip  # noqa: E402


def main():
  p = argparse.ArgumentParser()
  p.add_argument("run", type=Path)
  p.add_argument("--world", required=True)
  p.add_argument("--seeds", type=int, nargs="+", required=True)
  p.add_argument("--hmap", default="perfect")
  p.add_argument("--content_lag_s", type=float, default=0.0)
  p.add_argument("--recrop", action="store_true")
  p.add_argument("--variant", default="dc_envelope")
  p.add_argument("--vx", type=float, default=0.5)
  p.add_argument("--every", type=int, default=2, help="record every N policy steps (50 Hz policy)")
  p.add_argument("--fps", type=float, default=12.5, help="playback fps; frames are 50/every Hz, so fps = 25/every is half speed")
  p.add_argument("--view_w", type=int, default=480)
  p.add_argument("--view_h", type=int, default=360)
  p.add_argument("--cam_dist", type=float, default=1.0)
  p.add_argument("--cam_elev", type=float, default=-12.0)
  p.add_argument("--sides", type=float, nargs="+", default=[90.0, -90.0], help="camera azimuths relative to the heading")
  p.add_argument("--terrain_mode", action="store_true",
                 help="rough-terrain episode (random tile of --world, forward command --vx) instead of a stair course")
  p.add_argument("--out", type=Path, required=True)
  a = p.parse_args()
  run = a.run.resolve()
  exp = run / "exported"
  if a.terrain_mode:
    jobs = [(str(exp), a.variant, f"terrain_{a.world}", s,
             {"hmap": a.hmap, "terrain": a.world, "command": [a.vx, 0.0, 0.0], "video": True, "video_every": a.every})
            for s in a.seeds]
  else:
    jobs = [(str(exp), a.variant, f"asc_{a.world}_full", s,
             {"hmap": a.hmap, "terrain": a.world, "command": [a.vx, 0.0, 0.0], "face": True, "heading_hold": True,
              "ascent": True, "video": True, "video_every": a.every, "content_lag_s": a.content_lag_s, "recrop": a.recrop})
            for s in a.seeds]
  with mp.get_context("spawn").Pool(min(len(jobs), 8)) as pool:
    eps = pool.map(S.episode, jobs, chunksize=1)
  a.out.parent.mkdir(parents=True, exist_ok=True)
  summary = []
  for s, e in zip(a.seeds, eps):
    world, qs = e.pop("_frames_q")
    path = Path(f"{a.out}_{s}.mp4")
    render_clip(world, qs, path, fps=a.fps, w=a.view_w, h=a.view_h, dist=a.cam_dist, elev=a.cam_elev, sides=tuple(a.sides))
    outcome = e.get("outcome", "fell" if e["fell"] else "walked")
    summary.append({"seed": s, "outcome": outcome, "progress": e.get("progress"), "kind": e.get("kind"), "clip": str(path)})
    print(s, outcome, e.get("kind"), e.get("progress"), path)
  Path(f"{a.out}_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
