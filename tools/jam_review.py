"""Blind clip set for reviewing body contact on stairs.

Samples ascent-protocol episodes from sim2sim_ascent<tag>.json files (crossed with `jam_body_contact`, plus clean
successes and falls as controls), re-runs each deterministically, checks the outcome, and renders unlabelled clips
in shuffled order. The key goes to a separate directory.

  MUJOCO_GL=egl python tools/jam_review.py logs/Go2JoystickRough/<run> [<run> ...] --out logs/jam_review
  -> logs/jam_review/clips/clip_NN.mp4, logs/jam_review/review_sheet.csv (to fill), logs/jam_review/key/key.json (do
     not open before scoring)

Rubric: benign = brief brushing, legs and trunk keep moving; harmful = a snag that stops or deflects a leg, the trunk
hitting the step, a slip caused by the contact, or a hard calf / knee strike; unsure.
"""
import argparse
import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim2sim as S  # noqa: E402

WORLDS = "eval_desc10_boxes,eval_desc13_boxes,eval_desc15_boxes,eval_asc15_boxes,eval_asc17_boxes"
CATEGORIES = {  # name -> predicate on a recorded episode
    "jam": lambda e: e["outcome"] == "jam_body_contact" and e["crossed_new"],
    "success": lambda e: e["clean_success"],
    "fell": lambda e: e["outcome"] == "fell",
}


def candidates(runs, tag, worlds):
  out = {k: [] for k in CATEGORIES}
  for run in runs:
    f = run / f"sim2sim_ascent{tag}.json"
    if not f.exists():
      print(f"skip {run.name}: no {f.name}")
      continue
    res = json.loads(f.read_text())
    for cell in res["cells"]:
      if cell["collision"] != "full" or cell["world"] not in worlds:
        continue
      for e in cell["episodes"]:
        for k, pred in CATEGORIES.items():
          if pred(e):
            out[k].append({"run": str(run), "world": cell["world"], "seed": e["seed"], "outcome": e["outcome"],
                           "body_contact_s": e["body_contact_s"], "hmap": res["hmap"], "vx": res["vx"],
                           "variant": res.get("physics_variant", "nominal"), "category": k})
  return out


def stratified(pool, n, rng):
  """n items round-robin over (world, run) strata, random within each stratum."""
  strata = {}
  for c in pool:
    strata.setdefault((c["world"], c["run"]), []).append(c)
  for v in strata.values():
    rng.shuffle(v)
  keys = sorted(strata)
  rng.shuffle(keys)
  picked = []
  while len(picked) < n and any(strata.values()):
    for k in keys:
      if strata[k] and len(picked) < n:
        picked.append(strata[k].pop())
  return picked


def job(c):
  exp = Path(c["run"]) / "exported"
  return (str(exp), c["variant"], f"asc_{c['world']}_full", c["seed"],
          {"hmap": c["hmap"], "terrain": c["world"], "command": [c["vx"], 0.0, 0.0], "face": True,
           "heading_hold": True, "ascent": True, "video": True})


def _set_ffmpeg():
  import mediapy
  ff = Path(sys.executable).parent / "ffmpeg"  # conda env binary, as sim2sim.render
  if not ff.exists():
    try:  # pip imageio-ffmpeg ships a static binary for hosts without ffmpeg
      import imageio_ffmpeg
      ff = Path(imageio_ffmpeg.get_ffmpeg_exe())
    except ImportError:
      return
  mediapy.set_ffmpeg(str(ff))


def render_clip(world, qs, path, fps=12.5, w=480, h=360, dist=1.0, elev=-12.0, sides=(90.0, -90.0)):
  """One view per entry of `sides` (azimuth relative to the heading), each w x h, side by side."""
  import mediapy
  import mujoco
  _set_ffmpeg()
  sim = S.SimGo2({}, 0, terrain=world)
  m, d = sim.m, sim.d
  m.vis.global_.offwidth, m.vis.global_.offheight = max(w, m.vis.global_.offwidth), max(h, m.vis.global_.offheight)
  frames = []
  with mujoco.Renderer(m, h, w) as r:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = dist, elev
    for q in qs:
      d.qpos[:] = q
      mujoco.mj_forward(m, d)
      w, x, y, z = q[3:7]
      yaw = np.degrees(np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z)))
      views = []
      for side in sides:  # default: left and right of the heading, so far-side legs are not hidden
        cam.lookat[:] = [q[0], q[1], q[2] - 0.1]
        cam.azimuth = yaw + side
        r.update_scene(d, camera=cam)
        views.append(r.render())
      frames.append(np.concatenate(views, axis=1))
  mediapy.write_video(str(path), frames, fps=fps, qp=18)  # high quality; playback speed set by fps


def main():
  p = argparse.ArgumentParser()
  p.add_argument("runs", nargs="+", type=Path)
  p.add_argument("--tag", default="_p2b")
  p.add_argument("--worlds", default=WORLDS)
  p.add_argument("--n_jam", type=int, default=24)
  p.add_argument("--n_success", type=int, default=8)
  p.add_argument("--n_fell", type=int, default=8)
  p.add_argument("--sample_seed", type=int, default=0)
  p.add_argument("--workers", type=int, default=8)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--limit", type=int, default=None, help="dry run: only the first N picks")
  a = p.parse_args()
  rng = np.random.default_rng(a.sample_seed)
  pools = candidates([r.resolve() for r in a.runs], a.tag, set(a.worlds.split(",")))
  print({k: len(v) for k, v in pools.items()}, "candidates")
  picks = (stratified(pools["jam"], a.n_jam, rng) + stratified(pools["success"], a.n_success, rng)
           + stratified(pools["fell"], a.n_fell, rng))
  if a.limit:
    picks = picks[:a.limit]
  order = rng.permutation(len(picks))
  with mp.get_context("spawn").Pool(a.workers) as pool:
    eps = pool.map(S.episode, [job(c) for c in picks], chunksize=1)
  (a.out / "clips").mkdir(parents=True, exist_ok=True)
  (a.out / "key").mkdir(parents=True, exist_ok=True)
  key, mismatch = [], 0
  for i, idx in enumerate(order):
    c, e = picks[idx], eps[idx]
    name = f"clip_{i:02d}"
    world, qs = e.pop("_frames_q")
    render_clip(world, qs, a.out / "clips" / f"{name}.mp4")
    ok = e["outcome"] == c["outcome"]
    mismatch += not ok
    key.append({**c, "clip": name, "rerun_outcome": e["outcome"], "rerun_matches": ok,
                "body_contact_s_rerun": e["body_contact_s"], "body_contact_max_s": e["body_contact_max_s"],
                "clean_cont": e["clean_cont"]})
  (a.out / "key" / "key.json").write_text(json.dumps(key, indent=2))
  with open(a.out / "review_sheet.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["clip", "label (benign / harmful / unsure)", "notes"])
    for i in range(len(picks)):
      w.writerow([f"clip_{i:02d}", "", ""])
  print(f"{len(picks)} clips -> {a.out / 'clips'}; re-run outcome mismatches: {mismatch}")


if __name__ == "__main__":
  main()
