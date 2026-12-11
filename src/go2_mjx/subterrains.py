"""Sub-terrain height generators, ported from the ANYmal Isaac Lab setup and scaled to the Go2.

Each Isaac Lab generator (EXTENDED_TERRAINS_CFG, EVAL_HELDOUT_TERRAINS_CFG) is re-implemented as a height array
for one tile, `f(d, rng, n, res) -> (n, n)` heights in metres, difficulty d in [0, 1]; `terrain.make_grid` tiles
them into one hfield. Every tile except waves has a flat spawn platform at its centre. Go2 scaling (tile 4 m):

| kind               | ANYmal range                         | Go2 range (d = 0 -> 1)                 |
|--------------------|--------------------------------------|----------------------------------------|
| stairs up / down   | step 0.05-0.23 m, width 0.30         | step 0.03-0.15 m, width 0.25           |
| boxes (grid)       | 0.05-0.20 m, cell 0.45               | 0.03-0.12 m, cell 0.30                 |
| random rough       | noise 0.02-0.10                      | 0.01-0.06                              |
| slope up / down    | 0-0.4                                | 0-0.4 (~22 deg)                        |
| discrete obstacles | +-0.05-0.20, width 0.3-0.8, 30/tile  | +-0.03-0.12, width 0.2-0.5, 12/tile    |
| gaps               | 0.05-0.6 m                           | 0.03-0.30 m, depth 0.5                 |
| stepping stones    | width 1.5->0.4, gap 0.02-0.15, -2 m  | width 0.8->0.25, gap 0.02-0.10, -0.5 m |
| pit                | depth 0.05-0.6                       | 0.03-0.30                              |
| rails              | height 0.05-0.25                     | 0.03-0.12                              |
| curbs (Go2 only)   | --                                   | 0.03-0.15, depth 0.15-0.35, trench 0.15-0.45 |
| waves              | amplitude 0.05-0.20                  | 0.03-0.10                              |
"""

import numpy as np

PIT_DEPTH = 0.5  # m, depth of gaps / stepping-stone holes (ANYmal: 2 m; 0.5 keeps the hfield range small)


def _grid(n, res):
  c = (np.arange(n) + 0.5) * res
  X, Y = np.meshgrid(c, c, indexing="ij")  # X along rows (world x), Y along cols (world y)
  return X, Y, n * res


def _edge_dist(X, Y, L):
  """Distance from the tile border (pyramid parameter): 0 at the edge, L/2 at the centre."""
  return np.minimum.reduce([X, Y, L - X, L - Y])


def _center_box(X, Y, L, half):
  return (np.abs(X - L / 2) <= half) & (np.abs(Y - L / 2) <= half)


def lerp(a, b, d):
  return a + (b - a) * d


# Training sub-terrains (ANYmal EXTENDED_TERRAINS_CFG)
def stairs_up(d, rng, n, res, platform=1.0, width=0.25):
  """Isaac `pyramid_stairs`: the spawn platform is the TOP, so walking out of the tile goes DOWN the stairs.
  (Named after the shape seen from outside; for the robot this is stair descent.)"""
  X, Y, L = _grid(n, res)
  h = lerp(0.03, 0.15, d)
  nsteps = int((L / 2 - platform / 2) // width)
  return (np.minimum(np.floor(_edge_dist(X, Y, L) / width), nsteps) * h).astype(np.float32)


def stairs_down(d, rng, n, res, platform=1.0, width=0.25):
  """Isaac `pyramid_stairs_inv`: the spawn platform is the BOTTOM of a pit, so walking out goes UP the stairs.
  (For the robot this is stair ascent.)"""
  X, Y, L = _grid(n, res)
  h = lerp(0.03, 0.15, d)
  nsteps = int((L / 2 - platform / 2) // width)
  return (-np.minimum(np.floor(_edge_dist(X, Y, L) / width), nsteps) * h).astype(np.float32)


def boxes(d, rng, n, res, cell=0.30, platform=1.0):
  X, Y, L = _grid(n, res)
  h = lerp(0.03, 0.12, d)
  nc = int(np.ceil(L / cell))
  grid = rng.uniform(-h, h, (nc, nc))
  H = grid[np.minimum((X / cell).astype(int), nc - 1), np.minimum((Y / cell).astype(int), nc - 1)]
  H[_center_box(X, Y, L, platform / 2)] = 0.0
  return H.astype(np.float32)


def random_rough(d, rng, n, res, cell=0.10, step=0.01, platform=0.6):
  X, Y, L = _grid(n, res)
  a = lerp(0.01, 0.06, d)
  nc = int(np.ceil(L / cell))
  grid = np.round(rng.uniform(-a, a, (nc, nc)) / step) * step
  H = grid[np.minimum((X / cell).astype(int), nc - 1), np.minimum((Y / cell).astype(int), nc - 1)]
  H[_center_box(X, Y, L, platform / 2)] = 0.0
  return H.astype(np.float32)


def slope_up(d, rng, n, res, platform=1.0):
  X, Y, L = _grid(n, res)
  s = lerp(0.0, 0.4, d)
  return (s * np.minimum(_edge_dist(X, Y, L), L / 2 - platform / 2)).astype(np.float32)


def slope_down(d, rng, n, res, platform=1.0):
  return -slope_up(d, rng, n, res, platform)


def discrete_obstacles(d, rng, n, res, num=12, platform=1.0):
  X, Y, L = _grid(n, res)
  h = lerp(0.03, 0.12, d)
  H = np.zeros_like(X)
  for _ in range(num):
    w = rng.uniform(0.2, 0.5, 2)
    c = rng.uniform(0, L, 2)
    hh = rng.choice([-h, -h / 2, h / 2, h])
    H[(np.abs(X - c[0]) <= w[0] / 2) & (np.abs(Y - c[1]) <= w[1] / 2)] = hh
  H[_center_box(X, Y, L, platform / 2)] = 0.0
  return H.astype(np.float32)


def gaps(d, rng, n, res, platform=1.5):
  """A ring-shaped gap around the spawn platform (ANYmal: the first terrain where the ground stops)."""
  X, Y, L = _grid(n, res)
  g = lerp(0.03, 0.30, d)
  r = np.maximum(np.abs(X - L / 2), np.abs(Y - L / 2))
  H = np.zeros_like(X)
  H[(r > platform / 2) & (r <= platform / 2 + g)] = -PIT_DEPTH
  return H.astype(np.float32)


def stepping_stones(d, rng, n, res, platform=1.0):
  X, Y, L = _grid(n, res)
  w = lerp(0.8, 0.25, d)
  gap = lerp(0.02, 0.10, d)
  pitch = w + gap
  hmax = lerp(0.0, 0.05, d)
  nc = int(np.ceil(L / pitch)) + 1
  heights = rng.uniform(-hmax, hmax, (nc, nc))
  ix, iy = (X // pitch).astype(int), (Y // pitch).astype(int)
  on_stone = ((X % pitch) < w) & ((Y % pitch) < w)
  H = np.where(on_stone, heights[ix, iy], -PIT_DEPTH)
  H[_center_box(X, Y, L, platform / 2)] = 0.0
  return H.astype(np.float32)


def gaps_easy(d, rng, n, res, platform=1.5):
  """`gaps` with a curriculum that starts easy: width 0.10 -> 0.30 m and depth 0.05 -> 0.5 m.
  `gaps` at level 0 is 3 cm wide on a 5 cm hfield, i.e. a single node 0.5 m deep: a V-slot that traps a foot
  (88 % of level 0-3 gap falls were base contacts) and that a 0.1 m height-map scan barely sees."""
  X, Y, L = _grid(n, res)
  g = lerp(0.10, 0.30, d)
  r = np.maximum(np.abs(X - L / 2), np.abs(Y - L / 2))
  H = np.zeros_like(X)
  H[(r > platform / 2) & (r <= platform / 2 + g)] = -lerp(0.05, PIT_DEPTH, d)
  return H.astype(np.float32)


def stepping_stones_easy(d, rng, n, res, platform=1.0):
  """`stepping_stones` with hole depth 0.05 -> 0.5 m (instead of 0.5 m at every level)."""
  H = stepping_stones(d, rng, n, res, platform)
  H[H <= -PIT_DEPTH + 1e-6] = -lerp(0.05, PIT_DEPTH, d)
  return H


def pit(d, rng, n, res, platform=1.5):
  """Spawn platform sunk into a pit; the robot must climb out (Isaac MeshPit, double_pit=False)."""
  X, Y, L = _grid(n, res)
  depth = lerp(0.03, 0.30, d)
  H = np.zeros_like(X)
  H[_center_box(X, Y, L, platform / 2)] = -depth
  return H.astype(np.float32)


def rails(d, rng, n, res, platform=1.5):
  """Two concentric square rails to step over -- a clean foot-clearance test."""
  X, Y, L = _grid(n, res)
  h = lerp(0.03, 0.12, d)
  t = lerp(0.03, 0.08, rng.uniform())
  r = np.maximum(np.abs(X - L / 2), np.abs(Y - L / 2))
  H = np.zeros_like(X)
  for r0 in (platform / 2, platform / 2 + 0.6):
    H[(r >= r0) & (r < r0 + t)] = h
  return H.astype(np.float32)


def curbs(d, rng, n, res, platform=1.0):
  """Raised curbs with floor-level trenches between them, as concentric square rings (Unitree's unitree_mujoco
  scene.xml course: 8 cm curbs, 20 cm deep, 20 cm trench). Ring depth U(0.15, 0.35), trench U(0.15, 0.45),
  height lerp(0.03, 0.15, d) x U(0.85, 1.0): 8 cm is level ~4, 15 cm the Go2's step limit."""
  X, Y, L = _grid(n, res)
  r = np.maximum(np.abs(X - L / 2), np.abs(Y - L / 2))
  H = np.zeros_like(X)
  r0 = platform / 2 + rng.uniform(0.1, 0.3)
  while r0 < L / 2:
    w = rng.uniform(0.15, 0.35)
    H[(r >= r0) & (r < r0 + w)] = lerp(0.03, 0.15, d) * rng.uniform(0.85, 1.0)
    r0 += w + rng.uniform(0.15, 0.45)
  return H.astype(np.float32)


# Fixed evaluation courses: square rings (r_in, r_out, top height) around the spawn, so any heading crosses them;
# `tools/sim2sim.py` also builds them from boxes. Reaching `COURSE_CROSSED_R` counts as crossed.
UNITREE_STEP, UNITREE_TREAD = 0.15, 0.22  # unitree_mujoco scene.xml stairs: 15 cm risers, ~0.19-0.28 m treads
COURSES = {
    # Unitree's curb pair: 8 cm curbs, 20 cm deep, 20 cm floor-level trench
    "unitree_curbs": [(1.0, 1.2, 0.08), (1.4, 1.6, 0.08)],
    # 4 steps up from the spawn platform, then a landing
    "unitree_stairs_up": [(1.0 + UNITREE_TREAD * k, 1.0 + UNITREE_TREAD * (k + 1), UNITREE_STEP * (k + 1)) for k in range(4)]
                         + [(1.0 + UNITREE_TREAD * 4, 2.0, UNITREE_STEP * 4)],
    # spawn on a 0.6 m platform, 4 steps down
    "unitree_stairs_down": [(0.0, 1.0, UNITREE_STEP * 4)]
                           + [(1.0 + UNITREE_TREAD * k, 1.0 + UNITREE_TREAD * (k + 1), UNITREE_STEP * (3 - k)) for k in range(4)],
    # moderate stairs: 10 cm risers, 25 cm treads (a progress measure below Unitree's 15 cm course)
    "stairs10_up": [(1.0 + 0.25 * k, 1.0 + 0.25 * (k + 1), 0.10 * (k + 1)) for k in range(3)] + [(1.75, 2.0, 0.40)],
    "stairs10_down": [(0.0, 1.0, 0.40)] + [(1.0 + 0.25 * k, 1.0 + 0.25 * (k + 1), 0.10 * (3 - k)) for k in range(4)],
}
# Building stairs: 15 / 17 / 20 cm risers, 28 cm treads, 4 steps and a landing.
REAL_TREAD = 0.28
for _h in (15, 17, 20):
  COURSES[f"stairs{_h}_up"] = [(0.7 + REAL_TREAD * k, 0.7 + REAL_TREAD * (k + 1), _h / 100 * (k + 1)) for k in range(4)] \
      + [(0.7 + REAL_TREAD * 4, 2.0, _h / 100 * 4)]
  COURSES[f"stairs{_h}_down"] = [(0.0, 0.7, _h / 100 * 4)] \
      + [(0.7 + REAL_TREAD * k, 0.7 + REAL_TREAD * (k + 1), _h / 100 * (3 - k)) for k in range(4)]
COURSE_CROSSED_R = {**{f"stairs{_h}_{d}": 0.7 + REAL_TREAD * 4 + 0.05 for _h in (15, 17, 20) for d in ("up", "down")},
                    "unitree_curbs": 1.7, "unitree_stairs_up": 1.0 + UNITREE_TREAD * 4 + 0.05,
                    "unitree_stairs_down": 1.0 + UNITREE_TREAD * 4 + 0.05, "stairs10_up": 1.8, "stairs10_down": 1.8}
# Single-direction ascent / descent courses: 4 steps of 10-20 cm, treads 0.28 m (0.22 m bench). `asc*` spawn at the
# bottom, `desc*` on top; COURSE_STEP_R[name][k] is step k's mid-tread radius (trunk past it = k + 1 steps climbed).
ASC_START = 0.5
ASC_RISERS_CM = (10, 13, 15, 17, 20)
ASC_TREADS = {"": 0.28, "_t22": 0.22}
COURSE_STEP_R = {}
for _h in ASC_RISERS_CM:
  for _sfx, _t in ASC_TREADS.items():
    _up, _dn = f"asc{_h}{_sfx}", f"desc{_h}{_sfx}"
    COURSES[_up] = [(ASC_START + _t * k, ASC_START + _t * (k + 1), _h / 100 * (k + 1)) for k in range(4)] \
        + [(ASC_START + _t * 4, 2.0, _h / 100 * 4)]
    COURSES[_dn] = [(0.0, ASC_START, _h / 100 * 4)] \
        + [(ASC_START + _t * k, ASC_START + _t * (k + 1), _h / 100 * (3 - k)) for k in range(4)]
    for _n in (_up, _dn):
      COURSE_CROSSED_R[_n] = ASC_START + 4 * _t + 0.15  # trunk centre 15 cm onto the landing (or the floor)
      COURSE_STEP_R[_n] = [ASC_START + _t * (k + 0.5) for k in range(4)]


def _course(name):
  def f(d, rng, n, res):
    X, Y, L = _grid(n, res)
    r = np.maximum(np.abs(X - L / 2), np.abs(Y - L / 2))
    H = np.zeros_like(X)
    for a, b, h in COURSES[name]:
      H[(r >= a) & (r < b)] = h
    return H.astype(np.float32)
  f.__name__ = name
  f.__doc__ = f"Evaluation course `{name}` (fixed geometry, see COURSES)."
  return f


unitree_curbs = _course("unitree_curbs")
unitree_stairs_up = _course("unitree_stairs_up")
unitree_stairs_down = _course("unitree_stairs_down")
stairs10_up = _course("stairs10_up")
stairs10_down = _course("stairs10_down")
REAL_COURSES = {f"stairs{h}_{d}": _course(f"stairs{h}_{d}") for h in (15, 17, 20) for d in ("up", "down")}
ASC_COURSES = {f"{d}{h}{s}": _course(f"{d}{h}{s}") for h in ASC_RISERS_CM for s in ASC_TREADS for d in ("asc", "desc")}


# Building-stair recipe: risers to 20 cm, treads 0.25-0.35 m per tile
def _pyramid(d, rng, n, res, sign, platform=1.0):
  X, Y, L = _grid(n, res)
  h = lerp(0.03, 0.20, d)
  width = rng.uniform(0.25, 0.35)
  nsteps = int((L / 2 - platform / 2) // width)
  return (sign * np.minimum(np.floor(_edge_dist(X, Y, L) / width), nsteps) * h).astype(np.float32)


def stairs_up_real(d, rng, n, res):
  """Pyramid, spawn on top: stair DESCENT. Risers 3 -> 20 cm, tread U(0.25, 0.35) m."""
  return _pyramid(d, rng, n, res, 1.0)


def stairs_down_real(d, rng, n, res):
  """Pit, spawn at the bottom: stair ASCENT. Risers 3 -> 20 cm, tread U(0.25, 0.35) m."""
  return _pyramid(d, rng, n, res, -1.0)


def curbs_real(d, rng, n, res, platform=1.0):
  """`curbs` with heights to 20 cm."""
  X, Y, L = _grid(n, res)
  r = np.maximum(np.abs(X - L / 2), np.abs(Y - L / 2))
  H = np.zeros_like(X)
  r0 = platform / 2 + rng.uniform(0.1, 0.3)
  while r0 < L / 2:
    w = rng.uniform(0.15, 0.35)
    H[(r >= r0) & (r < r0 + w)] = lerp(0.03, 0.20, d) * rng.uniform(0.85, 1.0)
    r0 += w + rng.uniform(0.15, 0.45)
  return H.astype(np.float32)


def waves(d, rng, n, res, num_waves=4):
  X, Y, L = _grid(n, res)
  a = lerp(0.03, 0.10, d)
  k = 2 * np.pi * num_waves / L
  return (a * (np.sin(k * X) + np.cos(k * Y)) / 2).astype(np.float32)


# Held-out sub-terrains (ANYmal EVAL_HELDOUT_TERRAINS_CFG): never used for training
def _rubble(d, rng, n, res, shape, platform=1.0):
  """Scattered objects, interpolated from few/low/flat to many/taller/tilted (Isaac repeated objects).
  Tilted objects are rasterised as their top surface: a plane through the object top, tilted by the
  sampled angle, clipped to the footprint."""
  X, Y, L = _grid(n, res)
  num = int(round(lerp(10, 20, d)))
  h = lerp(0.03, 0.10, d)
  tilt = np.deg2rad(lerp(0.0, 30.0, d))
  H = np.zeros_like(X)
  for _ in range(num):
    c = rng.uniform(0, L, 2)
    dx, dy = X - c[0], Y - c[1]
    if shape == "box":
      inside = (np.abs(dx) <= 0.15) & (np.abs(dy) <= 0.15)
      top = np.full_like(X, h)
    elif shape == "cylinder":
      inside = np.hypot(dx, dy) <= 0.15
      top = np.full_like(X, h)
    else:  # cone, radius 0.3
      rr = np.hypot(dx, dy)
      inside = rr <= 0.3
      top = h * (1 - rr / 0.3)
    phi = rng.uniform(0, 2 * np.pi)
    top = top + np.tan(rng.uniform(0, tilt)) * (np.cos(phi) * dx + np.sin(phi) * dy)
    H = np.where(inside, np.maximum(H, np.clip(top, 0, None)), H)
  H[_center_box(X, Y, L, platform / 2)] = 0.0
  return H.astype(np.float32)


def rubble_cones(d, rng, n, res):
  return _rubble(d, rng, n, res, "cone")


def rubble_boxes(d, rng, n, res):
  return _rubble(d, rng, n, res, "box")


def rubble_cylinders(d, rng, n, res):
  return _rubble(d, rng, n, res, "cylinder")


def single_box(d, rng, n, res, size=1.0):
  """The robot spawns on a raised box and has to step off it (Isaac MeshBox, double_box=False)."""
  X, Y, L = _grid(n, res)
  H = np.zeros_like(X)
  H[_center_box(X, Y, L, size / 2)] = lerp(0.03, 0.12, d)
  return H.astype(np.float32)


def flat(d, rng, n, res):
  X, _, _ = _grid(n, res)
  return np.zeros_like(X, dtype=np.float32)


# Sets (name -> (generator, proportion))
EXTENDED = {  # ANYmal default training set: 24 % stairs, four kinds of negative obstacle
    "stairs_up": (stairs_up, 0.12),
    "stairs_down": (stairs_down, 0.12),
    "boxes": (boxes, 0.10),
    "random_rough": (random_rough, 0.10),
    "slope_up": (slope_up, 0.06),
    "slope_down": (slope_down, 0.06),
    "discrete_obstacles": (discrete_obstacles, 0.10),
    "gaps": (gaps, 0.10),
    "stepping_stones": (stepping_stones, 0.08),
    "pit": (pit, 0.06),
    "rails": (rails, 0.05),
    "waves": (waves, 0.05),
}
STOCK = {  # Isaac Lab ROUGH_TERRAINS_CFG as weighted in ANYmal's EVAL_ROUGH_TERRAINS_CFG (retention control)
    "stairs_up": (stairs_up, 0.2),
    "stairs_down": (stairs_down, 0.2),
    "boxes": (boxes, 0.2),
    "random_rough": (random_rough, 0.2),
    "slope_up": (slope_up, 0.1),
    "slope_down": (slope_down, 0.1),
}
HELDOUT = {  # never trained on: measures transfer, not familiarity
    "rubble_cones": (rubble_cones, 0.2),
    "rubble_boxes": (rubble_boxes, 0.2),
    "rubble_cylinders": (rubble_cylinders, 0.2),
    "single_box": (single_box, 0.2),
    "flat": (flat, 0.2),
}
FLAT = {"flat": (flat, 1.0)}  # flat ground inside the rough env (same model, proxies, sensors): the "flat" eval of rough runs
EXTENDED_EASYGAPS = {**EXTENDED, "gaps": (gaps_easy, EXTENDED["gaps"][1]),  # training only (env `terrain_set`);
                     "stepping_stones": (stepping_stones_easy, EXTENDED["stepping_stones"][1])}  # evals keep EXTENDED
EXTENDED_CURBS = {**EXTENDED, "curbs": (curbs, 0.10)}  # training only (env `terrain_set`); evals keep EXTENDED
# training only: stair ASCENT (`stairs_down`, the pit) at twice its EXTENDED share; ascent is the weakest skill
EXTENDED_CURBS_ASCENT = {**EXTENDED_CURBS, "stairs_down": (stairs_down, 0.24)}
UNITREE_CURBS = {"unitree_curbs": (unitree_curbs, 1.0)}  # the eval_curbs world
UNITREE_STAIRS = {"unitree_stairs_up": (unitree_stairs_up, 0.5), "unitree_stairs_down": (unitree_stairs_down, 0.5)}
STAIRS10 = {"stairs10_up": (stairs10_up, 0.5), "stairs10_down": (stairs10_down, 0.5)}
# training set for building stairs: ascent the largest share, gaps/stones kept small (secondary)
STAIRS_REAL = {
    "stairs_up_real": (stairs_up_real, 0.14),
    "stairs_down_real": (stairs_down_real, 0.20),
    "curbs_real": (curbs_real, 0.10),
    "boxes": (boxes, 0.08),
    "random_rough": (random_rough, 0.10),
    "slope_up": (slope_up, 0.05),
    "slope_down": (slope_down, 0.05),
    "discrete_obstacles": (discrete_obstacles, 0.08),
    "gaps": (gaps, 0.04),
    # stepping_stones dropped: 761 of 2,503 box slabs for a secondary kind, and the 8 GB GPU ran out of memory
    "pit": (pit, 0.05),
    "rails": (rails, 0.04),
    "waves": (waves, 0.03),
}
# Stair teacher set: ascent pits get by far the largest share.
STAIRS_TEACH = {
    "stairs_down_real": (stairs_down_real, 0.45),  # pit, spawn at the bottom: ASCENT
    "stairs_up_real": (stairs_up_real, 0.20),  # pyramid, spawn on top: descent
    "curbs_real": (curbs_real, 0.10),
    "random_rough": (random_rough, 0.10),
    "boxes": (boxes, 0.05),
    "slope_up": (slope_up, 0.05),
    "slope_down": (slope_down, 0.05),
}
# every kind with steps/edges is built from boxes; MuJoCo Warp's hfield contacts diverged on sharp hfield features
STAIRS_REAL_BOX_KINDS = "stairs_up_real,stairs_down_real,curbs_real,pit,rails,gaps,discrete_obstacles"
EVAL_REAL = {k: (f, 1.0 / 6) for k, f in REAL_COURSES.items()}  # eval_stairs_real: 15/17/20 cm up and down
SETS = {"extended": EXTENDED, "stairs_real": STAIRS_REAL, "stairs_teach": STAIRS_TEACH,"eval_real": EVAL_REAL, "stock": STOCK, "heldout": HELDOUT, "flat": FLAT, "extended_easygaps": EXTENDED_EASYGAPS,
        "extended_curbs": EXTENDED_CURBS,
        "extended_curbs_ascent": EXTENDED_CURBS_ASCENT, "unitree_curbs": UNITREE_CURBS, "unitree_stairs": UNITREE_STAIRS, "stairs10": STAIRS10,
        **{k: {k: (f, 1.0)} for k, f in ASC_COURSES.items()}}  # single-course eval sets (eval_asc15, ...)
