"""Procedural heightfield for the rough scene, and model loading.

The hfield in `xmls/scene_rough.xml` is declared empty and filled here, so the simulator and the height-map
sensor read the same array. MuJoCo hfield conventions (size = [rx, ry, zmax, base]):
  * data is row-major, `nrow` rows along y, `ncol` columns along x,
  * column c sits at x = (2c/(ncol-1) - 1) * rx, row r at y = (2r/(nrow-1) - 1) * ry,
  * surface height = geom_z + data * zmax, with data in [0, 1].
`tools/check_sensors.py` verifies this against `mujoco.mj_ray`.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from . import go2_constants as c


@dataclass(frozen=True)
class TerrainCfg:
  seed: int = 0
  patch_size: float = 4.0  # m, side of each terrain patch
  spawn_flat_radius: float = 1.0  # m, flat disc at the origin where the robot spawns
  rough_amp: float = 0.06  # m, peak of uniform random roughness
  max_slope: float = 0.25  # rise/run (Go2 spec: 40 deg max; 0.25 over 2 m -> 0.5 m peak = hfield zmax)
  step_height: float = 0.10  # m (Go2 spec: ~16 cm max climb)
  step_width: float = 0.30  # m
  max_steps: int = 4  # pyramid stairs: 4 steps up to a platform
  wave_amp: float = 0.08  # m


def _patch(kind: str, xs: np.ndarray, ys: np.ndarray, cfg: TerrainCfg, rng: np.random.Generator) -> np.ndarray:
  """Height (m) over local patch coordinates in [0, patch_size)."""
  if kind == "flat":
    return np.zeros_like(xs)
  if kind == "rough":
    coarse = rng.uniform(0.0, cfg.rough_amp, size=(9, 9))
    ix = np.clip((xs / cfg.patch_size * 8).astype(int), 0, 8)
    iy = np.clip((ys / cfg.patch_size * 8).astype(int), 0, 8)
    return coarse[iy, ix] + rng.uniform(0.0, 0.01, size=xs.shape)
  if kind == "slope":
    slope = rng.uniform(0.1, cfg.max_slope)
    d = np.minimum(xs, cfg.patch_size - xs)  # pyramid ridge along x
    return slope * d
  if kind == "stairs":
    d = np.minimum.reduce([xs, ys, cfg.patch_size - xs, cfg.patch_size - ys])  # pyramid stairs
    return np.minimum(np.floor(d / cfg.step_width), cfg.max_steps) * cfg.step_height
  if kind == "waves":
    k = 2 * np.pi / rng.uniform(1.0, 2.0)
    return cfg.wave_amp * (1 + np.sin(k * xs) * np.cos(k * ys)) / 2
  raise ValueError(kind)


KINDS = ("flat", "rough", "slope", "stairs", "waves")


def make_hfield(nrow: int, ncol: int, rx: float, ry: float, zmax: float, cfg: TerrainCfg = TerrainCfg()) -> np.ndarray:
  """Return elevation in [0, 1] with shape (nrow, ncol)."""
  rng = np.random.default_rng(cfg.seed)
  x = np.linspace(-rx, rx, ncol)
  y = np.linspace(-ry, ry, nrow)
  X, Y = np.meshgrid(x, y)  # (nrow, ncol)
  H = np.zeros_like(X)
  px = np.floor((X + rx) / cfg.patch_size).astype(int)
  py = np.floor((Y + ry) / cfg.patch_size).astype(int)
  for i in np.unique(px):
    for j in np.unique(py):
      m = (px == i) & (py == j)
      kind = KINDS[rng.integers(len(KINDS))]
      H[m] = _patch(kind, X[m] + rx - i * cfg.patch_size, Y[m] + ry - j * cfg.patch_size, cfg, rng)
  H[np.hypot(X, Y) < cfg.spawn_flat_radius] = 0.0
  H = np.clip(H, 0.0, zmax)
  return (H / zmax).astype(np.float32)


def load_model(scene: str = "flat", terrain: TerrainCfg = TerrainCfg()) -> mujoco.MjModel:
  """Load the flat or rough scene; for 'rough', fill the hfield procedurally."""
  path = {"flat": c.FLAT_SCENE_XML, "rough": c.ROUGH_SCENE_XML}[scene]
  m = mujoco.MjModel.from_xml_path(str(path))
  if scene == "rough":
    hid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_HFIELD, "terrain")
    nrow, ncol = m.hfield_nrow[hid], m.hfield_ncol[hid]
    rx, ry, zmax, _ = m.hfield_size[hid]
    adr = m.hfield_adr[hid]
    m.hfield_data[adr : adr + nrow * ncol] = make_hfield(nrow, ncol, rx, ry, zmax, terrain).ravel()
  return m


# Curriculum terrain grid (ANYmal / Isaac Lab layout) for the rough-terrain task
from . import subterrains as ST  # noqa: E402

EVAL_TERRAIN_SEED = 20260914  # same constant as the ANYmal eval terrains; changing it invalidates old numbers
TERRAIN_SCENE_XML = c.XML_DIR / "scene_terrain.xml"


@dataclass(frozen=True)
class TerrainGridCfg:
  """Rows are difficulty levels and columns terrain types, as in Isaac Lab. curriculum=True: tile (r, c) has
  difficulty (r + U(0,1)) / rows; curriculum=False: kind and difficulty are drawn per tile (evaluation worlds)."""

  set: str = "extended"
  curriculum: bool = True
  seed: int = 0
  tile: float = 4.0  # m (ANYmal: 8 m)
  rows: int = 10
  cols: int = 20
  border: float = 8.0  # m of flat ground around the grid (5 m: 34-42 % of level-0 falls were off-map)
  res: float = 0.05  # m per hfield node
  # kinds built from box geoms (true vertical faces) instead of the hfield; needs MJX impl="warp" for speed.
  # The hfield under those tiles drops to the tile's lowest level; sensing keeps reading `TerrainGrid.heights`.
  box_kinds: tuple = ()
  # difficulty range [lo, hi] the tiles span (PGTT-style stage curriculum: e.g. stair risers up to 10 cm only)
  d_range: tuple = (0.0, 1.0)


SCENES = {
    "train": TerrainGridCfg(),
    "eval_rough": TerrainGridCfg(set="stock", curriculum=False, seed=EVAL_TERRAIN_SEED),
    "eval_extended": TerrainGridCfg(set="extended", curriculum=False, seed=EVAL_TERRAIN_SEED),
    "eval_heldout": TerrainGridCfg(set="heldout", curriculum=False, seed=EVAL_TERRAIN_SEED),
    # Flat ground for the flat command-set eval of rough policies: 2x2 tiles (spawn within 2.25 m of the
    # centre) and a 24 m border, so 20 s at 1 m/s in any direction stays > 4 m inside the off-map limit.
    "eval_flat": TerrainGridCfg(set="flat", curriculum=False, seed=EVAL_TERRAIN_SEED, rows=2, cols=2, border=24.0),
    # Unitree's curb pair (unitree_mujoco scene.xml) as rings: identical tiles, any spawn heading crosses both curbs.
    "eval_curbs": TerrainGridCfg(set="unitree_curbs", curriculum=False, seed=EVAL_TERRAIN_SEED, rows=2, cols=4),
    # the same at 2 cm hfield resolution (step faces ~76 deg instead of 58 deg; sim2sim also has true vertical
    # faces: --terrain eval_curbs_boxes)
    "eval_curbs_fine": TerrainGridCfg(set="unitree_curbs", curriculum=False, seed=EVAL_TERRAIN_SEED, rows=2, cols=4, res=0.02),
    # Unitree's 15 cm stairs (scene.xml) as rings, up and down tiles (sim2sim: --terrain eval_stairs_boxes)
    "eval_stairs": TerrainGridCfg(set="unitree_stairs", curriculum=False, seed=EVAL_TERRAIN_SEED, rows=2, cols=4),
    "eval_stairs10": TerrainGridCfg(set="stairs10", curriculum=False, seed=EVAL_TERRAIN_SEED, rows=2, cols=4),
    # building stairs 15 / 17 / 20 cm, 28 cm treads, up and down (random course per tile, 3 x 6 tiles)
    "eval_stairs_real": TerrainGridCfg(set="eval_real", curriculum=False, seed=EVAL_TERRAIN_SEED, rows=3, cols=6, res=0.02),
    "eval_stairs10_fine": TerrainGridCfg(set="stairs10", curriculum=False, seed=EVAL_TERRAIN_SEED, rows=2, cols=4, res=0.02),
    # ascent courses: one per world, 1 x 2 identical tiles (sim2sim builds them from boxes as "<world>_boxes")
    **{f"eval_{k}": TerrainGridCfg(set=k, curriculum=False, seed=EVAL_TERRAIN_SEED, rows=1, cols=2, res=0.02)
       for k in ST.ASC_COURSES},
}


@dataclass(frozen=True)
class TerrainGrid:
  cfg: TerrainGridCfg
  heights: np.ndarray  # (Nx, Ny) node heights (m); node (i, j) at (x0 + (i+.5) res, y0 + (j+.5) res)
  origins: np.ndarray  # (rows, cols, 3) spawn point at each tile centre (z = ground height)
  kinds: tuple  # kinds[r][c] -> sub-terrain name
  kind_names: tuple  # names of the set, in proportion order
  kind_index: np.ndarray  # (rows, cols) index into kind_names
  difficulty: np.ndarray  # (rows, cols)
  size: tuple  # (Lx, Ly) metres; the map is centred at the world origin


def make_grid(cfg: TerrainGridCfg) -> TerrainGrid:
  subs = ST.SETS[cfg.set]
  names = tuple(subs)
  props = np.array([p for _, p in subs.values()])
  cum = np.cumsum(props / props.sum())
  rng = np.random.default_rng(cfg.seed)
  n = int(round(cfg.tile / cfg.res))
  nb = int(round(cfg.border / cfg.res))
  Nx, Ny = cfg.rows * n + 2 * nb, cfg.cols * n + 2 * nb
  H = np.zeros((Nx, Ny), np.float32)
  kind_index = np.zeros((cfg.rows, cfg.cols), int)
  diff = np.zeros((cfg.rows, cfg.cols))
  for r in range(cfg.rows):
    for col in range(cfg.cols):
      if cfg.curriculum:
        k = int(np.argmax(cum > (col / cfg.cols + 0.001)))
        d = (r + rng.uniform()) / cfg.rows
      else:
        k = int(rng.choice(len(names), p=props / props.sum()))
        d = rng.uniform()
      d = cfg.d_range[0] + (cfg.d_range[1] - cfg.d_range[0]) * d
      kind_index[r, col], diff[r, col] = k, d
      H[nb + r * n: nb + (r + 1) * n, nb + col * n: nb + (col + 1) * n] = subs[names[k]][0](d, rng, n, cfg.res)
  Lx, Ly = Nx * cfg.res, Ny * cfg.res
  x0, y0 = -Lx / 2, -Ly / 2
  origins = np.zeros((cfg.rows, cfg.cols, 3))
  for r in range(cfg.rows):
    for col in range(cfg.cols):
      i, j = nb + r * n + n // 2, nb + col * n + n // 2
      origins[r, col] = (x0 + (i + 0.5) * cfg.res, y0 + (j + 0.5) * cfg.res, H[i, j])
  kinds = tuple(tuple(names[k] for k in row) for row in kind_index)
  return TerrainGrid(cfg, H, origins, kinds, names, kind_index, diff, (Lx, Ly))


# Collision proxies for rough ground: small spheres, because MJX hfield-vs-convex collision costs ~18x the throughput.
# Only the knee spheres collide physically; the env detects every proxy's contact geometrically.
BODY_PROXIES = (
    # (name, body, radius, pos in body frame)
    ("base_col_f", "base", 0.05, (0.14, 0.0, -0.01)),
    ("base_col_m", "base", 0.05, (0.0, 0.0, -0.01)),
    ("base_col_r", "base", 0.05, (-0.14, 0.0, -0.01)),
    *[(f"{leg}_knee_col", f"{leg}_calf", 0.025, (0.0, 0.0, 0.0)) for leg in c.LEGS_SIM],
)


COLLIDING_PROXIES = ("knee",)  # physically collide (others are contact-detected geometrically by the env)


def _add_body_proxies(spec: mujoco.MjSpec, collide: bool = True) -> None:
  for name, body, size, where in BODY_PROXIES:
    b = spec.body(body)
    g = b.add_geom()
    g.name = name
    on = collide and any(f"_{k}_" in name for k in COLLIDING_PROXIES)
    g.contype, g.conaffinity, g.group = 0, int(on), 3
    g.margin, g.gap, g.condim = 0.0, 0.0, 3
    g.rgba = [0.9, 0.3, 0.3, 0.5]
    g.type = mujoco.mjtGeom.mjGEOM_SPHERE
    g.size = [size, 0.0, 0.0]
    g.pos = list(where)


# --- box-built step terrain -----------------------------------------------------------------------
def _rects(mask: np.ndarray) -> list:
  """Greedy cover of a boolean mask by axis-aligned rectangles (i0, i1, j0, j1); a square is 1, a square ring 4."""
  m = mask.copy()
  out = []
  n0, n1 = m.shape
  for i in range(n0):
    j = 0
    while j < n1:
      if not m[i, j]:
        j += 1
        continue
      j1 = j
      while j1 < n1 and m[i, j1]:
        j1 += 1
      i1 = i + 1
      while i1 < n0 and m[i1, j:j1].all():
        i1 += 1
      m[i:i1, j:j1] = False
      out.append((i, i1, j, j1))
      j = j1
  return out


def tile_slabs(Ht: np.ndarray, tol: float = 1e-4) -> tuple:
  """Piecewise-constant tile -> stacked slabs (i0, i1, j0, j1, z0, z1): for each height level above the tile's lowest,
  the cells at or above it get a slab from the previous level. Nested shapes (pyramids, pits, rings) stay cheap:
  1 box per pyramid step, 4 per ring. Returns (base, slabs)."""
  q = np.round(Ht.astype(np.float64), 4)
  base = float(q.min())
  levels = [float(lv) for lv in np.unique(q) if lv > base + tol]
  stacked, prev = [], base
  for lv in levels:
    for i0, i1, j0, j1 in _rects(q >= lv - tol):
      stacked.append((i0, i1, j0, j1, prev, lv))
    prev = lv
  # flat-top columns (one box per equal-height rectangle) are far fewer for random heights (stones, obstacles)
  columns = [(i0, i1, j0, j1, base, lv) for lv in levels for i0, i1, j0, j1 in _rects(np.abs(q - lv) <= tol)]
  return base, (stacked if len(stacked) <= len(columns) else columns)


def grid_slabs(grid: TerrainGrid) -> tuple:
  """Box slabs for every tile whose kind is in cfg.box_kinds, and the hfield heights with those tiles lowered.
  Slabs are in world coordinates (x0, x1, y0, y1, z0, z1). The hfield keeps the 1-node border ring of each box tile
  at its true height so the interpolation towards the neighbour tile stays under the boxes."""
  cfg = grid.cfg
  H = grid.heights.copy()
  if not cfg.box_kinds:
    return H, []
  n = int(round(cfg.tile / cfg.res))
  nb = int(round(cfg.border / cfg.res))
  Lx, Ly = grid.size
  x0, y0 = -Lx / 2, -Ly / 2
  out = []
  for r in range(cfg.rows):
    for col in range(cfg.cols):
      if grid.kinds[r][col] not in cfg.box_kinds:
        continue
      I0, J0 = nb + r * n, nb + col * n
      Ht = grid.heights[I0:I0 + n, J0:J0 + n]
      base, slabs = tile_slabs(Ht)
      # the robot must never stand on the hfield inside a box tile (MuJoCo Warp hfield contacts diverged there):
      # drop the interior 5 cm below the tile's lowest level and lay a base slab over the whole tile
      H[I0 + 1:I0 + n - 1, J0 + 1:J0 + n - 1] = base - 0.05
      slabs = [(0, n, 0, n, base - 0.05, base)] + slabs
      for i0, i1, j0, j1, z0, z1 in slabs:
        out.append((x0 + (I0 + i0) * cfg.res, x0 + (I0 + i1) * cfg.res, y0 + (J0 + j0) * cfg.res,
                    y0 + (J0 + j1) * cfg.res, z0, z1))
  return H, out


BOX_PREFIX = "tbox_"


def _add_boxes(spec: mujoco.MjSpec, slabs: list, body_contact_sensors: bool = True) -> None:
  floor = spec.geom(c.FLOOR_GEOM)
  for k, (xa, xb, ya, yb, za, zb) in enumerate(slabs):
    g = spec.worldbody.add_geom()
    g.name = f"{BOX_PREFIX}{k}"
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = [(xb - xa) / 2, (yb - ya) / 2, (zb - za) / 2]
    g.pos = [(xa + xb) / 2, (ya + yb) / 2, (za + zb) / 2]
    # contype bit 2 also: the full-collision leg shapes (conaffinity 2) collide with boxes but not with the hfield
    g.contype, g.conaffinity, g.priority, g.condim = floor.contype | 2, floor.conaffinity, floor.priority, floor.condim
    g.friction = list(floor.friction)
    g.rgba = [0.55, 0.57, 0.62, 1.0]
  # foot sensors must see the boxes too (body2 "world"); pure-JAX MJX can't match by body, so it passes False and
  # reads foot force from the contact solution
  if not body_contact_sensors:
    return
  for s in spec.sensors:
    if s.type == mujoco.mjtSensor.mjSENS_CONTACT and s.refname == c.FLOOR_GEOM:
      s.reftype, s.refname = mujoco.mjtObj.mjOBJ_BODY, "world"


FULL_COLLISION_XML = c.XML_DIR / "menagerie_go2" / "go2.xml"


def _add_full_collision(spec: mujoco.MjSpec, replace_cylinders: bool = False, with_hfield: bool = False) -> None:
  """Menagerie go2.xml's collision shapes on our bodies, colliding with box terrain only (conaffinity 2), since
  convex-vs-hfield is ~5x slower under Warp. No mass, no reward; the geometric proxies still drive contact terms."""
  ref = mujoco.MjModel.from_xml_path(str(FULL_COLLISION_XML))
  feet = set(c.FEET_GEOMS)
  for i in range(ref.ngeom):
    if ref.geom_group[i] != 3 or ref.geom(i).name in feet or ref.geom_bodyid[i] == 0:
      continue
    g = spec.body(ref.body(ref.geom_bodyid[i]).name).add_geom()
    g.name = f"fullcol_{i}"
    g.type = mujoco.mjtGeom(ref.geom_type[i])
    g.size = ref.geom_size[i].tolist()
    if replace_cylinders and g.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
      # pure-JAX MJX has no cylinder-box collision: shins become capsules, hips and head boxes (training only;
      # the CPU harness keeps menagerie's cylinders)
      r, h = ref.geom_size[i][0], ref.geom_size[i][1]
      if h >= r:
        g.type, g.size = mujoco.mjtGeom.mjGEOM_CAPSULE, [r, h - r, 0.0]
      else:
        g.type, g.size = mujoco.mjtGeom.mjGEOM_BOX, [r, r, h]
    g.pos = ref.geom_pos[i].tolist()
    g.quat = ref.geom_quat[i].tolist()
    # conaffinity 2 = boxes only; with_hfield adds bit 1 (the hfield floor)
    g.contype, g.conaffinity, g.group, g.condim = 0, 3 if with_hfield else 2, 3, 3
    g.mass = 0.0
    g.margin, g.gap = 0.0, 0.0
    g.rgba = [0.3, 0.3, 0.9, 0.4]


def _add_sphere_chains(spec: mujoco.MjSpec, spacing: float = 2.0) -> None:
  """Menagerie's non-foot collision shapes as chains of spheres along their longest axis, `spacing` radii apart
  (2.0 = touching), colliding with the hfield. No mass, no reward."""
  ref = mujoco.MjModel.from_xml_path(str(FULL_COLLISION_XML))
  feet = set(c.FEET_GEOMS)
  k = 0
  for i in range(ref.ngeom):
    if ref.geom_group[i] != 3 or ref.geom(i).name in feet or ref.geom_bodyid[i] == 0:
      continue
    t, sz = ref.geom_type[i], ref.geom_size[i]
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, ref.geom_quat[i])
    R = mat.reshape(3, 3)
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER or t == mujoco.mjtGeom.mjGEOM_CAPSULE:
      r, half, axis = sz[0], sz[1], R[:, 2]
    elif t == mujoco.mjtGeom.mjGEOM_BOX:
      a = int(np.argmax(sz))
      half, axis = sz[a], R[:, a]
      r = float(np.sort(sz)[1])  # middle half-extent: the chain covers the box's larger cross-section half-size
    else:  # sphere
      r, half, axis = sz[0], 0.0, R[:, 2]
    n = max(1, int(np.ceil(2 * half / (spacing * r))) + (1 if half > r else 0))
    offs = np.linspace(-max(half - r, 0.0), max(half - r, 0.0), n) if n > 1 else [0.0]
    body = spec.body(ref.body(ref.geom_bodyid[i]).name)
    for j, o in enumerate(offs):
      g = body.add_geom()
      g.name = f"chain_{i}_{j}"  # i = menagerie geom index (parity tests match chains to their source shape)
      g.type = mujoco.mjtGeom.mjGEOM_SPHERE
      g.size = [float(r), 0.0, 0.0]
      g.pos = (ref.geom_pos[i] + o * axis).tolist()
      g.contype, g.conaffinity, g.group, g.condim = 0, 1, 3, 3
      g.mass = 0.0
      g.margin, g.gap = 0.0, 0.0
      g.rgba = [0.3, 0.9, 0.3, 0.4]
      k += 1


def load_terrain_model(scene: str = "train", cfg: TerrainGridCfg | None = None, body_collisions: bool = True,
                       style=None, full_collision: bool = False, body_contact_sensors: bool = True,
                       replace_cylinders: bool = False, full_collision_hfield: bool = False,
                       sphere_chains: float = 0.0) -> tuple:
  """Compile the terrain scene: hfield filled from `make_grid`, plus body collision proxies; returns (MjModel, grid).
  body_collisions=False gives feet-only physics; `style(spec, grid)` may edit visuals before compiling."""
  cfg = cfg or SCENES[scene]
  grid = make_grid(cfg)
  H, slabs = grid_slabs(grid)
  # MuJoCo renormalises hfield userdata to [0, 1] at compile time, so the data must span exactly [0, 1]
  # (any padding would be silently rescaled away) -> zlow = min, zmax = range.
  zlow = float(H.min())
  zmax = max(float(H.max()) - zlow, 1e-3)
  spec = mujoco.MjSpec.from_file(str(TERRAIN_SCENE_XML))
  hf = spec.hfields[0]
  Nx, Ny = H.shape
  Lx, Ly = grid.size
  hf.ncol, hf.nrow = Nx, Ny  # MuJoCo: columns along x, rows along y
  hf.size = [(Lx - cfg.res) / 2, (Ly - cfg.res) / 2, zmax, 0.1]
  hf.userdata = ((H - zlow) / zmax).T.ravel().astype(np.float32).tolist()  # row-major, rows = y
  floor = spec.geom(c.FLOOR_GEOM)
  floor.pos = [0.0, 0.0, zlow]
  _add_body_proxies(spec, body_collisions)
  if slabs:
    _add_boxes(spec, slabs, body_contact_sensors)
  if full_collision:
    _add_full_collision(spec, replace_cylinders, full_collision_hfield)
  if sphere_chains > 0:
    _add_sphere_chains(spec, sphere_chains)
  if style is not None:
    style(spec, grid)
  return spec.compile(), grid
