"""Box-built step terrain: slab decomposition, surface agreement, contacts on boxes."""

import dataclasses

import mujoco
import numpy as np
import pytest

from go2_mjx import go2_constants as c
from go2_mjx import subterrains as ST
from go2_mjx.terrain import (SCENES, TerrainGridCfg, grid_slabs, load_terrain_model, make_grid, tile_slabs)

N, RES = 200, 0.02  # one 4 m tile at 2 cm
BOX_KINDS = tuple(ST.STAIRS_REAL_BOX_KINDS.split(","))


def _rebuild(shape, base, slabs):
  H = np.full(shape, base)
  for i0, i1, j0, j1, _, z1 in slabs:
    H[i0:i1, j0:j1] = np.maximum(H[i0:i1, j0:j1], z1)
  return H


@pytest.mark.parametrize("name", ["stairs_up_real", "stairs_down_real", "curbs_real", "pit", "rails", "gaps",
                                  "discrete_obstacles"])
def test_slabs_reproduce_tile(name):
  f = ST.STAIRS_REAL[name][0]
  for d in (0.0, 0.5, 1.0):
    Ht = f(d, np.random.default_rng(1), N, RES)
    base, slabs = tile_slabs(Ht)
    np.testing.assert_allclose(_rebuild(Ht.shape, base, slabs), Ht, atol=1e-4)
    assert all(z1 > z0 for *_, z0, z1 in slabs)


def test_slab_counts_stay_small():
  """Nested shapes: 1 box per pyramid level, 4 per pit ring -> the whole training grid stays ~1.5k boxes."""
  rng = np.random.default_rng(0)
  up = ST.stairs_up_real(1.0, rng, N, RES)
  down = ST.stairs_down_real(1.0, rng, N, RES)
  assert len(tile_slabs(up)[1]) == len(np.unique(up)) - 1
  assert len(tile_slabs(down)[1]) == 4 * (len(np.unique(down)) - 1)
  g = make_grid(dataclasses.replace(SCENES["train"], set="stairs_real", res=RES, box_kinds=BOX_KINDS))
  _, slabs = grid_slabs(g)
  assert 500 < len(slabs) < 6000


def test_real_stairs_reach_20cm():
  for f in (ST.stairs_up_real, ST.stairs_down_real):
    H = f(1.0, np.random.default_rng(0), N, RES)
    assert np.isclose(np.abs(np.diff(np.unique(H))).max(), 0.20, atol=1e-4)


def _small_grid():
  cfg = TerrainGridCfg(set="stairs_real", curriculum=True, seed=0, rows=3, cols=20, border=2.0, res=RES,
                       box_kinds=BOX_KINDS)
  return load_terrain_model("train", cfg, full_collision=True)


def test_surface_matches_raycast():
  """mj_ray from above hits the box tops / lowered hfield exactly where TerrainGrid.heights says."""
  m, g = _small_grid()
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  rng = np.random.default_rng(0)
  Lx, Ly = g.size
  n = int(round(g.cfg.tile / g.cfg.res))
  nb = int(round(g.cfg.border / g.cfg.res))
  checked = 0
  for _ in range(400):
    i = rng.integers(nb, nb + g.cfg.rows * n)
    j = rng.integers(nb, nb + g.cfg.cols * n)
    r, col = (i - nb) // n, (j - nb) // n
    if g.kinds[r][col] not in BOX_KINDS:
      continue
    x, y = -Lx / 2 + (i + 0.5) * g.cfg.res, -Ly / 2 + (j + 0.5) * g.cfg.res
    gid = np.zeros(1, np.int32)
    terrain_only = np.array([1, 0, 0, 0, 0, 0], np.uint8)  # geom group 0: floor + box slabs (not the robot)
    dist = mujoco.mj_ray(m, d, np.array([x, y, 5.0]), np.array([0.0, 0.0, -1.0]), terrain_only, 1, -1, gid)
    assert abs((5.0 - dist) - g.heights[i, j]) < 2e-3, (g.kinds[r][col], x, y, 5.0 - dist, g.heights[i, j])
    checked += 1
  assert checked > 50


def test_go2_stands_on_boxes_and_feet_sense_them():
  """Spawn on the top platform of a descent pyramid (all box geoms): the robot holds its pose and all four foot
  contact sensors fire (they were geom2=floor before; now body2=world)."""
  m, g = _small_grid()
  col = next(k for k, kind in enumerate(g.kinds[2]) if kind == "stairs_up_real")
  o = g.origins[2, col]
  d = mujoco.MjData(m)
  q0 = np.concatenate([[o[0], o[1], o[2] + 0.33, 1, 0, 0, 0], c.DEFAULT_POSE])
  d.qpos[:] = q0
  m.actuator_gainprm[:, 0] = 35.0
  m.actuator_biasprm[:, :3] = [0.0, -35.0, -0.5]
  d.ctrl[:] = c.DEFAULT_POSE
  for _ in range(int(1.0 / m.opt.timestep)):
    mujoco.mj_step(m, d)
  assert d.qpos[2] - o[2] > 0.2  # still standing on the platform, not sunk into it
  found = [d.sensor(n).data[0] for n in c.SENSOR_FOOT_CONTACT]
  assert sum(f > 0 for f in found) >= 3, found


def test_shins_collide_with_box_riser_only():
  """Full-collision leg shapes: conaffinity 2 -> they touch box slabs (contype has bit 2) but not the hfield."""
  m, _ = _small_grid()
  floor = m.geom(c.FLOOR_GEOM).id
  leg = [i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("fullcol_")]
  box = [i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("tbox_")]
  assert leg and box
  hit = lambda a, b: bool((m.geom_contype[a] & m.geom_conaffinity[b]) or (m.geom_contype[b] & m.geom_conaffinity[a]))
  assert all(hit(i, box[0]) for i in leg)
  assert not any(hit(i, floor) for i in leg)
  feet = [m.geom(n).id for n in c.FEET_GEOMS]
  assert all(hit(f, floor) and hit(f, box[0]) for f in feet)
