"""Terrain grid: determinism, ranges, spawn platforms, held-out disjointness, hfield vs ray-cast."""

import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from go2_mjx import subterrains as ST
from go2_mjx.sensors import Go2Sensors
from go2_mjx.terrain import SCENES, TerrainGridCfg, load_terrain_model, make_grid

N, RES = 80, 0.05  # one 4 m tile


@pytest.mark.parametrize("name", list(ST.EXTENDED) + list(ST.HELDOUT))
def test_subterrain_shape_and_platform(name):
  f = {**ST.EXTENDED, **ST.HELDOUT}[name][0]
  for d in (0.0, 0.5, 1.0):
    H = f(d, np.random.default_rng(0), N, RES)
    assert H.shape == (N, N) and H.dtype == np.float32 and np.all(np.isfinite(H))
    assert H.min() >= -0.9 - 1e-6 and H.max() <= 0.9 + 1e-6  # stairs: 6 steps x 0.15 m
    if name != "waves":  # spawn platform: the centre 0.5 m is flat
      c = H[N // 2 - 5: N // 2 + 5, N // 2 - 5: N // 2 + 5]
      assert np.ptp(c) < 1e-6, (name, d, np.ptp(c))


@pytest.mark.parametrize("name", ["stairs_up", "boxes", "random_rough", "slope_up", "gaps", "pit", "rails", "waves"])
def test_difficulty_scales(name):
  f = ST.EXTENDED[name][0]
  amp = lambda d: np.abs(f(d, np.random.default_rng(0), N, RES)).mean()  # area x height (gap depth is fixed)
  assert amp(1.0) > amp(0.0)


def test_easygaps_start_shallow_and_visible():
  """extended_easygaps: level-0 gaps / stone holes are 5 cm deep and the gap spans >= 2 hfield nodes; level 9
  matches the original depth. Only gaps and stepping stones differ from EXTENDED."""
  E = ST.EXTENDED_EASYGAPS
  assert set(E) == set(ST.EXTENDED)
  assert all(E[k] == ST.EXTENDED[k] for k in E if k not in ("gaps", "stepping_stones"))
  for k in ("gaps", "stepping_stones"):
    H0 = E[k][0](0.0, np.random.default_rng(0), N, RES)
    H1 = E[k][0](1.0, np.random.default_rng(0), N, RES)
    assert np.isclose(H0.min(), -0.05) and np.isclose(H1.min(), -ST.PIT_DEPTH)
  H0 = E["gaps"][0](0.0, np.random.default_rng(0), N, RES)
  assert (H0[N // 2] < 0).sum() >= 4  # two sides x >= 2 nodes


def test_curbs_kind_and_eval_world():
  assert set(ST.EXTENDED_CURBS) == set(ST.EXTENDED) | {"curbs"}
  assert all(ST.EXTENDED_CURBS[k] == ST.EXTENDED[k] for k in ST.EXTENDED)
  for d in (0.0, 0.4, 1.0):
    H = ST.curbs(d, np.random.default_rng(1), N, RES)
    c = H[N // 2 - 10: N // 2 + 10, N // 2 - 10: N // 2 + 10]  # 1 m spawn platform
    assert np.ptp(c) < 1e-6 and H.min() == 0.0
    assert 0.85 * (0.03 + 0.12 * d) - 1e-6 <= H.max() <= 0.03 + 0.12 * d + 1e-6
    assert (H[N // 2, N // 2:] > 0).sum() >= 2 * int(0.15 / RES)  # at least two curbs on a ray from the spawn
  H = ST.unitree_curbs(0.5, np.random.default_rng(0), N, RES)
  ray = H[N // 2, N // 2:]  # node i at r = (i + 0.5) * RES
  r = (np.arange(len(ray)) + 0.5) * RES
  assert np.allclose(ray[(r > 1.0) & (r < 1.2)], 0.08) and np.allclose(ray[(r > 1.4) & (r < 1.6)], 0.08)
  assert np.allclose(ray[(r > 1.2) & (r < 1.4)], 0.0) and np.allclose(ray[r < 1.0], 0.0) and np.allclose(ray[r > 1.6], 0.0)


def test_heldout_disjoint_from_training():
  assert not set(ST.HELDOUT) & set(ST.EXTENDED)
  assert set(ST.STOCK) <= set(ST.EXTENDED)


def test_grid_determinism_and_layout():
  a, b = make_grid(TerrainGridCfg(seed=3)), make_grid(TerrainGridCfg(seed=3))
  assert np.array_equal(a.heights, b.heights)
  cfg = a.cfg
  assert a.origins.shape == (cfg.rows, cfg.cols, 3)
  # curriculum: a column keeps its kind across rows, difficulty rises with the row
  assert all(len({a.kinds[r][c] for r in range(cfg.rows)}) == 1 for c in range(cfg.cols))
  assert np.all(np.diff(a.difficulty, axis=0) > -1.0 / cfg.rows)
  # every training kind appears
  assert set(a.kind_names) == {k for row in a.kinds for k in row}


def test_eval_worlds_fixed_seed():
  for s in ("eval_rough", "eval_extended", "eval_heldout"):
    assert SCENES[s].seed == 20260914 and not SCENES[s].curriculum


@pytest.fixture(scope="module")
def train_model():
  return load_terrain_model("train")


def test_hfield_matches_raycast(train_model):
  m, g = train_model
  sens = Go2Sensors.from_model(m)
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  rng = np.random.default_rng(1)
  err = []
  for _ in range(300):
    xy = rng.uniform([-24, -44], [24, 44])
    dist = mujoco.mj_ray(m, d, np.array([*xy, 3.0]), np.array([0, 0, -1.0]), None, 1, -1, np.zeros(1, np.int32))
    err.append(abs((3.0 - dist) - float(sens.terrain_height(jnp.asarray(xy)))))
  # bilinear vs MuJoCo's triangles only differ inside the 5 cm cells that straddle a vertical step edge
  assert np.median(err) < 1e-3 and np.percentile(err, 95) < 0.015


def test_origins_on_ground(train_model):
  m, g = train_model
  sens = Go2Sensors.from_model(m)
  o = g.origins.reshape(-1, 3)
  assert np.allclose(np.asarray(sens.terrain_height(jnp.asarray(o[:, :2]))), o[:, 2], atol=1e-4)


def test_body_proxies(train_model):
  m, _ = train_model
  for n in ("FL_knee_col", "RR_knee_col"):  # knees collide with the floor only
    gid = m.geom(n).id
    assert m.geom_contype[gid] == 0 and m.geom_conaffinity[gid] == 1 and m.geom_margin[gid] == 0
  for n in ("base_col_m", "base_col_f"):  # contact-detected geometrically, no physics
    assert m.geom_conaffinity[m.geom(n).id] == 0
