"""Stair ascent protocol: course geometry and the fall-rule fixtures. CPU MuJoCo only (tools/sim2sim.SimGo2)."""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from go2_mjx import subterrains as ST  # noqa: E402

S2S = pytest.importorskip("sim2sim")


def test_ascent_courses_geometry():
  """asc<h>: 4 risers of h at 0.5 + k * tread, landing at 4h to the tile edge; crossing 15 cm onto the landing."""
  for h in ST.ASC_RISERS_CM:
    for sfx, t in ST.ASC_TREADS.items():
      up, dn = ST.COURSES[f"asc{h}{sfx}"], ST.COURSES[f"desc{h}{sfx}"]
      assert [round(a, 6) for a, _, _ in up[:4]] == [round(0.5 + t * k, 6) for k in range(4)]
      assert np.allclose([z for _, _, z in up], [h / 100 * k for k in (1, 2, 3, 4, 4)])
      assert up[-1][1] == 2.0 and dn[0] == (0.0, 0.5, h / 100 * 4)
      assert np.allclose(np.diff([z for _, _, z in dn]), -h / 100)
      assert ST.COURSE_CROSSED_R[f"asc{h}{sfx}"] == pytest.approx(0.5 + 4 * t + 0.15)
      assert ST.COURSE_STEP_R[f"asc{h}{sfx}"] == pytest.approx([0.5 + t * (k + 0.5) for k in range(4)])


def _robot_on(world, x, z, pitch=0.0):
  """SimGo2 in `world`, trunk centre at tile-centre + (x, 0), height z (world), given pitch, default joints."""
  r = S2S.SimGo2({}, 0, terrain=world)
  o = r.grid.origins[0, 0]
  r.d.qpos[:3] = [o[0] + x, o[1], z]
  r.d.qpos[3:7] = [np.cos(-pitch / 2), 0.0, np.sin(-pitch / 2), 0.0]  # nose up for pitch > 0
  mujoco.mj_forward(r.m, r.d)
  return r


def _new_rule_instant(tr):
  return tr["up_z"] < S2S.FALL_TIP_UPZ or tr["height_footprint"] < S2S.FALL_FOOTPRINT_H


def test_old_rule_fires_over_riser_edge_new_does_not():
  """Trunk centre just past a 20 cm riser, base 0.27 m above the lower tread, nose up 25 deg (mid-climb):
  the legacy rule (height over the ground under the centre < 0.12) calls it a fall; the footprint rule does not
  (the trunk's rear half is still over the lower tread, its front clear of the step)."""
  r = _robot_on("eval_asc20_boxes", 0.52, 0.27, pitch=np.radians(25))
  tr = r.truth()
  assert tr["height"] < 0.12  # old rule: fall
  assert tr["height_footprint"] < 0.27  # the footprint sees the step
  # the front of the footprint is over the 20 cm step: 0.27 - 0.20 = 0.07 > 0.06 -> not a fall
  assert not _new_rule_instant(tr)


def test_trunk_resting_on_tread_is_a_fall_for_both():
  r = _robot_on("eval_asc15_boxes", 0.92, 0.30 + 0.04)  # trunk centre 4 cm above the 2nd tread (z 0.30)
  tr = r.truth()
  assert tr["height"] < 0.12 and _new_rule_instant(tr)


def test_feet_only_trunk_sunk_into_riser_is_a_fall():
  """Feet-only physics lets the trunk pass into a step: the footprint's highest ground catches it."""
  r = S2S.SimGo2({"feet_only": True}, 0, terrain="eval_asc15_boxes")
  o = r.grid.origins[0, 0]
  r.d.qpos[:3] = [o[0] + 0.55, o[1], 0.18]  # trunk front inside the first 15 cm step
  mujoco.mj_forward(r.m, r.d)
  tr = r.truth()
  assert _new_rule_instant(tr)


def test_flat_upright_is_not_a_fall():
  r = _robot_on("eval_asc15_boxes", 0.0, 0.30)
  tr = r.truth()
  assert not _new_rule_instant(tr) and tr["height"] >= 0.12 and not tr["trunk_contact"]


def test_wilson_interval():
  lo, hi = S2S.wilson(5, 20)
  assert lo == pytest.approx(0.112, abs=2e-3) and hi == pytest.approx(0.469, abs=2e-3)
  assert S2S.wilson(0, 100)[0] == 0.0
