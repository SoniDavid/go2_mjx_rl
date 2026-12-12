"""Curriculum probe: a trained policy on the *training* grid at every level, one 20 s episode per env.

Per terrain kind x level it reports what the curriculum will do with the policy:
  fell (and why: base contact / low base / tipped over / off the map), promoted (> tile/2), demoted
  (< half the commanded path), median displacement, and the fraction of steps whose reward is clipped
  to 0 by max(0, sum) (on those steps falling costs nothing).

Deterministic policy, nominal model (no DR), no pushes. Commands follow the env config (heading mode on
for Go2JoystickRough unless --no_heading).

  python tools/curriculum_probe.py logs/Go2JoystickRough/<run> [--n 2000] [--no_heading]
  -> <run>/curriculum_probe[_noheading].{md,json}
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import go2_mjx.compat  # noqa: E402,F401
from go2_mjx.envs import rough as RG  # noqa: E402
from eval_policy import load_policy  # noqa: E402

T = 1000  # one 20 s episode
# Per-kind gate: priority kinds (stairs, curbs, slopes, rough, obstacles) must promote at low and middle levels;
# gaps, stepping stones and pits have their own, lower target.
PRIORITY_KINDS = ("stairs_up", "stairs_down", "slope_up", "slope_down", "random_rough", "boxes", "discrete_obstacles")
SECONDARY_KINDS = ("gaps", "stepping_stones", "pit")
PRIORITY_PROMOTE, SECONDARY_PROMOTE = 0.7, 0.5


def run_config(run: Path):
  """rough_config() with the run's reward set applied (so per-term rewards are the ones it trained on)."""
  rc = json.loads((run / "config.json").read_text())
  rs = rc.get("reward_set", "go1")
  cfg = RG.rough_config()
  cfg.actor_groups = rc["env_config"]["actor_groups"]  # height-map arm: the policy needs the terrain obs group
  for k in ("joint_damping", "dr_joint_damping", "terrain_set", "terrain_res"):  # replay = the training env exactly
    if k in rc["env_config"]:
      cfg[k] = rc["env_config"][k]
  for k, v in RG.REWARD_SETS[rs].items():
    node = cfg
    *path, leaf = k.split(".")
    for part in path:
      node = node[part]
    node[leaf] = v

  def merge(node, d):  # the run's full saved env_config wins (recipe keys: gait, curriculum, cmd_aim_p, stage, ...)
    for k, v in d.items():
      if isinstance(v, dict) and k in node and hasattr(node[k], "keys"):
        merge(node[k], v)
      else:
        try:
          node[k] = v
        except Exception:  # noqa: BLE001  (type-locked ConfigDict leaf): keep the default
          pass
  merge(cfg, rc["env_config"])
  return cfg


def probe(run: Path, n: int, heading: bool, seed: int = 0):
  cfg = run_config(run)
  cfg.curriculum.max_init_level = 9  # spread over all levels
  cfg.pert_config.enable = False
  cfg.command_config.heading_mode = heading
  env = RG.RoughJoystick("train", cfg)
  pol, _ = load_policy(run, env)
  s0 = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(seed), n))
  cc = env._config.curriculum

  names = list(env.reward_names)
  K = len(names)

  @jax.jit
  def roll(s, key):
    def body(c, k):
      s, alive, acc = c
      a, _ = jax.vmap(pol)(s.obs, jax.random.split(k, n))
      ns = jax.vmap(env.step)(s, a)

      def causes(d):
        p = d.geom_xpos[env._proxy_ids]
        touch = p[:, 2] - env._proxy_r < env.sens.terrain_height(p[:, :2]) + RG.CONTACT_TOL
        priv = env.sens.privileged(d)
        q = d.qpos[3:7]
        up_z = 1 - 2 * (q[1] ** 2 + q[2] ** 2)  # body z axis . world z
        return jnp.stack([jnp.any(touch & env._proxy_is_base),
                          priv["base_height"] < env._config.min_base_height,
                          up_z < 0,
                          jnp.any(jnp.abs(d.qpos[:2]) > env.half_map - cc.map_margin)])

      w = alive.astype(jnp.float32)
      cmd_n = jnp.linalg.norm(ns.info["command"][:, :2], axis=-1)
      moving = w * (cmd_n > 0.1)
      terms = jnp.stack([ns.metrics[f"reward/{k}"] for k in names], -1)  # weighted, per second
      acc = {"terms": acc["terms"] + terms * w[:, None], "speed": acc["speed"] + ns.metrics["speed"] * moving,
             "cmd": acc["cmd"] + cmd_n * moving}
      out = dict(alive=alive, done=(ns.done > 0.5) & alive, cause=jax.vmap(causes)(ns.data),
                 clipped=ns.metrics["reward_clipped"], xy=ns.data.qpos[:, :2], cmd=cmd_n,
                 max_rise=ns.info.get("max_rise", jnp.zeros(n)))
      return (ns, alive & (ns.done < 0.5), acc), out
    acc0 = {"terms": jnp.zeros((n, K)), "speed": jnp.zeros(n), "cmd": jnp.zeros(n)}
    (_, _, acc), out = jax.lax.scan(body, (s, jnp.ones(n, bool), acc0), jax.random.split(key, T))
    return out, acc

  o, acc = roll(s0, jax.random.PRNGKey(seed + 1))
  o = jax.tree.map(np.asarray, o)
  acc = jax.tree.map(np.asarray, acc)
  alive, w = o["alive"], o["alive"].astype(float)
  steps = alive.sum(0)
  fell = steps < T
  last = np.clip(steps - 1, 0, T - 1)
  idx = np.arange(n)
  dist = np.linalg.norm(o["xy"][last, idx] - np.asarray(s0.info["spawn_xy"]), axis=-1)
  cmd_path = (o["cmd"] * w).sum(0) * env.dt
  cause = np.where(fell[:, None], o["cause"][last, idx], False)  # (n, 4) at the terminal step
  clip = (o["clipped"] * w).sum(0) / np.maximum(w.sum(0), 1)
  lvl = np.asarray(s0.info["terrain_level"])
  col = np.asarray(s0.info["terrain_col"])
  kind = np.array([env.grid.kinds[r][c] for r, c in zip(lvl, col)])
  up = dist > env.tile / 2
  down = (dist < 0.5 * cmd_path) & ~up

  def stats(m):
    f = max(fell[m].sum(), 1)
    terms = acc["terms"][m].sum(0) / max(w[:, m].sum(), 1)  # mean weighted reward per alive second
    return {"speed_ratio": float(acc["speed"][m].sum() / max(acc["cmd"][m].sum(), 1e-6)),
            "terms": {k: float(v) for k, v in zip(names, terms)},
            "n": int(m.sum()), "fell": float(fell[m].mean()), "promote": float(up[m].mean()),
            "demote": float(down[m].mean()), "dist_median": float(np.median(dist[m])),
            "cmd_path_median": float(np.median(cmd_path[m])), "clipped": float(clip[m].mean()),
            "cause_base_contact": float(cause[m, 0].sum() / f), "cause_low": float(cause[m, 1].sum() / f),
            "cause_tipped": float(cause[m, 2].sum() / f), "cause_off_map": float(cause[m, 3].sum() / f)}

  res = {"run": str(run), "heading_mode": heading, "reward_terms": names, "n": n, "overall": stats(np.ones(n, bool)),
         "by_level": {int(L): stats(lvl == L) for L in range(env.rows)},
         "by_kind": {k: stats(kind == k) for k in env.grid.kind_names},
         "by_kind_level_third": {k: {b: stats((kind == k) & (lvl // 4 == i)) for i, b in enumerate(("L0-3", "L4-7", "L8-9"))
                                     if ((kind == k) & (lvl // 4 == i)).any()} for k in env.grid.kind_names}}
  res["kind_gate"] = kind_gate(res)
  if hasattr(env, "_tile_is_asc"):
    res["ascent_rule"] = ascent_rule(env, o, last, idx, lvl, col, fell, cmd_path)
  return res


ASC_MIN_PATH = 1.5  # m of commanded path that reaches 1 riser from the pit centre (0.5 m platform + tread + slack)


def ascent_rule(env, o, last, idx, lvl, col, fell, cmd_path):
  """The ascent curriculum rule (curriculum.promote_rise_steps) on ascent tiles, per level: promote / demote rates and
  why demoted: fell (terminated), short command path (< ASC_MIN_PATH, could not have reached a riser), or a genuine
  failure (full episode, enough commanded path, < 1 riser gained)."""
  n_rise = float(env._config.curriculum.get("promote_rise_steps", 0.0)) or 2.0
  asc = np.asarray(env._tile_is_asc)[lvl, col]
  riser = np.asarray(env._tile_riser)[lvl, col]
  mr = o["max_rise"][last, idx]
  up = mr >= n_rise * riser
  down = (mr < riser) & ~up
  out = {}
  for L in range(env.rows):
    m = asc & (lvl == L)
    if not m.any():
      continue
    dm = m & down
    nd = max(dm.sum(), 1)
    out[L] = {"n": int(m.sum()), "riser_cm": float(100 * riser[m].mean()), "promote": float(up[m].mean()),
              "demote": float(down[m].mean()), "fell": float(fell[m].mean()),
              "rise_over_riser_med": float(np.median(mr[m] / riser[m])),
              "demote_by_fell": float((dm & fell).sum() / nd),
              "demote_by_short_cmd": float((dm & ~fell & (cmd_path < ASC_MIN_PATH)).sum() / nd),
              "demote_by_failed_climb": float((dm & ~fell & (cmd_path >= ASC_MIN_PATH)).sum() / nd)}
  return out


def kind_gate(res):
  out = {}
  for k in PRIORITY_KINDS + SECONDARY_KINDS:
    d = res["by_kind_level_third"].get(k, {})
    lo = d.get("L0-3", {}).get("promote")
    mid = d.get("L4-7", {}).get("promote")
    if k in PRIORITY_KINDS:
      ok = lo is not None and lo > PRIORITY_PROMOTE and (mid is None or mid > PRIORITY_PROMOTE)
      tgt = PRIORITY_PROMOTE
    else:
      ok = lo is not None and lo > SECONDARY_PROMOTE
      tgt = SECONDARY_PROMOTE
    out[k] = {"L0-3": lo, "L4-7": mid, "target": tgt, "pass": bool(ok)}
  return {"kinds": out, "priority_pass": all(out[k]["pass"] for k in PRIORITY_KINDS if k in out),
          "secondary_pass": all(out[k]["pass"] for k in SECONDARY_KINDS if k in out)}


def to_md(r):
  hdr = "| {} | n | fell | promote | demote | dist med (m) | cmd path med (m) | speed ratio | clipped | fell by: base / low / tipped / off |"
  sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"
  row = lambda name, s: (f"| {name} | {s['n']} | {s['fell']:.2f} | {s['promote']:.2f} | {s['demote']:.2f} | "
                         f"{s['dist_median']:.2f} | {s['cmd_path_median']:.1f} | {s['speed_ratio']:.2f} | {s['clipped']:.2f} | "
                         f"{s['cause_base_contact']:.2f} / {s['cause_low']:.2f} / {s['cause_tipped']:.2f} / {s['cause_off_map']:.2f} |")
  L = [f"# Curriculum probe: `{r['run']}`", "",
       f"heading commands: **{r['heading_mode']}**, {r['n']} envs, one 20 s episode, deterministic, nominal model, no pushes.",
       "Promote: displacement > 2 m. Demote: displacement < half the commanded path. Causes are fractions of falls.", "",
       hdr.format("level"), sep, row("all", r["overall"])]
  L += [row(f"L{k}", s) for k, s in r["by_level"].items()]
  L += ["", hdr.format("kind"), sep] + [row(k, s) for k, s in r["by_kind"].items()]
  L += ["", hdr.format("kind / levels"), sep]
  L += [row(f"{k} {b}", s) for k, d in r["by_kind_level_third"].items() for b, s in d.items()]
  # mean weighted reward per alive second (the policy's view of each term), overall and per kind at L0-3
  names = r["reward_terms"]
  cols = [("all", r["overall"])] + [(f"{k} L0-3", d["L0-3"]) for k, d in r["by_kind_level_third"].items() if "L0-3" in d]
  L += ["", "Mean weighted reward per alive second (before `max(0, .)` and `dt`):", "",
        "| term | " + " | ".join(c for c, _ in cols) + " |", "|---|" + "---:|" * len(cols)]
  for t in names:
    L.append(f"| {t} | " + " | ".join(f"{s['terms'][t]:+.3f}" for _, s in cols) + " |")
  L.append("| **sum** | " + " | ".join(f"{sum(s['terms'].values()):+.3f}" for _, s in cols) + " |")
  if "kind_gate" in r:
    kg = r["kind_gate"]
    L += ["", "## Per-kind gate", "",
          f"Priority kinds: promote > {PRIORITY_PROMOTE} at L0-3 and L4-7. Secondary (gaps, stones, pit): promote > "
          f"{SECONDARY_PROMOTE} at L0-3.", "", "| kind | L0-3 promote | L4-7 promote | target | pass |", "|---|---:|---:|---:|---|"]
    for k, g in kg["kinds"].items():
      f = lambda v: "—" if v is None else f"{v:.2f}"  # noqa: E731
      L.append(f"| {k} | {f(g['L0-3'])} | {f(g['L4-7'])} | {g['target']} | {'pass' if g['pass'] else 'FAIL'} |")
    L.append(f"| **priority kinds** | | | | **{'PASS' if kg['priority_pass'] else 'FAIL'}** |")
    L.append(f"| **secondary kinds** | | | | **{'PASS' if kg['secondary_pass'] else 'FAIL'}** |")
  if "ascent_rule" in r:
    L += ["", "## Ascent tiles under the height-gained rule (promote >= 2 risers, demote < 1)", "",
          "| level | riser cm | n | promote | demote | fell | rise / riser (median) | demoted by: fell / short cmd / failed climb |",
          "|---|---:|---:|---:|---:|---:|---:|---|"]
    for lv, a in r["ascent_rule"].items():
      L.append(f"| L{lv} | {a['riser_cm']:.1f} | {a['n']} | {a['promote']:.2f} | {a['demote']:.2f} | {a['fell']:.2f} | "
               f"{a['rise_over_riser_med']:.2f} | {a['demote_by_fell']:.2f} / {a['demote_by_short_cmd']:.2f} / "
               f"{a['demote_by_failed_climb']:.2f} |")
  if "replay" in r:
    rp = r["replay"]
    L += ["", f"## Curriculum replay: true mean level over all {rp['n']} envs (training env: DR, pushes, heading cmds)", "",
          "| after episode | " + " | ".join(str(i + 1) for i in range(len(rp["mean_level"]))) + " |",
          "|---|" + "---:|" * len(rp["mean_level"]),
          "| mean level | " + " | ".join(f"{v:.2f}" for v in rp["mean_level"]) + " |",
          "| p90 level | " + " | ".join(f"{v:.0f}" for v in rp["p90_level"]) + " |"]
  return "\n".join(L) + "\n"


def replay(run: Path, n: int, episodes: int, seed: int = 0):
  """Replay the training env exactly (curriculum, DR, pushes, autoreset) with the deterministic policy. The mean level
  over all envs is unbiased; Brax's training metric only sees recently finished, mostly short, episodes."""
  import functools
  from mujoco_playground._src import wrapper
  from go2_mjx.envs import randomizer_for
  env = RG.RoughJoystick("train", run_config(run))
  pol, _ = load_policy(run, env)
  rf = functools.partial(randomizer_for(env), rng=jax.random.split(jax.random.PRNGKey(seed + 2000), n))
  wenv = wrapper.wrap_for_brax_training(env, episode_length=env._config.episode_length, action_repeat=1,
                                        randomization_fn=rf)
  s = jax.jit(wenv.reset)(jax.random.split(jax.random.PRNGKey(seed + 3000), n))

  @jax.jit
  def block(s, key):
    def body(s, k):
      a, _ = jax.vmap(pol)(s.obs, jax.random.split(k, n))
      return wenv.step(s, a), None
    return jax.lax.scan(body, s, jax.random.split(key, T))[0]

  mean, p90 = [], []
  for e in range(episodes):
    s = block(s, jax.random.PRNGKey(seed + 4000 + e))
    lv = np.asarray(s.info["terrain_level"])
    mean.append(float(lv.mean()))
    p90.append(float(np.percentile(lv, 90)))
    print(f"replay block {e + 1}: mean level {mean[-1]:.2f}  p90 {p90[-1]:.0f}", flush=True)
  return {"n": n, "episodes": episodes, "mean_level": mean, "p90_level": p90}


def main():
  p = argparse.ArgumentParser()
  p.add_argument("run")
  p.add_argument("--n", type=int, default=2000)
  p.add_argument("--no_heading", action="store_true")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--replay", type=int, default=10, help="curriculum replay episodes (0 = skip)")
  a = p.parse_args()
  run = Path(a.run).resolve()
  r = probe(run, a.n, not a.no_heading, a.seed)
  if a.replay and not a.no_heading:
    r["replay"] = replay(run, 2048, a.replay, a.seed)
  stem = run / ("curriculum_probe" + ("_noheading" if a.no_heading else ""))
  stem.with_suffix(".json").write_text(json.dumps(r, indent=2))
  md = to_md(r)
  stem.with_suffix(".md").write_text(md)
  print(md)


if __name__ == "__main__":
  main()
