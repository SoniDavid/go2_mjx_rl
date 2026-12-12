"""System-level reward test: does the reward rank simple behaviours sensibly before any training?

Rolls out the nominal Go2 joystick env (no DR, no pushes) with fixed commands and three hand-made policies:
  zero    -- action 0: PD holds the default pose (a "standing" policy)
  random  -- uniform random actions in [-1, 1] (flailing)
  trot    -- open-loop diagonal trot at 2 Hz (moves the feet; not tuned to actually walk)
Writes tools/out/reward_audit.{md,json}: per-term weighted contribution per second (sum = reward/dt
before clipping), fraction of steps whose total was clipped to 0, termination rate, and pass/fail checks.

  python tools/reward_audit.py            # flat
  python tools/reward_audit.py --terrain  # rough, per terrain kind

--terrain: rough weights, every env on one terrain kind at level 5 of 10. Checks per kind that standing is not
terminated and that walking pays more than standing under a 0.5 m/s command.
"""

import argparse

import json
import os
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")

import jax
import jax.numpy as jnp
import numpy as np

from go2_mjx.envs import make_env

OUT = Path(__file__).resolve().parent / "out"
N, T = 256, 500  # envs x steps (10 s at 50 Hz)
COMMANDS = {"stand": [0.0, 0.0, 0.0], "walk_0.5": [0.5, 0.0, 0.0], "turn_1.0": [0.0, 0.0, 1.0]}


def trot(t):
  ph = 2 * jnp.pi * 2.0 * t
  leg = lambda p: jnp.array([0.0, -0.4 * jnp.sin(p), -0.8 * jnp.clip(jnp.sin(p), 0, None)])
  a, b = leg(ph), leg(ph + jnp.pi)
  return jnp.concatenate([a, b, b, a])  # FL, FR, RL, RR: FL+RR in phase


POLICIES = {
    "zero": lambda k, t: jnp.zeros(12),
    "random": lambda k, t: jax.random.uniform(k, (12,), minval=-1, maxval=1),
    "trot": lambda k, t: trot(t),
}


def rollout(env, policy, cmd, cols_list=None, level=5):
  """cols_list: list of column arrays (rough env); one result per entry, all from a single compile."""
  reset = jax.vmap(env.reset)
  step = jax.vmap(env.step)
  names = [f"reward/{k}" for k in env.reward_names]

  @jax.jit
  def run(keys, cols):
    s = reset(keys)
    s = s.replace(info={**s.info, "command": jnp.tile(jnp.asarray(cmd), (N, 1))})
    if cols is not None:  # place env i on tile (level, cols[i])
      lv = jnp.full((N,), level)
      q = jax.vmap(env._place)(lv, cols, jax.random.split(jax.random.PRNGKey(3), N))
      s = s.replace(data=s.data.replace(qpos=q, qvel=jnp.zeros_like(s.data.qvel)),
                    info={**s.info, "terrain_level": lv, "terrain_col": cols, "spawn_xy": q[:, :2], "last_xy": q[:, :2]})

    def body(carry, i):
      s, alive, k = carry
      k, sub = jax.random.split(k)
      a = jax.vmap(lambda kk: policy(kk, i * env.dt))(jax.random.split(sub, N))
      s = step(s, a)
      w = alive.astype(jnp.float32)
      raw = sum(s.metrics[n] for n in names)
      rec = {n: s.metrics[n] * w for n in names}
      rec["clipped"] = (raw < 0) * w
      rec["alive"] = w
      rec["done"] = s.done * w
      rec["lin_vel_err"] = s.metrics["lin_vel_err"] * w
      alive = alive & (s.done == 0)
      return (s, alive, k), jax.tree.map(jnp.sum, rec)

    _, rec = jax.lax.scan(body, (s, jnp.ones(N, bool), jax.random.PRNGKey(9)), jnp.arange(T))
    return jax.tree.map(jnp.sum, rec)

  def summarise(rr):
    r = {k: float(v) for k, v in rr.items()}
    alive = r.pop("alive")
    out = {k.removeprefix("reward/"): v / alive for k, v in r.items() if k.startswith("reward/")}
    out["_total"] = sum(out.values())
    out["_clipped_frac"] = r["clipped"] / alive
    out["_terminated_frac"] = r["done"] / N
    out["_lin_vel_err"] = r["lin_vel_err"] / alive
    return out

  keys = jax.random.split(jax.random.PRNGKey(0), N)
  if cols_list is None:
    return summarise(run(keys, None))
  return [summarise(run(keys, cl)) for cl in cols_list]


def audit_terrain():
  env = make_env("Go2JoystickRough", overrides={"pert_config.enable": False, "command_config.mean_resample_s": 1e6, "command_config.heading_mode": False,
                                                "latency_substeps": [0, 0]})
  g, level = env.grid, 5
  kinds = list(g.kind_names)
  cols_list = []
  for k in kinds:
    cols = np.array([c for c in range(g.cfg.cols) if g.kinds[level][c] == k])
    cols_list.append(jnp.asarray(np.resize(cols, N)))
  cmds = {"stand": [0.0, 0.0, 0.0], "walk_0.5": [0.5, 0.0, 0.0]}
  res = {c: {p: dict(zip(kinds, rollout(env, POLICIES[p], cmd, cols_list, level))) for p in POLICIES}
         for c, cmd in cmds.items()}
  sc = env.config.reward_config.scales
  checks, rows = [], []
  for k in kinds:
    st, z, tr = res["stand"]["zero"][k], res["walk_0.5"]["zero"][k], res["walk_0.5"]["trot"][k]
    # a walker gains the tracking it misses standing AND escapes the stuck penalty a stander pays
    headroom = (sc.tracking_lin_vel + sc.tracking_ang_vel) - (z["tracking_lin_vel"] + z["tracking_ang_vel"]) - z["stuck"]
    gait = -sum(v for kk, v in tr.items() if not kk.startswith("_") and v < 0 and kk != "stuck") + (z["pose"] - tr["pose"])
    checks.append((f"{k}: zero action standing is not terminated ({st['_terminated_frac']:.2f})", st["_terminated_frac"] < 0.05))
    checks.append((f"{k}: walking pays (headroom {headroom:.3f} > trot gait cost {gait:.3f})", headroom > gait))
    rows.append(f"| {k} | {st['_total']:+.3f} | {z['_total']:+.3f} | {tr['_total']:+.3f} | "
                f"{res['walk_0.5']['random'][k]['_total']:+.3f} | {z['orientation']:+.3f} | {z['stuck']:+.3f} | "
                f"{tr['undesired_contacts']:+.3f} | {tr['_terminated_frac']:.2f} | {headroom:.3f} | {gait:.3f} |")
  lines = [f"# Reward audit on rough terrain (Go2JoystickRough weights, level {level}/10, nominal model, no pushes)", "",
           f"{N} envs per kind x {T} steps. Totals are weighted reward per second (before the clip at 0).", "",
           "| kind | stand/zero | walk/zero | walk/trot | walk/random | orient (walk/zero) | stuck (walk/zero) | "
           "undesired (trot) | trot terminated | headroom (+stuck relief) | trot gait cost (excl. stuck) |", "|---|" + "---:|" * 10, *rows, "",
           "## Checks", "", *[f"- [{'x' if ok else ' '}] {n}" for n, ok in checks]]
  (OUT / "reward_audit_terrain.json").write_text(json.dumps({"results": res, "checks": checks}, indent=2))
  (OUT / "reward_audit_terrain.md").write_text("\n".join(lines) + "\n")
  print("\n".join(lines))
  if not all(ok for _, ok in checks):
    raise SystemExit("terrain reward audit: some checks FAILED")


def main():
  env = make_env("Go2JoystickFlat", overrides={"pert_config.enable": False, "command_config.mean_resample_s": 1e6, "command_config.heading_mode": False,
                                               "latency_substeps": [0, 0]})
  res = {c: {p: rollout(env, POLICIES[p], cmd) for p in POLICIES} for c, cmd in COMMANDS.items()}

  checks = []
  s = res["stand"]
  checks.append(("stand: zero-action total > random total", s["zero"]["_total"] > s["random"]["_total"]))
  checks.append(("stand: zero action never terminates", s["zero"]["_terminated_frac"] == 0))
  checks.append(("random actions terminate more than zero action",
                 s["random"]["_terminated_frac"] >= s["zero"]["_terminated_frac"]))
  scales = env.config.reward_config.scales
  for c in ("walk_0.5", "turn_1.0"):
    z, tr = res[c]["zero"], res[c]["trot"]
    track = z["tracking_lin_vel"] + z["tracking_ang_vel"]
    worst = min((v, k) for k, v in z.items() if not k.startswith("_") and v < 0)
    checks.append((f"{c}, zero action: largest penalty ({worst[1]} {worst[0]:.3f}) < tracking ({track:.3f})",
                   -worst[0] < track))
    # Walking must pay: the tracking reward still available to a standing robot has to exceed what a
    # stepping gait costs (penalties of the open-loop trot, plus the pose reward it gives up).
    headroom = (scales.tracking_lin_vel + scales.tracking_ang_vel) - track
    gait_cost = -sum(v for k, v in tr.items() if not k.startswith("_") and v < 0) + (z["pose"] - tr["pose"])
    checks.append((f"{c}: tracking headroom over standing ({headroom:.3f}) > trot gait cost ({gait_cost:.3f})",
                   headroom > gait_cost))
  checks.append(("walk_0.5: trot earns feet_air_time > zero action",
                 res["walk_0.5"]["trot"]["feet_air_time"] > res["walk_0.5"]["zero"]["feet_air_time"]))

  OUT.mkdir(exist_ok=True)
  (OUT / "reward_audit.json").write_text(json.dumps({"results": res, "checks": checks}, indent=2))
  terms = list(env.reward_names) + ["_total", "_clipped_frac", "_terminated_frac", "_lin_vel_err"]
  lines = ["# Reward audit (Go2JoystickFlat, nominal model, no pushes, no latency)", "",
           f"{N} envs x {T} steps. Values are weighted contributions per second (total reward per step = "
           "max(0, _total) x dt), averaged over steps while alive.", ""]
  for c in COMMANDS:
    lines += [f"## command `{c}` = {COMMANDS[c]}", "", "| term | " + " | ".join(POLICIES) + " |",
              "|---|" + "---:|" * len(POLICIES)]
    for t in terms:
      lines.append(f"| {t} | " + " | ".join(f"{res[c][p][t]:+.4f}" for p in POLICIES) + " |")
    lines.append("")
  lines += ["## Checks", ""] + [f"- [{'x' if ok else ' '}] {name}" for name, ok in checks]
  (OUT / "reward_audit.md").write_text("\n".join(lines) + "\n")
  print("\n".join(lines))
  if not all(ok for _, ok in checks):
    raise SystemExit("reward audit: some checks FAILED")


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--terrain", action="store_true")
  OUT.mkdir(exist_ok=True)
  audit_terrain() if ap.parse_args().terrain else main()
