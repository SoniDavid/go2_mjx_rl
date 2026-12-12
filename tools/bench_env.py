"""Env throughput and GPU memory for the wrapped (DR + episode + autoreset) Go2 env.

  python tools/bench_env.py --num_envs 1024 4096 8192
Each size runs in a fresh subprocess so peak memory is measured per size.
"""

import argparse
import functools
import json
import os
import subprocess
import sys
import time


def run_one(n: int, steps: int, env_name: str, overrides: dict) -> dict:
  import jax
  import jax.numpy as jnp
  from mujoco_playground._src import wrapper

  from go2_mjx.envs import make_env, randomizer_for

  env = make_env(env_name, overrides=overrides or None)
  rf = functools.partial(randomizer_for(env), rng=jax.random.split(jax.random.PRNGKey(0), n))
  w = wrapper.wrap_for_brax_training(env, episode_length=1000, randomization_fn=rf)
  reset = jax.jit(w.reset)

  @jax.jit
  def unroll(s, k):
    def body(c, k):
      a = jax.random.uniform(k, (n, 12), minval=-1, maxval=1)
      c = w.step(c, a)
      return c, c.reward.mean()
    return jax.lax.scan(body, s, jax.random.split(k, steps))

  s = reset(jax.random.split(jax.random.PRNGKey(1), n))
  t0 = time.perf_counter()
  s, r = unroll(s, jax.random.PRNGKey(2))
  jax.block_until_ready(r)
  t_compile = time.perf_counter() - t0
  t0 = time.perf_counter()
  s, r = unroll(s, jax.random.PRNGKey(3))
  jax.block_until_ready(r)
  dt = time.perf_counter() - t0
  stats = jax.devices()[0].memory_stats() or {}
  return {"env": env_name, "overrides": overrides, "num_envs": n, "steps_per_s": n * steps / dt, "compile_s": t_compile,
          "peak_gb": stats.get("peak_bytes_in_use", 0) / 1e9,
          "deterministic": "deterministic_ops=true" in os.environ.get("XLA_FLAGS", "")}


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--num_envs", type=int, nargs="+", default=[1024, 4096, 8192])
  p.add_argument("--steps", type=int, default=100)
  p.add_argument("--env", default="Go2JoystickFlat")
  p.add_argument("--env_overrides", default="{}")
  p.add_argument("--child", type=int, default=None)
  a = p.parse_args()
  if a.child is not None:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    print(json.dumps(run_one(a.child, a.steps, a.env, json.loads(a.env_overrides))))
    sys.exit(0)
  for n in a.num_envs:
    out = subprocess.run([sys.executable, __file__, "--child", str(n), "--steps", str(a.steps), "--env", a.env,
                          "--env_overrides", a.env_overrides],
                         capture_output=True, text=True)
    line = out.stdout.strip().splitlines()[-1] if out.returncode == 0 else f"FAILED: {out.stderr.strip()[-400:]}"
    print(line, flush=True)
