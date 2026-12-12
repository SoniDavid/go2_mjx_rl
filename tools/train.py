"""Train a Go2 joystick policy with Brax PPO (adapted from Playground rss2025 learning/train_jax_ppo.py).

  python tools/train.py --seed 0 --tag base
  python tools/train.py --num_timesteps 5000000 --num_evals 5 --tag smoke

Writes logs/<env>/<YYYY-mm-dd_HH-MM-SS>_<tag>_s<seed>/ with:
  config.json (env + PPO), TensorBoard events, checkpoints/ (orbax), params.pkl (final),
  contract.yaml (obs slots, joint order, Kp/Kd, action scale, ctrl_dt, normaliser stats), progress.jsonl
"""

import argparse
import datetime
import functools
import json
import os
import socket
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax

import go2_mjx.compat  # noqa: F401  (brax 0.14.2 needs jax.device_put_replicated)
import numpy as np
from brax.io import model as brax_model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco_playground._src import wrapper
from tensorboardX import SummaryWriter

from go2_mjx import obs as O
from go2_mjx.envs import make_env, ppo_config, randomizer_for
from go2_mjx.envs.base import describe, groups_from_str

ROOT = Path(__file__).resolve().parents[1]
HEADLINE = ("eval/episode_reward", "eval/episode_reward/tracking_lin_vel", "eval/episode_reward/tracking_ang_vel",
            "eval/episode_lin_vel_err", "eval/episode_ang_vel_err", "eval/episode_reward/termination",
            "eval/avg_episode_length", "eval/episode_diverged")  # diverged: fraction of eval episodes ended by it


def normalizer_stats(params, key="state"):
  norm = params[0]
  pick = lambda x: np.asarray(x[key] if isinstance(x, dict) else x).tolist()
  return {"obs_key": key, "mean": pick(norm.mean), "std": pick(norm.std)}


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--env", default="Go2JoystickFlat")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--tag", default="base")
  p.add_argument("--actor_groups", default="proprio")
  p.add_argument("--num_timesteps", type=int, default=None)
  p.add_argument("--num_evals", type=int, default=None)
  p.add_argument("--num_envs", type=int, default=None)
  p.add_argument("--init_from", default=None,
                 help="run dir whose params.pkl (normaliser, policy, value) warm-starts this run, e.g. a flat policy")
  p.add_argument("--reward_set", default=None, help="rough task reward set (envs/rough.py REWARD_SETS), e.g. anymal")
  p.add_argument("--env_overrides", default="{}", help="JSON dict of flattened env config overrides")
  p.add_argument("--recipe", default=None, help="envs/rough.py RECIPES name (sets env overrides, reward set, actor groups)")
  p.add_argument("--ppo_overrides", default="{}", help='JSON dict of PPO settings, e.g. {"discounting": 0.99}')
  p.add_argument("--logdir", default=str(ROOT / "logs"))
  a = p.parse_args()

  recipe = {}
  if a.recipe:
    from go2_mjx.envs.rough import RECIPE_ACTOR_GROUPS, RECIPE_REWARD_SET, RECIPES
    recipe = RECIPES[a.recipe]
    a.reward_set = a.reward_set or RECIPE_REWARD_SET[a.recipe]
    if a.actor_groups == "proprio":
      a.actor_groups = RECIPE_ACTOR_GROUPS[a.recipe]
  reward_overrides = {}
  if a.reward_set:
    from go2_mjx.envs.rough import REWARD_SETS
    reward_overrides = REWARD_SETS[a.reward_set]
  overrides = {"actor_groups": a.actor_groups, **reward_overrides, **recipe, **json.loads(a.env_overrides)}
  env = make_env(a.env, overrides=overrides)
  eval_env = make_env(a.env, overrides=overrides)
  cfg = ppo_config(a.env)
  for k in ("num_timesteps", "num_evals", "num_envs"):
    if getattr(a, k) is not None:
      cfg[k] = getattr(a, k)
  for k, v in json.loads(a.ppo_overrides).items():
    assert k in cfg, f"unknown PPO setting {k}"
    cfg[k] = v

  stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  run = Path(a.logdir) / a.env / f"{stamp}_{a.tag}_s{a.seed}"
  (run / "checkpoints").mkdir(parents=True)
  (run / "config.json").write_text(json.dumps({
      "env": a.env, "seed": a.seed, "tag": a.tag, "init_from": a.init_from, "recipe": a.recipe, "reward_set": a.reward_set or "go1", "host": socket.gethostname(),
      "device": str(jax.devices()[0].device_kind), "env_config": env.config.to_dict(), "ppo": cfg.to_dict(),
      "static": describe(env)}, indent=2, default=str))
  groups = groups_from_str(a.actor_groups)
  hist = int(env.config.get("history", 0))
  O.export_contract(env.terms, groups, run / "contract.yaml", extra=describe(env), history=hist)
  print(f"run dir: {run}", flush=True)

  writer = SummaryWriter(str(run))
  t0 = time.monotonic()
  times = [t0]

  per_step = (*getattr(env, "extra_metric_names", ()), "reward_clipped", "overspeed_frac", "overspeed_trip", "dq_calf_peak")  # brax sums per episode -> per-step means

  def train_progress(step, metrics):
    """Training-episode metrics (brax `log_training_metrics`): the curriculum level lives here, not in eval."""
    n = max(float(metrics.get("episode/length", 1.0)), 1.0)
    metrics = {k: float(v) / n if k.removeprefix("episode/") in per_step else float(v) for k, v in metrics.items()}
    for k, v in metrics.items():
      writer.add_scalar(k, v, step)
    writer.flush()
    keep = ("episode/sps", "episode/sum_reward", "episode/length", *(f"episode/{m}" for m in per_step),
            *(f"episode/{m}" for m in getattr(env, "episode_metric_names", ())))  # episode sums (0/1 events)
    row = {"step": int(step), "wall_s": round(time.monotonic() - t0, 1), **{k: metrics[k] for k in keep if k in metrics}}
    with open(run / "train_progress.jsonl", "a") as f:
      f.write(json.dumps(row) + "\n")
    print("train " + " ".join(f"{k.removeprefix('episode/')}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                              for k, v in row.items()), flush=True)

  def progress(step, metrics):
    if any(k.startswith("episode/") for k in metrics):
      return train_progress(step, metrics)
    times.append(time.monotonic())
    for k, v in metrics.items():
      writer.add_scalar(k, float(v), step)
    writer.flush()
    row = {"step": int(step), "wall_s": round(times[-1] - t0, 1),
           **{k: float(metrics[k]) for k in HEADLINE if k in metrics}}
    n = max(row.get("eval/avg_episode_length", 1.0), 1.0)  # episode sums -> per-step means
    for k in ("eval/episode_lin_vel_err", "eval/episode_ang_vel_err"):
      if k in row:
        row[k] = row[k] / n
    with open(run / "progress.jsonl", "a") as f:
      f.write(json.dumps(row) + "\n")
    print(" ".join(f"{k.removeprefix('eval/')}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                   for k, v in row.items()), flush=True)

  params = dict(cfg)
  nf = params.pop("network_factory")
  num_eval_envs = params.pop("num_eval_envs")
  network_factory = functools.partial(ppo_networks.make_ppo_networks, **nf)

  make_inference_fn, final_params, _ = ppo.train(
      environment=env,
      eval_env=eval_env,
      wrap_env_fn=wrapper.wrap_for_brax_training,
      randomization_fn=randomizer_for(env),
      network_factory=network_factory,
      num_eval_envs=num_eval_envs,
      seed=a.seed,
      save_checkpoint_path=str(run / "checkpoints"),
      progress_fn=progress,
      restore_params=brax_model.load_params(str(Path(a.init_from) / "params.pkl")) if a.init_from else None,
      log_training_metrics=True,
      training_metrics_steps=max(cfg.num_timesteps // 40, 1_000_000),
      **params,
  )
  brax_model.save_params(str(run / "params.pkl"), final_params)
  O.export_contract(env.terms, groups, run / "contract.yaml",
                    extra={**describe(env), "normalizer": normalizer_stats(final_params),
                           "network": {"policy_hidden": list(nf["policy_hidden_layer_sizes"]),
                                       "activation": "swish", "output": "tanh(mean) of Normal-Tanh head"}},
                    history=hist)
  print(f"done in {(time.monotonic() - t0) / 60:.1f} min -> {run}", flush=True)


if __name__ == "__main__":
  main()
