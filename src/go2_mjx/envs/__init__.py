"""Go2 MJX environments and their Brax PPO settings."""

from ml_collections import config_dict

from .joystick import Joystick, default_config
from .randomize import make_randomizer
from .rough import RoughJoystick, rough_config
from .. import subterrains as ST

# env name -> (class, default task/scene, default config)
ENVS = {
    "Go2JoystickFlat": (Joystick, "flat", default_config),
    "Go2JoystickRough": (RoughJoystick, "train", rough_config),  # curriculum grid, ANYmal extended set
}
EVAL_SCENES = ("eval_rough", "eval_extended", "eval_heldout", "eval_curbs", "eval_curbs_fine", "eval_stairs", "eval_stairs10",
               # building stairs and the ascent / descent courses
               "eval_stairs_real", *(f"eval_{k}" for k in ST.ASC_COURSES))


def make_env(name: str = "Go2JoystickFlat", config: config_dict.ConfigDict | None = None, overrides: dict | None = None,
             task: str | None = None):
  """`task` overrides the scene, e.g. make_env("Go2JoystickRough", task="eval_heldout") for evaluation."""
  cls, default_task, cfg_fn = ENVS[name]
  return cls(task or default_task, config or cfg_fn(), overrides)


def randomizer_for(env: Joystick):
  dr = env.config.get("dr_joint_damping", None)
  on = dr is not None and float(dr[1]) > 0
  ids = env.terrain_geom_ids if len(env.terrain_geom_ids) > 1 else env.floor_geom_id  # old runs: unchanged int
  return make_randomizer(ids, env.torso_body_id, tuple(dr) if on else None,
                         link_mass_scale=bool(env.config.get("dr_link_mass", True)))


def ppo_config(name: str = "Go2JoystickFlat") -> config_dict.ConfigDict:
  """Playground rss2025 Go1 joystick PPO settings (locomotion_params.py); num_envs sized for 8 GB.
  Rough: same, longer (curriculum needs more steps; sized from tools/bench_env.py)."""
  cfg = config_dict.create(
      num_timesteps=200_000_000,
      num_evals=10,
      reward_scaling=1.0,
      episode_length=ENVS[name][2]().episode_length,
      normalize_observations=True,
      action_repeat=1,
      unroll_length=20,
      num_minibatches=32,
      num_updates_per_batch=4,
      discounting=0.97,
      learning_rate=3e-4,
      entropy_cost=1e-2,
      num_envs=4096,
      batch_size=256,
      max_grad_norm=1.0,
      clipping_epsilon=0.3,
      num_resets_per_eval=10,
      num_eval_envs=128,
      network_factory=config_dict.create(
          policy_hidden_layer_sizes=(512, 256, 128),
          value_hidden_layer_sizes=(512, 256, 128),
          policy_obs_key="state",
          value_obs_key="privileged_state",
      ),
  )
  if name == "Go2JoystickRough":
    cfg.num_timesteps = 400_000_000
    cfg.num_evals = 20
  return cfg
