"""Per-env domain randomisation of the mjx.Model, extending Playground rss2025 `go1/randomize.py`.

  floor friction U(0.3, 1.2); joint frictionloss x U(0.9, 1.1), armature x U(1.0, 1.05)
  torso CoM +-3 cm, link masses x U(0.9, 1.1), torso payload + U(-1, 1.5) kg; qpos0 jitter +-0.05 rad
  motor Kp, Kd x U(0.9, 1.1); optional joint damping U(lo, hi) N m s/rad (`dr_joint_damping`, off by default)
Per-episode effects (action latency, foot-pad calibration) live in the env's `info`.
"""

import jax
from mujoco import mjx

FIELDS = ("geom_friction", "body_ipos", "body_mass", "qpos0", "dof_frictionloss", "dof_armature",
          "actuator_gainprm", "actuator_biasprm")


def make_randomizer(floor_geom_id: int, torso_body_id: int, damping_range=None, link_mass_scale: bool = True):
  """link_mass_scale=False leaves body_mass alone: batched masses diverge to NaN under MuJoCo Warp.
  The env then applies the payload as a vertical torso force (`payload_kg`)."""
  fields = FIELDS + (("dof_damping",) if damping_range else ())

  def domain_randomize(model: mjx.Model, rng: jax.Array):

    @jax.vmap
    def rand(rng):
      k = jax.random.split(rng, 10 if damping_range else 9)  # 9 keeps the original DR streams
      geom_friction = model.geom_friction.at[floor_geom_id, 0].set(jax.random.uniform(k[0], minval=0.3, maxval=1.2))  # floor_geom_id: int or array (floor + box slabs)
      fl = model.dof_frictionloss[6:] * jax.random.uniform(k[1], (12,), minval=0.9, maxval=1.1)
      dof_frictionloss = model.dof_frictionloss.at[6:].set(fl)
      arm = model.dof_armature[6:] * jax.random.uniform(k[2], (12,), minval=1.0, maxval=1.05)
      dof_armature = model.dof_armature.at[6:].set(arm)
      body_ipos = model.body_ipos.at[torso_body_id].add(jax.random.uniform(k[3], (3,), minval=-0.03, maxval=0.03))
      scale = jax.random.uniform(k[4], (model.nbody,), minval=0.9, maxval=1.1)
      body_mass = model.body_mass * scale if link_mass_scale else model.body_mass
      if link_mass_scale:  # else: the payload is applied by the env as a torso force (config dr_link_mass=False)
        body_mass = body_mass.at[torso_body_id].add(jax.random.uniform(k[5], minval=-1.0, maxval=1.5))
      qpos0 = model.qpos0.at[7:].add(jax.random.uniform(k[6], (12,), minval=-0.05, maxval=0.05))
      kp_s = jax.random.uniform(k[7], minval=0.9, maxval=1.1)
      kd_s = jax.random.uniform(k[8], minval=0.9, maxval=1.1)
      gainprm = model.actuator_gainprm.at[:, 0].multiply(kp_s)
      biasprm = model.actuator_biasprm.at[:, 1].multiply(kp_s).at[:, 2].multiply(kd_s)
      out = (geom_friction, body_ipos, body_mass, qpos0, dof_frictionloss, dof_armature, gainprm, biasprm)
      if damping_range:
        dmp = jax.random.uniform(k[9], (12,), minval=damping_range[0], maxval=damping_range[1])
        out = out + (model.dof_damping.at[6:].set(dmp),)
      return out

    values = rand(rng)
    in_axes = jax.tree_util.tree_map(lambda x: None, model)
    in_axes = in_axes.tree_replace({f: 0 for f in fields})
    model = model.tree_replace(dict(zip(fields, values)))
    return model, in_axes

  return domain_randomize
