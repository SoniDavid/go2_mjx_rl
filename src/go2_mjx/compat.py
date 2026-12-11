"""brax 0.14.2 calls `jax.device_put_replicated`, which jax 0.12 removed; this module restores it.
Import it before any brax training code."""

import jax
import jax.numpy as jnp
import numpy as np


def _device_put_replicated(x, devices):
  mesh = jax.sharding.Mesh(np.array(devices), ("d",))
  sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("d"))
  return jax.tree.map(lambda a: jax.device_put(jnp.stack([jnp.asarray(a)] * len(devices)), sharding), x)


if not hasattr(jax, "device_put_replicated"):
  jax.device_put_replicated = _device_put_replicated
