import os

# Bitwise-reproducible GPU rollouts (MJX scatter-adds are otherwise non-deterministic and contact
# dynamics amplify 1e-5 differences to centimetres within 10 steps).
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
