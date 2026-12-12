"""Entry point: python deploy/run_policy.py <run>/exported --sim | --robot --iface <if>   (see go2_deploy/runtime.py)"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from go2_deploy.runtime import main  # noqa: E402

if __name__ == "__main__":
  main()
