#!/usr/bin/env bash
set -euo pipefail

# Build a private planner environment without modifying the simulation
# environment.  Torch/Warp are inherited only when their ABI is compatible;
# cuRobo is the sole package installed into this venv.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAAC61_CONDA_SH="${ISAAC61_CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
ISAAC61_ENV="${ISAAC61_ENV:-roboevolve}"
source "$ISAAC61_CONDA_SH"
# Conda compiler activation hooks may reference unset variables.
set +u
conda activate "$ISAAC61_ENV"
set -u

python -m venv --system-site-packages "$ROOT/.venv"
PYTHON="$ROOT/.venv/bin/python"

# Do not install torch or warp here.  They must come from the validated
# simulation stack unless the user deliberately chooses a separate environment.
if [[ -n "${CUROBO_SOURCE:-}" ]]; then
  SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO="${CUROBO_VERSION:-0.9.0}" \
    "$PYTHON" -m pip install --no-deps --no-build-isolation "$CUROBO_SOURCE"
else
  "$PYTHON" -m pip install --no-deps 'nvidia-curobo==0.9.0'
fi

# Preserve independent PRM queries when another row has colliding endpoints.
PRM_PATCH="$ROOT/../../../../script/patches/curobo-prm-endpoint-isolation.patch"
CUROBO_SITE=$("$PYTHON" -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("curobo").origin).parent.parent)')
if ! git -C "$CUROBO_SITE" apply --reverse --check "$PRM_PATCH" 2>/dev/null; then
  git -C "$CUROBO_SITE" apply --check "$PRM_PATCH"
  git -C "$CUROBO_SITE" apply "$PRM_PATCH"
fi

# The planner loads robot YAML at runtime.  Install this small boundary
# dependency explicitly because stripped cuRobo wheels do not always declare it.
"$PYTHON" -m pip install 'PyYAML>=6.0'

# Install the planner package itself in editable mode.  Its source remains in
# the repository, while the venv owns the import metadata and optional deps.
"$PYTHON" -m pip install --no-deps --no-build-isolation -e "$ROOT"

# Match the inherited Torch CUDA runtime without replacing Torch or the driver.
CUDA_MAJOR=$("$PYTHON" -c 'import torch; print(torch.version.cuda.split(".")[0])')
"$PYTHON" -m pip install "cuda-core[cu${CUDA_MAJOR}]>=0.7"
PYTHONPATH="$(cd "$ROOT/../../../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON" - <<'PY'
import importlib.util
import sys
from pathlib import Path
import torch
import warp
import curobo
from curobo.batch_motion_planner import BatchMotionPlanner, MotionPlannerCfg
from curobo.types import GoalToolPose, JointState

assert curobo.__version__.split(".")[:2] == ["0", "9"], curobo.__version__
assert callable(MotionPlannerCfg.create)
assert callable(BatchMotionPlanner.plan_pose_waypoints)
assert callable(getattr(GoalToolPose, "from_poses", None))
assert callable(getattr(JointState, "from_position", None))
config_file = Path(curobo.__file__).resolve().parent / "content" / "configs" / "task" / "ik" / "lbfgs_ik.yml"
if not config_file.is_file():
    raise RuntimeError(
        f"cuRobo content files are missing ({config_file}); install the pinned source "
        "with CUROBO_SOURCE instead of a stripped wheel"
    )
print("CUROBO_V2_ENV_OK", sys.executable, "torch", torch.__version__, "warp", warp.__version__, "curobo", curobo.__version__)
PY
