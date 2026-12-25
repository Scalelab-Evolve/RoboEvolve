#!/usr/bin/env bash
# Use the active interpreter unless a specific Conda environment was requested.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
if [[ -n "${ROBOEVOLVE_CONDA_ENV:-}" ]]; then
    set +u
    conda_root="${ROBOEVOLVE_CONDA_ROOT:-$(conda info --base)}"
    source "$conda_root/etc/profile.d/conda.sh"
    conda activate "$ROBOEVOLVE_CONDA_ENV"
    set -u
fi
python_bin="$(command -v python)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PLANNER_PYTHON="${PLANNER_PYTHON:-$python_bin}"
export PYTHONUNBUFFERED=1
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$PWD/.cache/torch_extensions}"
export MAX_JOBS="${MAX_JOBS:-4}"
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
prefix="$("$python_bin" -c 'import sys; print(sys.base_prefix)')"
for cuda_lib in "$prefix"/lib/python3.12/site-packages/nvidia/{cuda_nvrtc,cuda_runtime,nccl,cu13}/lib; do
    if [[ -d "$cuda_lib" ]]; then
        export LD_LIBRARY_PATH="$cuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
# Native SDK tests run without Kit, which normally provides the Vulkan 1.4 loader.
if [[ ":${PYTHONPATH}:" == *":$PWD/.cache/lambdasim/site:"* && -n ${ISAAC_PATH:-} ]]; then
    loader=("$ISAAC_PATH"/extscache/omni.gpu_foundation-*/bin/deps/libvulkan.so.1.4.*)
    if [[ -f ${loader[0]} ]]; then
        export LD_LIBRARY_PATH="${loader[0]%/*}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
fi
exec "$python_bin" "$@"
