#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
checkout_dir="$(cd -- "$repo_dir/../.." && pwd)"
runtime_dir="$(cd -- "${GEOMANIP_RUNTIME:-$repo_dir/../runtime}" && pwd)"
export GEOMANIP_UPSTREAM="$(cd -- "${GEOMANIP_UPSTREAM:-$repo_dir/../..}" && pwd)"
export MUJOCO_PY_MUJOCO_PATH="$runtime_dir/mujoco210"
export LD_LIBRARY_PATH="$MUJOCO_PY_MUJOCO_PATH/bin:$runtime_dir/glew/usr/lib/x86_64-linux-gnu:/usr/lib/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$runtime_dir/venv/bin:$PATH"
export PYTHONPATH="$checkout_dir:$runtime_dir/replay/metaworld_experiment/metaworld2:$runtime_dir/local-wheels"
export CPATH="$runtime_dir/glew/usr/include${CPATH:+:$CPATH}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export IMAGEIO_FFMPEG_EXE="$(command -v ffmpeg)"
export NUMBA_CACHE_DIR="$runtime_dir/numba-cache"

exec "$runtime_dir/venv/bin/python" -u "$repo_dir/replay.py" "$@"
