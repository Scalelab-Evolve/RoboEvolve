#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "${1-}" == run ]]; then
    shift
fi
exec "$repo_root/script/launch/roboevolve-python.sh" -m script.collect_data "$@"
