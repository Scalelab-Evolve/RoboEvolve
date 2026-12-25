#!/usr/bin/env bash
# Install LambdaSim alongside RoboEvolve without replacing Kit's USD or NumPy.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
python -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "LambdaSim requires Python 3.12")'

dest=$PWD/.cache/lambdasim
mkdir -p .cache
tmp=$(mktemp -d "$dest.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

sdk=(mt_lambdasim==1.0.0 ektro-lang==1.0.0 mt-alphacore-ektro==1.0.0
     mt-lambdarender-ektro==1.0.0 mujoco-ektro==3.10.0)
deps=(mujoco==3.10.0 'OpenEXR>=3.3,<4')
printf '%s\n' "${sdk[@]}" "${deps[@]}" > "$tmp/requirements.txt"
compiler=site/ektro/_src/vm/cpu_sdk/bin/clang++
if [[ -x $dest/$compiler ]] && cmp -s "$tmp/requirements.txt" "$dest/requirements.txt"; then
    exit 0
fi

# The Isaac environment supplies the other Python dependencies.
install=(python -m pip install --only-binary=:all: --no-deps --target "$tmp/site")
"${install[@]}" --index-url https://dl.mthreads.com/repo/api/pypi/pypi/simple/ "${sdk[@]}"
"${install[@]}" "${deps[@]}"
test -x "$tmp/$compiler"

# Replace the cache only after both installs have succeeded.
if [[ -e $dest ]]; then
    mv -T "$dest" "$tmp.previous"
fi
mv -T "$tmp" "$dest"
rm -rf -- "$tmp.previous"
