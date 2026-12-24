#!/usr/bin/env bash
# Install the Python 3.12 LambdaSim SDK in a backend-specific cache.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
dest=$PWD/.cache/lambdasim
python=$(command -v python)
"$python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "LambdaSim requires Python 3.12")'
mkdir -p .cache
tmp=$(mktemp -d "$PWD/.cache/lambdasim.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
cat > "$tmp/revisions" <<'VERSIONS'
50fa09591dc38ca9f16c38c32b0759e3fa08f388 ro_LambdaSim
4a50ce4fc1ecede8a20bf3f7fd627abd58e0fb48 ro_ektro
9f49f18ad6a8dfc0fa436057eda6ca0abece3866 ro_mujoco-ektro
5417b114081dae80e34479b2cf929f8f85003f45 ro_alphacore-ektro
VERSIONS
compiler=site/ektro/_src/vm/cpu_sdk/bin/clang++
if [[ -x $dest/$compiler ]] && cmp -s "$tmp/revisions" "$dest/revisions"; then
    exit 0
fi
while read -r sha name; do
    repo="${ALPHACORE_REPOS:?Set ALPHACORE_REPOS to the SDK repository base URL or directory}/$name"
    if [[ ! -d $repo ]]; then
        git init -q --bare "$tmp/git"
        git -C "$tmp/git" remote add origin "$repo.git"
        git -C "$tmp/git" fetch --no-tags --depth=1 origin "$sha"
        repo=$tmp/git
    fi
    if [[ $name == ro_ektro ]]; then
        git -C "$repo" lfs fetch origin "$sha"
    fi
    mkdir -p "$tmp/deps/$name"
    git -C "$repo" archive "$sha" -- . ':(exclude)tests' ':(exclude)examples' ':(exclude)benchmarks' |
        tar -xf - -C "$tmp/deps/$name"
    rm -rf "$tmp/git"
done < "$tmp/revisions"
wheels=$tmp/deps/ro_ektro/wheels
(cd "$wheels" && sha256sum -c SHA256SUMS)
unzip -q "$wheels"/ektro_lang-*-cp312-*.whl -d "$tmp/site"
env -u PYTHONPATH "$python" -m pip install --no-deps --target "$tmp/mj310" mujoco==3.10.0
(cd "$tmp/site" && ln -s ../mj310/* ../deps/ro_LambdaSim/src/lambdasim ../deps/ro_alphacore-ektro/src/* ../deps/ro_mujoco-ektro/mujoco_ektro .)
test -x "$tmp/$compiler"
# Keep the active cache intact until the complete replacement is ready.
if [[ -e $dest ]]; then
    mv -T "$dest" "$tmp.previous"
fi
mv -T "$tmp" "$dest"
rm -rf -- "$tmp.previous"
