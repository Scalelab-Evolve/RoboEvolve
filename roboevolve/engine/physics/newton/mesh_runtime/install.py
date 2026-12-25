"""Build the per-world mesh runtime from the pinned AutoBio packages and Isaac Lab."""
import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
from importlib.metadata import distributions
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[4]
PATCHES = ("solver.patch", "views.patch", "isaac-views.patch")


def prepare(stage, packages, source):
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    for path in packages.iterdir():
        if path.is_dir() and path.name.startswith(("newton", "mujoco")):
            shutil.copytree(path, stage / path.name, ignore=ignore)
    shutil.copytree(source, stage / "isaaclab_newton", ignore=ignore)

    # Some Isaac Lab revisions already opt into partial articulation layouts.
    views = [source / f"assets/{name}/{name}.py" for name in ("rigid_object", "articulation")]
    patches = PATCHES[:2] if all("allow_partial_layouts=True" in p.read_text() for p in views) else PATCHES
    for name in patches:
        cmd = ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(HERE / name)]
        subprocess.run(cmd, cwd=stage, check=True)


def install(packages, sdk):
    versions = {d.name.lower().replace("_", "-"): d.version for d in distributions(path=[str(packages)])}
    expected = {"newton": "1.6.1", "mujoco": "3.12.0", "mujoco-warp": "3.12.0"}
    if any(versions.get(name) != version for name, version in expected.items()):
        raise ValueError(f"Expected {expected} in {packages}")

    cache = PROJECT / ".cache/newton-mjwarp-mesh"
    cache.mkdir(parents=True, exist_ok=True)
    source = sdk / "source/isaaclab_newton/isaaclab_newton"
    digest = hashlib.sha256(f"{packages}\n{source}".encode())
    for path in [Path(__file__), *(HERE / name for name in PATCHES), *sorted(source.rglob("*.py"))]:
        digest.update(path.read_bytes())
    target = cache / digest.hexdigest()[:16]

    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        root = Path(tmp)
        if not target.exists():
            stage = root / "packages"
            prepare(stage, packages, source)
            stage.rename(target)
        link = root / "current"
        link.symlink_to(target)
        link.replace(cache / "current")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, default=PROJECT / ".cache/mujoco-autobio/packages")
    parser.add_argument("--isaaclab", type=Path, default=os.environ.get("ISAACLAB_ROOT", PROJECT.parent / "IsaacLab"))
    args = parser.parse_args()
    install(args.packages.resolve(strict=True), args.isaaclab.resolve(strict=True))
