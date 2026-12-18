"""Opt-in local dependency bootstrap for Alphacore debug processes only."""
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

EKTRO_SHA256 = 'f9741a704793f1553e4ea1efa0d6bbaeb378936c6aae8a68e363912b727a014d'


def configure_dependencies(package_dirs=(), *, rigid=True):
    """Use explicit overrides, otherwise unpack the checked local cp312 wheel.

    Nothing is installed into the Python environment. Call before importing
    Ektro/LambdaSim; each backend's ordinary imports remain SDK-free.
    """
    root = Path(__file__).resolve().parent
    paths = [Path(p).expanduser().resolve() for p in package_dirs]
    if any(not p.is_dir() for p in paths):
        raise FileNotFoundError(f'Invalid Alphacore package directories: {paths}')
    if not paths:
        if sys.version_info[:2] != (3, 12):
            raise RuntimeError('The checked Alphacore wheel requires Python 3.12; use .vscode/isaac61-python.sh')
        wheel = root/'third_party/ro_ektro/ektro_cuda-0.1.0-cp312-cp312-linux_x86_64.whl'
        if not wheel.is_file():
            raise FileNotFoundError(f'Missing {wheel}; see physics/alphacore/DEPENDENCIES.md')
        with wheel.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != EKTRO_SHA256:
            raise ValueError('Ektro wheel differs from the checked dependency; supply --package-dir explicitly')
        cache = root/'third_party/_site'/digest
        if not (cache/'ektro/__init__.py').is_file():
            cache.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=cache.parent, prefix='extract-') as temporary:
                target = Path(temporary)/'package'
                target.mkdir()
                with ZipFile(wheel) as archive:
                    for member in archive.namelist():
                        if not (target/member).resolve().is_relative_to(target.resolve()):
                            raise ValueError(f'Unsafe wheel path: {member}')
                    archive.extractall(target)
                try:
                    target.rename(cache)
                except OSError:
                    if not (cache/'ektro/__init__.py').is_file():
                        raise
        paths.append(cache)
    paths.append(root/'third_party/ro_alphacore-ektro/src')
    if rigid:
        source = root.parents[1]/'renderer/lambdasim/third_party/ro_LambdaSim_ektro/src'
        if not (source/'lambdasim/solvers/solver_mujoco.py').is_file():
            raise FileNotFoundError('Rigid Alphacore needs ro_LambdaSim/add_ektro; see DEPENDENCIES.md')
        paths.append(source)
    for path in reversed(paths):
        sys.path.insert(0, str(path))
    return tuple(paths)
