"""User-local caches for generated LambdaSim assets and planner configurations."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def cache_root() -> Path:
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return root / "roboevolve" / "lambdasim"


def write_cached(path: Path, content: str) -> Path:
    """Publish a complete file even when several workers generate it together."""
    data = content.encode("utf-8")
    if path.is_file() and path.read_bytes() == data:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    staging = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
    return path
