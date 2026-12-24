"""Optional Ray transport. Only the renderer host opens its memfd and child pipe."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from .process import Engine


class RenderWorker:
    """One GPU reservation and private, writable stage per resident renderer."""

    def __init__(self, scene, layout, cameras, batches, quality, bounces, fixed, surfaces, local, bindings,
                 path_splitting=True):
        self.directory = TemporaryDirectory(prefix="ovrtx-ray-")
        path = Path(self.directory.name) / "scene.usdc"
        path.write_bytes(scene)
        cfg = SimpleNamespace(quality=quality, extra_transmission_bounces=bounces, cuda_ipc=False,
                              path_splitting=path_splitting)
        geometry = SimpleNamespace(fixed=fixed, surfaces=surfaces, local=local, bindings=bindings)
        self.engine = Engine(str(path), layout, cameras, batches, cfg, geometry)

    def location(self):
        import os

        import ray

        return ray.util.get_node_ip_address(), os.environ["CUDA_VISIBLE_DEVICES"], self.engine.proc.pid

    def render(self, packet, rgb_only):
        start = perf_counter()
        self.engine.send_frame(packet, rgb_only=rgb_only)
        ordinal = self.engine.receive()
        images = self.engine.images
        if rgb_only:
            images = [{"rgb": image["rgb"]} for image in images]
        # A synchronous Ray actor serializes these buffers before accepting
        # another request. The child never writes them until the next send.
        return ordinal, images, (perf_counter() - start) * 1000

    def close(self):
        self.engine.close()
        self.directory.cleanup()


class RayEngine:
    """Single outstanding request, matching the local Engine's borrowed tile lifetime."""

    def __init__(self, actor, layout, cameras, batches):
        self.actor = actor
        self.key = (layout, cameras)
        self.product_count = len(batches)
        self.completed = 0
        self.ref = self.images = None

    def send_frame(self, packet, *, rgb_only):
        if self.ref is not None:
            raise RuntimeError("Previous Ray frame has not been consumed")
        self.ref = self.actor.render.remote(packet, rgb_only)

    def receive(self):
        import ray

        ref, self.ref = self.ref, None
        ordinal, images, self.render_ms = ray.get(ref, timeout=600)
        # Expose the same writable arrays as the local shared-memory path.
        self.images = [{k: v.copy() for k, v in image.items()} for image in images]
        return ordinal

    def close(self):
        import ray

        if self.actor is not None:
            actor, self.actor = self.actor, None
            self.ref = self.images = None
            try:
                ray.get(actor.close.remote(), timeout=20)
            except (ray.exceptions.RayError, TimeoutError):
                # Also reap a dead, queued or unresponsive worker on startup failure.
                pass
            finally:
                ray.kill(actor, no_restart=True)


def launch_engines(nodes, scene, layout, cameras, batches, cfg, geometry, *, shards=None):
    import ray

    if not ray.is_initialized():
        raise RuntimeError("OVRTX worker_nodes requires a connected Ray cluster")
    capacity = {n["NodeManagerAddress"]: n["Resources"].get("GPU", 0)
                for n in ray.nodes() if n["Alive"]}
    for node, count in Counter(nodes).items():
        if capacity.get(node, 0) < count:
            raise ValueError(f"Cannot reserve {count} OVRTX GPUs on Ray node {node!r}")
    # One immutable object per layout, cached once on each destination node.
    if shards is None:
        stage = ray.put(Path(scene).read_bytes())
        bindings = ray.put(geometry.bindings)
    worker = ray.remote(num_gpus=1, num_cpus=1, max_restarts=0, max_task_retries=0)(RenderWorker)
    engines = []
    try:
        for node in nodes:
            if shards is not None:
                scene, layout, cameras, batches, geometry = next(shards)
                stage = ray.put(Path(scene).read_bytes())
                bindings = ray.put(geometry.bindings)
            actor = worker.options(resources={f"node:{node}": 0.001}).remote(
                stage, layout, cameras, batches, cfg.quality,
                getattr(cfg, "extra_transmission_bounces", 0), tuple(geometry.fixed), tuple(geometry.surfaces),
                tuple(geometry.local), bindings, getattr(cfg, "path_splitting", True),
            )
            engines.append(RayEngine(actor, layout, cameras, batches))
        locations = ray.get([engine.actor.location.remote() for engine in engines], timeout=120)
        for engine, location in zip(engines, locations, strict=True):
            engine.location = location
        return engines
    except BaseException:
        for engine in engines:
            engine.close()
        raise
