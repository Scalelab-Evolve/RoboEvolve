"""Scope MuJoCo-Warp 3.11/3.12's user-SDF hook to this backend's collision calls.

Upstream exposes the hook as Python module globals resolved by Warp at compile
time. Loading its SDF implementation under our own module name gives the thread
kernels a separate Warp module/cache. Only the few Python dispatch functions
leading to that module are rebound; SDK modules and files remain untouched.
"""
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from inspect import unwrap
import sys
from types import FunctionType, SimpleNamespace


def _bind(function, namespace):
    original = unwrap(function)
    bound = FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)
    bound.__kwdefaults__ = original.__kwdefaults__
    return bound


@lru_cache(maxsize=1)
def thread_runtime(runtime):
    from mujoco_warp._src import collision_driver, collision_sdf, forward
    from .kernels import _get_thread_sdf

    if tuple(str(runtime.__version__).split(".")[:2]) not in (("3", "11"), ("3", "12")):
        raise RuntimeError("Isolated thread collisions require MuJoCo-Warp 3.11.x or 3.12.x")
    name = __package__ + "._thread_collision"
    spec = spec_from_file_location(name, collision_sdf.__file__)
    module = module_from_spec(spec)
    # Warp resolves the module name while decorators run; this is our namespace only.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        module.user_sdf, module.user_sdf_grad = _get_thread_sdf()
    except BaseException:
        sys.modules.pop(name, None)
        raise

    collision_globals = dict(vars(collision_driver), sdf_narrowphase=module.sdf_narrowphase)
    collision_globals["_narrowphase"] = _bind(collision_driver._narrowphase, collision_globals)
    collision = _bind(collision_driver.collision, collision_globals)
    forward_globals = dict(vars(forward), collision_driver=SimpleNamespace(collision=collision))
    for key in ("fwd_position", "forward", "step"):
        forward_globals[key] = _bind(getattr(forward, key), forward_globals)
    return SimpleNamespace(**(vars(runtime) | {key: forward_globals[key] for key in ("fwd_position", "forward", "step")}))
