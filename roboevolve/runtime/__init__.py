"""Runtime control plane; native scene types load only after the app starts."""
from importlib import import_module
import sys
from roboevolve.scene.world_cfg import WorldCfg

_EXPORTS = {
    'runtime': ('Runtime', 'RuntimeMode', 'RuntimeCancelled', 'CommandClient', 'EnvAddress',
                'IsaacSimInstance', 'LaunchContextFactory', 'ObservationPacket'),
    'runtime_manager': ('RuntimeCfg', 'RuntimeManagerCfg', 'RuntimeManager', 'WorldRun', 'SessionBinding', 'WorldRegistry', 'WorldRegistration', 'WorldSelection',
                        'WorldBatchResult', 'WorldView'),
    'service_manager': ('ServiceCfg', 'ServiceClient', 'ServiceManager', 'ServiceManagerCfg'),
}
_NATIVE_EXPORTS = ('BaseScene', 'EvolveSceneCfg', 'EnvBuilder', 'IsaacLabSceneCfgFactory',
                   'NativeWorldCfg', 'WorldFrame', 'WorldState')
_active_scene_module = None


def __getattr__(name):
    if name == 'ProcessRuntimeManager':
        value = import_module('roboevolve.runtime.process_manager').ProcessRuntimeManager
        globals()[name] = value
        return value
    for module, names in _EXPORTS.items():
        if name in names:
            module_name = 'roboevolve.runtime.runtime.runtime_manager' if module == 'runtime_manager' else (
                'roboevolve.runtime.runtime.world_registry' if name.startswith('World') else (
                    'roboevolve.runtime.service.service_manager' if module == 'service_manager' else f'{__name__}.{module}'))
            value = getattr(import_module(module_name), name)
            globals()[name] = value
            return value
    raise AttributeError(f'{name!r} is unavailable; call load_native_types() after starting the application for scene types')


def load_native_types(*, app=None, scene_module=None):
    """Publish scene types bound to the active Kit application."""
    global _active_scene_module
    if app is None:
        try:
            from omni.kit.app import get_app
            app = get_app()
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError('Isaac Sim must be running before loading native types.') from exc
    if app is None or not app.is_running():
        raise RuntimeError('Isaac Sim must be running before loading native types.')
    scene_module = scene_module or 'roboevolve.scene.scene'
    module = import_module(scene_module)
    _active_scene_module = module
    for name in _NATIVE_EXPORTS:
        globals()[name] = getattr(module, name)
    runtime = sys.modules.get(f'{__name__}.runtime')
    if runtime is not None:
        for name in ('BaseScene', 'EnvBuilder', 'WorldCfg', 'WorldState'):
            setattr(runtime, name, getattr(module, name))
    return module


def materialize_world_cfg(source):
    """Materialize a declarative WorldCfg using the active scene backend."""
    module = _active_scene_module if _active_scene_module is not None else import_module('roboevolve.scene.scene')
    return module.materialize_world_cfg(source)


__all__ = [name for names in _EXPORTS.values() for name in names] + [
    'WorldCfg', 'load_native_types', 'materialize_world_cfg', 'ProcessRuntimeManager',
]
