"""LambdaSim physics backend and scene integration for RoboEvolve."""
from .ektro_utils import (
    default_device,
    ektro_to_torch,
    matrix_to_pose_xyzw,
    normalize_device,
    pose_xyzw_to_matrix,
    synchronize_device,
    torch_to_ektro,
)
from .backend import LambdaSimPhysics
from .scene_data import LambdaSimSceneData
from .usd_stage import ensure_zup_meter_usd

_LAZY_EXPORTS = {
    "BaseScene": (".world", "LambdaSimWorld"),
    "EnvBuilder": (".builder", "LambdaSimEnvBuilder"),
    "EvolveSceneCfg": (".config", "LambdaSimSceneCfg"),
    "IsaacLabSceneCfgFactory": (".world", "IsaacLabSceneCfgFactory"),
    "LambdaSimEnvBuilder": (".builder", "LambdaSimEnvBuilder"),
    "LambdaSimSceneCfg": (".config", "LambdaSimSceneCfg"),
    "LambdaSimSimCfg": (".config", "LambdaSimSimCfg"),
    "LambdaSimWorld": (".world", "LambdaSimWorld"),
    "LambdaSimWorldCfg": (".config", "LambdaSimWorldCfg"),
    "NativeWorldCfg": (".config", "LambdaSimWorldCfg"),
    "NeutralCameraSpec": (".robot_loader", "NeutralCameraSpec"),
    "ProceduralTableSpec": (".builder", "ProceduralTableSpec"),
    "WorldCfg": (".config", "LambdaSimWorldCfg"),
    "WorldFrame": (".config", "WorldFrame"),
    "WorldState": (".config", "WorldState"),
    "ensure_procedural_table_asset": (".builder", "ensure_procedural_table_asset"),
    "load_robot_cfg_from_yaml": (".robot_loader", "load_robot_cfg_from_yaml"),
    "materialize_world_cfg": (".config", "materialize_world_cfg"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module_name, attr_name = target
    return getattr(import_module(module_name, __name__), attr_name)


__all__ = [
    "LambdaSimPhysics",
    "LambdaSimSceneData",
    "default_device",
    "ensure_zup_meter_usd",
    "ektro_to_torch",
    "matrix_to_pose_xyzw",
    "normalize_device",
    "pose_xyzw_to_matrix",
    "synchronize_device",
    "torch_to_ektro",
    *_LAZY_EXPORTS.keys(),
]
