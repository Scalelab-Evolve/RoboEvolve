"""Session observer-camera tools. Native camera access remains in Runtime."""
from pathlib import Path
from uuid import uuid4

from roboevolve.interface import CameraRequest
from roboevolve.plugin.plugin_manager import ExecutionSpec, FunctionTool, ToolSpec
from plugin.common.batch import selected_env_ids


def resolve_config(cfg):
    from roboevolve.utils.config import plugin_config
    return plugin_config(cfg, defaults={"camera_name": "agent_camera", "output_dir": "RoboEvolve_data/debug/agent_session/captures"})


def register(manager, cfg=None, **options):
    from roboevolve.utils.config import plugin_config
    cfg = plugin_config(cfg, options, defaults={"camera_name": "agent_camera",
        "output_dir": "RoboEvolve_data/debug/agent_session/captures"})
    if set(cfg) - {"camera_name", "output_dir"}:
        raise TypeError("Unknown camera registration configuration")
    camera_name, output_dir = cfg.camera_name, cfg.output_dir
    root = str(Path(output_dir).expanduser().absolute())
    definitions = {
        "set": ("Set env-local eye/target (XYZ or [N,3]) and/or shared horizontal FOV in degrees. No physics step.",
                {"eye": "optional XYZ or [N,3]", "target": "optional XYZ or [N,3]",
                 "hfov": "optional float (1,170); requires all envs"}),
        "info": ("Get camera pose, target, FOV, dimensions and physics step.",
                 {"camera_name": "optional existing scene camera; defaults to configured camera"}),
        "capture": ("Render and save PNG images / Tensor .pt snapshots without stepping physics.",
                    {"fields": "optional list of channels; default ['rgb']",
                     "camera_name": "optional existing scene camera; defaults to configured camera"}),
    }
    for operation, (description, parameters) in definitions.items():
        def invoke(observation, args, operation=operation, parameters=parameters):
            values = dict(args)
            env_ids = selected_env_ids(values)
            values.pop("env_ids")
            if values.keys()-parameters.keys():
                raise TypeError(f"Unknown camera.{operation} parameters: {sorted(values.keys()-parameters.keys())}")
            selected_camera = values.pop("camera_name", camera_name)
            if not isinstance(selected_camera, str) or not selected_camera.strip():
                raise ValueError("camera_name must name an existing scene camera")
            if operation == "capture":
                values["directory"] = str(Path(root)/uuid4().hex)
            observation = yield CameraRequest(selected_camera, operation, values, env_ids=env_ids)
            result = observation.metadata["camera_result"]
            if not result["ok"]:
                raise ValueError(result["error"])
            return result
        manager.register(FunctionTool(ToolSpec(f"camera.{operation}", description, parameters,
                         category="camera", execution=ExecutionSpec(access="observe")), invoke))

    def orbit(observation, args):
        import math
        import torch
        env_ids = selected_env_ids(args)
        values = {key: value for key, value in args.items() if key != "env_ids"}
        if values.keys() - {"yaw", "pitch", "distance"}:
            raise TypeError("camera.orbit accepts yaw, pitch, and distance")
        yaw, pitch, distance = values.get("yaw", 0.), values.get("pitch", 0.), values.get("distance")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (yaw, pitch)):
            raise ValueError("yaw/pitch must be finite degrees")
        if distance is not None and (not math.isfinite(distance) or distance <= 0):
            raise ValueError("distance must be positive")
        observation = yield CameraRequest(camera_name, "info", {}, env_ids=env_ids)
        current = observation.metadata["camera_result"]
        if not current["ok"]:
            raise ValueError(current["error"])
        eye, target = torch.tensor(current["eye"]), torch.tensor(current["target"])
        delta = eye - target
        radius = delta.norm(dim=-1) if distance is None else torch.full((len(delta),), float(distance))
        azimuth = torch.atan2(delta[:, 1], delta[:, 0]) + math.radians(yaw)
        elevation = (torch.atan2(delta[:, 2], delta[:, :2].norm(dim=-1)) + math.radians(pitch)).clamp(
            -math.radians(85), math.radians(85))
        offsets = torch.stack((radius*elevation.cos()*azimuth.cos(), radius*elevation.cos()*azimuth.sin(),
                               radius*elevation.sin()), -1)
        observation = yield CameraRequest(camera_name, "set", dict(eye=(target+offsets).tolist(),
                                                                  target=target.tolist()), env_ids=env_ids)
        result = observation.metadata["camera_result"]
        if not result["ok"]:
            raise ValueError(result["error"])
        return result

    manager.register(FunctionTool(ToolSpec("camera.orbit", "Orbit the current target without stepping physics.",
        {"yaw": "azimuth increment in degrees", "pitch": "elevation increment in degrees",
         "distance": "optional positive radius in meters"}, category="camera",
        execution=ExecutionSpec(access="observe")), orbit))
