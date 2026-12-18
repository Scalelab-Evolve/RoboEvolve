"""Static camera mounts and observer commands owned by the Runtime thread."""
from __future__ import annotations

import math
from pathlib import Path
import threading

import torch

from roboevolve.scene.sensor.sensors.utils.composite import optical_rotation, tensor


def aperture_from_fov(fov_degrees, *, focal_length=24.):
    """Pinhole aperture for a field of view in degrees and a focal length in mm."""
    return 2*focal_length*math.tan(math.radians(fov_degrees)/2)


def look_at_offset(eye, target):
    """Static camera mount at ``eye`` viewing ``target``, both in the parent frame.

    Reuses Isaac Lab's look-at rule (the one behind ``Camera.set_world_poses_from_view``,
    +Z up) and returns it in the ``world`` offset convention: +X forward, +Z up.
    A view parallel to +Z keeps the SDK's deterministic roll.
    """
    from isaaclab.sensors import CameraCfg
    from isaaclab.utils.math import (convert_camera_frame_orientation_convention,
                                     create_rotation_matrix_from_view, quat_from_matrix)

    eye = torch.as_tensor(eye, dtype=torch.float64, device="cpu").reshape(1, 3)
    target = torch.as_tensor(target, dtype=torch.float64, device="cpu").reshape(1, 3)
    rotation = create_rotation_matrix_from_view(eye.float(), target.float(), up_axis="Z")
    if torch.isnan(rotation).any():
        raise ValueError("look_at_offset requires finite and distinct eye and target")
    quaternion = convert_camera_frame_orientation_convention(
        quat_from_matrix(rotation), origin="opengl", target="world")
    return CameraCfg.OffsetCfg(pos=tuple(eye[0].tolist()), rot=tuple(quaternion[0].tolist()),
                               convention="world")


class CameraControl:
    def __init__(self, world):
        self.world = world
        self.owner = threading.get_ident()
        self.targets = {}

    def execute(self, command):
        if threading.get_ident() != self.owner:
            raise RuntimeError("Camera commands must execute on the Runtime owner thread")
        # Reject user input before mutating native cameras; recoverable errors
        # return to the tool generator without terminating Runtime's command loop.
        try:
            sensor = self.world.sensor_manager[command.target]
            native = self.world.sensor_manager.camera(command.target)
            if native.cfg.update_period != 0:
                raise ValueError("Interactive observer cameras require update_period=0")
            envs = command.env_ids
            if any(i >= native.num_instances for i in envs):
                raise ValueError("Camera env_ids outside the camera batch")
            options = command.options
            allowed = {"set": {"eye", "target", "hfov"}, "info": set(),
                       "capture": {"directory", "fields"}}[command.operation]
            if options.keys() - allowed:
                raise ValueError(f"Unknown camera options: {sorted(options.keys()-allowed)}")
            self.world.sensor_manager.sample(names=(command.target,))
            data = native.data
            origins = tensor(self.world.scene.env_origins)
            ids = torch.tensor(envs, device=origins.device, dtype=torch.long)
            eyes = tensor(data.pos_w)[ids] - origins[ids]
            if command.target not in self.targets:
                forward = optical_rotation(tensor(data.quat_w_world))[..., 2]
                self.targets[command.target] = tensor(data.pos_w) - origins + forward
            targets = self.targets[command.target][ids]
            hfov = options.get("hfov")
            if hfov is not None:
                if isinstance(hfov, bool) or not isinstance(hfov, (int, float)) or not math.isfinite(hfov) or not 1 < hfov < 170:
                    raise ValueError("hfov must be a finite angle in (1,170) degrees")
                if set(envs) != set(range(native.num_instances)):
                    raise ValueError("hfov is shared by the camera batch; select all envs")
            if command.operation == "set":
                eyes = self._vectors(options.get("eye", eyes), eyes, "eye")
                targets = self._vectors(options.get("target", targets), targets, "target")
                direction = targets-eyes
                if (direction[:, :2].norm(dim=-1) < 1e-6).any():
                    raise ValueError("eye and target must define a nonvertical viewing direction")
            fields = tuple(options.get("fields", ("rgb",)))
            if command.operation == "capture":
                available = set(sensor.cfg.data_types)
                if not fields or any(field not in available for field in fields):
                    raise ValueError(f"Unknown/empty capture fields; available: {sorted(available)}")
                directory = Path(options["directory"]).expanduser().absolute()
        except (KeyError, ValueError, TypeError) as exc:
            return {"ok": False, "error": str(exc), "error_type": type(exc).__name__}

        if command.operation == "set":
            # Validate the complete configuration before either native setter.
            if hfov is not None:
                calibration = tensor(data.intrinsic_matrices)[ids].clone()
                focal = native.cfg.width/(2*math.tan(math.radians(hfov)/2))
                calibration[:, 0, 0] = calibration[:, 1, 1] = focal
                native.set_intrinsic_matrices(calibration, env_ids=envs)
            native.set_world_poses_from_view(eyes+origins[ids], targets+origins[ids], env_ids=envs)
            self.targets[command.target][ids] = targets

        if command.operation in {"set", "capture"}:
            self.world.render()  # Publish a new revision without a physics step.
            if sensor is not native:
                sensor.invalidate()
            self.world.sensor_manager.begin_frame(self.world.state)
            self.world.sensor_manager.sample(names=(command.target,), force=True)
        result = self._info(command.target, native, ids, origins)
        result.update(width=sensor.cfg.width, height=sensor.cfg.height,
                      available_fields=list(sensor.cfg.data_types))
        if command.operation == "capture":
            from PIL import Image
            directory.mkdir(parents=True, exist_ok=True)
            output = sensor.data.output
            result["files"] = []
            for field in fields:
                values = tensor(output[field])[ids].detach().cpu()
                for row, env in enumerate(envs):
                    value = values[row]
                    image = value.dtype == torch.uint8 and value.ndim == 3 and value.shape[-1] in (3, 4)
                    path = directory / f"env_{env}_{field}.{'png' if image else 'pt'}"
                    if image:
                        Image.fromarray(value.numpy()).save(path)
                    else:
                        torch.save(value.clone(), path)
                    result["files"].append({"env_id": env, "field": field, "path": str(path),
                                            "shape": list(value.shape), "dtype": str(value.dtype)})
        return {"ok": True, **result}

    @staticmethod
    def _vectors(value, reference, name):
        # This is explicit camera configuration, not implicit Observation coercion.
        value = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
        if value.shape == (3,):
            value = value.expand_as(reference)
        if value.shape != reference.shape or not torch.isfinite(value).all():
            raise ValueError(f"{name} requires finite XYZ or [selected_env,3]")
        return value

    def _info(self, name, native, ids, origins):
        data = native.data
        k = tensor(data.intrinsic_matrices)[ids]
        return {"camera": name, "env_ids": ids.tolist(),
                "eye": (tensor(data.pos_w)[ids]-origins[ids]).tolist(),
                "target": self.targets[name][ids].tolist(),
                "hfov": torch.rad2deg(2*torch.atan(native.cfg.width/(2*k[:, 0, 0]))).tolist(),
                "width": native.cfg.width, "height": native.cfg.height,
                "coordinate_frame": "env", "revision": self.world.revision,
                "physics_step": self.world.state.physics_step_count}


__all__ = ["CameraControl", "look_at_offset", "aperture_from_fov"]
