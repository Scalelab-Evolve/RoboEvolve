"""Debug plugin USD renderer, invoked on the native owner thread."""
def world_poses(command, env_origins):
    """Convert only at the visualization boundary without mutating tool values."""
    import torch
    indices = torch.tensor(command.frame_env_ids, dtype=torch.long, device=env_origins.device)
    origins = env_origins.index_select(0, indices).to(command.poses)
    poses = command.poses.clone()
    poses[:, :3] += origins
    return poses


def clear_frames():
    """Remove the World-wide debug layer on the native owner thread."""
    import omni.usd
    omni.usd.get_context().get_stage().RemovePrim("/World/DebugFrames")


def draw_frames(command, env_origins):
    import omni.usd
    from pxr import Gf, UsdGeom
    from roboevolve.utils.pose import Pose
    stage = omni.usd.get_context().get_stage()
    clear_frames()
    for row, label in zip(world_poses(command, env_origins), command.labels):
        pose = Pose(row)
        origin, rotation = pose.p[0].detach().cpu(), pose.R[0].detach().cpu()
        for index, (axis, color) in enumerate(zip("XYZ", ((1, 0, 0), (0, 1, 0), (0, 0, 1)))):
            curve = UsdGeom.BasisCurves.Define(stage, f"/World/DebugFrames/{label}/{axis}")
            curve.CreateTypeAttr("linear")
            curve.CreateCurveVertexCountsAttr([2])
            end = origin + rotation[:, index] * command.size
            curve.CreatePointsAttr([Gf.Vec3f(*origin.tolist()), Gf.Vec3f(*end.tolist())])
            curve.CreateWidthsAttr([.006])
            curve.SetWidthsInterpolation("constant")
            curve.CreateDisplayColorAttr([Gf.Vec3f(*color)])


class FrameRenderer:
    """Session-owned renderer; reset cleanup runs on the native owner thread."""

    def __init__(self, on_state):
        self.on_state = on_state
        self.visible = False

    def __call__(self, command, env_origins):
        draw_frames(command, env_origins)
        self.visible = bool(command.labels)

    def state_changed(self, command):
        from roboevolve.interface import Reset
        if self.visible and isinstance(command, Reset):
            ids = command.selected_env_ids
            if ids is None or ids:
                # The renderer owns one World-wide overlay, as does clear_frames.
                clear_frames()
                self.visible = False
        if self.on_state is not None:
            self.on_state(command)
