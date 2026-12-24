"""Load a personal pizza in its short-handled metal pan onto the upper oven rack."""
import math
from dataclasses import dataclass

import torch

from plugin.perception import joint_state
from plugin.randomizer.declarations import RandomPose
from plugin.randomizer.scene import resolve_place
from roboevolve.utils.pose import Pose, quaternion_slerp
from task.mobile.upper_oven import MobileUpperOvenTask, place_oven, track_wrist
from task.registry import task


@dataclass(frozen=True)
class PizzaPanPlacement(RandomPose):
    preferred_x: float = 1.
    randomize: bool = True
    front_right: bool = True
    independent_sampling = True

    def position_range(self, bounds, bboxes):
        surface = torch.as_tensor(bounds, dtype=bboxes.dtype, device=bboxes.device)
        radius = bboxes[:, :, :2].abs().amax(dim=1).norm(dim=1)
        margin = (.11 + .005 + radius)[:, None]
        spread = .04
        if self.front_right:
            # Place the handle in the left arm's forward reach. Keep the full
            # rotated footprint on the counter, with space for the open fingers.
            extent = bboxes[:, :, :2].abs().amax(dim=1)
            yaw = max(abs(angle) for angle in self.yaw)
            margin = extent + extent.flip(1) * math.sin(yaw) + extent.new_tensor((.206, .127))
            spread = .026
        low, high = surface[:, 0] + margin, surface[:, 1] - margin
        if torch.any(high - low < 2 * spread):
            raise ValueError("Pizza pan and its pickup margin do not fit on the table")
        center_x = torch.full_like(radius, self.preferred_x).clamp(low[:, 0] + spread, high[:, 0] - spread)
        center = torch.stack((center_x, low[:, 1] + spread), dim=1)
        jitter = spread if self.randomize else 0.
        return torch.stack((center - jitter, center + jitter), dim=1)


@task("place_pizza_oven_mobile", category="mobile")
class PlacePizzaOvenMobileTask(MobileUpperOvenTask):
    source_task = "place_pizza_oven_mobile"
    robot_pose_profile = source_task
    success_criteria_version = 3
    aloha_expert = True
    payload = "pizza_pan"
    default_payload_id = None
    carry_beside_oven = True
    pickup_standoff = .77
    oven_standoff = .895
    shelf_depth_fraction = 0.
    oven_open_fraction = .78
    require_rack = True

    @staticmethod
    def instruction_for_env(env_id):
        return "Pick up the pizza pan by its handle. Drive to the oven, open the upper door, set the pan level on the rack, withdraw the gripper and close the door."

    def __init__(self, **options):
        self.frame_station = options.get("robot_pose") is None and options.get("robot_name") != "lookie_neo_gripper"
        options.setdefault("oven_id", 1)
        super().__init__(**options)

    def architecture(self):
        super().architecture()
        layout = self.env_builder.scene_layout
        if self.frame_station:
            view = layout.observation()
            self.overview_root = view.read("layout/robot/robot/pose").clone()
            pizza_pan = view.read("layout/actor/pizza_pan/pose")
            pose = self.pizza_overview_pose(self.overview_root, pizza_pan, self.handle_center)
            layout.execute(resolve_place(view, self.asset_resources, (("robot", "robot", pose),), env_ids=tuple(range(len(pizza_pan)))))

    def reset_session(self, session, *, shuffle=False):
        session = super().reset_session(session, shuffle=shuffle)
        if shuffle and self.frame_station:
            ids = list(session.env_ids)
            pizza_pan = session.tools("perception").read("actor/pizza_pan/pose")
            pose = self.pizza_overview_pose(self.overview_root[ids].to(pizza_pan), pizza_pan, self.handle_center[ids].to(pizza_pan))
            result = session.for_envs(session.env_ids).tools("interaction").place_objects(robots={"robot": pose})
            if not result:
                raise RuntimeError(f"Pizza pan overview placement rejected: {result.reason}")
        return session

    def declare_payload(self, lookie):
        category = "127_pizza_pan"
        models = self.sample_models(self.pizza_pan_id, category)
        pose = PizzaPanPlacement(on="table", preferred_x=-.035 if lookie else 1., front_right=not lookie,
                                randomize=self.randomize, clearance=.002, z_offset=.002,
                                yaw=((-.035, .115) if not lookie else (-math.pi/24, math.pi/24)) if self.randomize else (0., 0.))
        self.add_asset(self.payload, category, models, placement=pose, mass=.09)

    def oven_pose(self, scale, lookie):
        oven = place_oven(self, scale, lookie, right_of_table=not lookie)
        table = Pose(self.env_builder.scene_layout.observation().read("layout/actor/table/surface_pose"))
        entries = self.assets["oven"].entries
        boxes = torch.stack([entry.bbox for entry in entries]).to(oven.p) * scale
        ceilings = self.oven_cavities[:, 1, 2].to(oven.p)
        height = (table.p[:, 2] - oven.p[:, 2] - ceilings).amax()
        if height > 0:
            size = (boxes[:, 1] - boxes[:, 0]).amax(0)
            size[2] = height
            center = oven.add_bias(boxes.mean(1))
            center.p[:, 2] = oven.p[:, 2] + boxes[:, 0, 2] + height/2
            self.add_wood_support("oven_plinth", size, center.rebase(to_coord=table)[:])
            oven.p[:, 2] += height
        centers = [tuple(self.upper_handle_bounds(entry).GetMidpoint()) for entry in entries]
        self.handle_center = oven.add_bias(oven.p.new_tensor(centers) * scale).p
        return oven

    def pick_payload(self, session, skill, perception, table, track, pickup, lookie):
        grip = self.assets[self.payload].for_env(session.env_id).model["points"][0]
        # Narrow the hand for clearance on either side of the flat pan handle.
        if not self.aloha_expert:
            skill.command_gripper(arm="left", command=1.5*grip["thickness"], unit="device", hold=.2)
        grasp = self.front_grasp(session, perception, self.payload, body_contacts=1,
                                   pitch=math.radians(25), roll=math.pi/2)
        if self.aloha_expert:
            # Keep the wrist roll used to support the underside during the cross-body carry.
            grasp["contact_point_id"] = 0
        # Seat the handle inside the pads to leave room for slip during the transverse carry.
        insertion = -grip["depth"]/2 - (.010 if self.aloha_expert and not lookie else 0.)
        selection = skill.select_grasp(self.payload, arm="left", pre_grasp_dis=.065, grasp_dis=insertion,
                                       continuation={"lift": .07}, **grasp)
        for distance in (.065, insertion):
            skill.approach(self.payload, arm="left", selection=selection, distance=distance, annotation=grasp["annotation"])
        skill.command_gripper(arm="left", command=0., unit="device", hold=.35)
        hand = Pose(skill.get_tcp_pose(arm="left"))
        lift_limits = (.5, .8) if lookie else (2., 9.6)
        track("left", hand.add_bias((0., 0., .09), coord=Pose(table))[:], *lift_limits)
        handle = Pose(perception.read("actor/pizza_pan/pose")).add_bias(grip["p"])
        if ((handle.p - skill.get_tcp_pose(arm="left")[:, :3]).norm(dim=-1) > grip["depth"]).any():
            raise RuntimeError("Pizza pan handle slipped out during pickup")

        level = skill.get_place_pose(self.payload, table, arm="left", functional_point_id=0,
                                     constrain="free", pre_dis=0.)
        level[:, :3] = skill.get_tcp_pose(arm="left")[:, :3]
        track("left", level, *lift_limits)

    def clear_prep_counter(self, session, skill, perception, oven):
        """Carry the pan level around the front of the counter before lowering it."""
        pan = Pose(perception.read("actor/pizza_pan/pose"))
        wrist = Pose(skill.get_tcp_pose(arm="left")).rebase(to_coord=pan)
        hull = self.payload_vertices[session.env_id].to(pan.p)
        radius = hull[:, 0].abs().amax()
        corner = self.assets["oven"].for_env(session.env_id).bbox[0].to(pan.p) * self.oven_scale
        front = corner[1]
        mouth = front - radius - .015
        local = pan.rebase(to_coord=oven)
        surface = perception.read("actor/table/surface_pose")
        height = local.p[:, 2] + (surface[:, 2] + .055 - pan.p[:, 2]).clamp_min(0.)
        center = self.cavity_bounds[session.env_id, :, 0].mean().to(pan.p)
        # Approach the jamb from its left. Anchor both turns to the oven, so
        # moving the pickup spot cannot swing the disk through the corner.
        outside = corner[0] - radius
        for lateral, depth, elevation in ((outside - .05, mouth + radius, radius + .01),
                                           (outside, mouth, radius - .005), (center, mouth - .009, 0.)):
            stage = Pose.identity(device=pan.p.device)
            stage.p[:, 0] = lateral
            stage.p[:, 1] = depth
            stage.p[:, 2] = height + elevation
            aim = wrist.rebase(from_coord=stage.rebase(from_coord=oven))
            skill.move_to_pose(arm="left", target_pose=aim[:])

        # Keep the left wrist away from its fold limit as the loaded hand descends.
        # Descend at the mouth with no forward acceleration before entering under the ceiling.
        held = Pose(perception.read("actor/pizza_pan/pose")).rebase(to_coord=oven)
        wrist = Pose(skill.get_tcp_pose(arm="left"))
        drop = self.cavity_bounds[session.env_id, 0, 2].to(pan.p) + .055 - held.p[:, 2]
        vertical = torch.zeros_like(wrist.p)
        vertical[:, 2] = drop
        for fraction in (.5, 1.):
            goal = wrist.add_bias(fraction * vertical, coord=oven)
            track_wrist(skill, "left", goal[:], .8, 4.8)

    def feed_pizza(self, session, skill, perception, oven):
        """Set the pizza disk on the rack while its handle is still outside the opening."""
        shelf = self.cavity_bounds[session.env_id].to(oven.p)
        hull = self.payload_vertices[session.env_id].to(oven.p)
        start = Pose(perception.read("actor/pizza_pan/pose")).rebase(to_coord=oven)
        radius = hull[:, 0].abs().amax()
        end = torch.stack((shelf[:, 0].mean(), shelf[0, 1] + .85 * radius,
                           shelf[0, 2] + .006 - hull[:, 2].amin())).expand_as(start.p)
        # Keep the nominal 25 cm insertion in three strokes, even when the
        # measured starting pose shifts by a few millimetres.
        steps = max(1, math.ceil(float((end - start.p).norm()) / .095))
        for i in range(1, steps + 1):
            held = Pose(perception.read("actor/pizza_pan/pose"))
            grip = Pose(skill.get_tcp_pose(arm="left")).rebase(to_coord=held)
            stage = Pose.identity(device=oven.p.device)
            stage.p = torch.lerp(start.p, end, i / steps)
            # Level the pan progressively instead of twisting the loaded wrist at the lip.
            stage.q = quaternion_slerp(start.q, stage.q, i / steps)
            aim = grip.rebase(from_coord=stage.rebase(from_coord=oven))
            track_wrist(skill, "left", aim[:], .7, 3.6)

    def seat_pizza(self, session, skill, perception, oven):
        """Push the supported pan by the flat end of its handle, then clear the door."""
        hull = self.payload_vertices[session.env_id].to(oven.p)
        shelf = self.cavity_bounds[session.env_id].to(oven.p)
        heel = hull[hull[:, 1] < hull[:, 1].amin() + .0002].mean(0)
        orientation = Pose(skill.get_tcp_pose(arm="left")).rebase(to_coord=oven).q.clone()

        def measure():
            pan = Pose(perception.read("actor/pizza_pan/pose")).rebase(to_coord=oven)
            edge = (hull @ pan.R[0].T + pan.p[0])[:, 1].amin()
            return pan.add_bias(heel).p, float(shelf[0, 1] + .025 - edge)

        def wrist_at(point, depth):
            # The tip bears against the upright end face, above its beveled underside.
            aim = Pose.identity(device=point.device)
            aim.q = orientation
            aim.p = point + point.new_tensor((0., depth, -.005))
            return aim.rebase(from_coord=oven)[:]

        # Let the released pan settle on the rack before backing away.
        session.scene.wait(steps=12)
        point, _ = measure()
        skill.move_to_pose(arm="left", target_pose=wrist_at(point, -.05))
        session.scene.wait(steps=8)
        skill.close_gripper(arm="left")
        for attempt in range(2):
            # A tilted handle can settle back across the lip after the first push.
            # Reacquire it at its resting height only if the pan still protrudes.
            point, distance = measure()
            if attempt and distance <= .025:
                break
            skill.move_to_pose(arm="left", target_pose=wrist_at(point, -.012))
            for _ in range(math.ceil(max(0., distance) / .03) + 2):
                point, distance = measure()
                if distance <= .005:
                    break
                skill.move_to_pose(arm="left", target_pose=wrist_at(point, min(.03, distance) - .009))
            # Hold the push for three 10 Hz samples before withdrawing.
            session.scene.wait(steps=18)
            point, _ = measure()
            skill.move_to_pose(arm="left", target_pose=wrist_at(point, -.075))

    def _finished(self, observation):
        pan = Pose(observation.read("actor/pizza_pan/pose"))
        oven = Pose(observation.read("actor/oven/pose"))
        local = pan.rebase(to_coord=oven)
        ids = list(observation.env_ids)
        hull = torch.stack([self.payload_vertices[i] for i in ids]).to(local.p)
        cavity = self.oven_cavities[ids].to(local.p)
        points = hull @ local.R.transpose(1, 2) + local.p[:, None, :]

        # Score the whole pan against the upper cavity, not the smaller rack.
        tolerance = .005  # metres
        inside = ((points.amin(dim=1) >= cavity[:, 0] - tolerance) &
                  (points.amax(dim=1) <= cavity[:, 1] + tolerance)).all(-1)
        angle, _ = joint_state(observation, "oven", "j01_door_hinge_02")
        return inside & (angle.abs() <= math.radians(10))

    def _payload_stowed(self, observation):
        pan = Pose(observation.read("actor/pizza_pan/pose"))
        oven = Pose(observation.read("actor/oven/pose"))
        upright = pan.rebase(to_coord=oven).R[:, 2, 2] >= math.cos(math.radians(10))
        return super()._payload_stowed(observation) & upright

    @staticmethod
    def pizza_overview_pose(root, pizza_pan, handle):
        base = Pose(root.clone())
        # Start on the shared lane. Frame the whole bowed handle as well as the pan.
        base.p[:, 0] = handle[:, 0] - .10
        # Start a short straight approach away from the pickup station.
        base.p[:, 1] = pizza_pan[:, 1] - 1.22
        bearing = (torch.nn.functional.normalize(pizza_pan[:, :2] - base.p[:, :2], dim=-1)
                   + torch.nn.functional.normalize(handle[:, :2] - base.p[:, :2], dim=-1))
        angle = torch.zeros_like(base.p)
        angle[:, 2] = torch.atan2(bearing[:, 1], bearing[:, 0])
        base.q = Pose.identity(device=base.p.device).add_rotation(angle).q
        return base

    @staticmethod
    def upper_handle_bounds(asset):
        """Include every segment of a bowed grip when the grasp annotates one end."""
        from pxr import Gf, Usd, UsdGeom

        stage = Usd.Stage.Open(str(asset.path / "object.usd"))
        grip = stage.GetPrimAtPath(asset.model["door_grasps"]["upper"]["source_prim"])
        prefix = grip.GetName().rstrip("0123456789")
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        bounds = Gf.Range3d()
        for part in grip.GetParent().GetChildren():
            if part.GetName().rstrip("0123456789") == prefix:
                bounds.UnionWith(cache.ComputeRelativeBound(part, stage.GetDefaultPrim()).ComputeAlignedRange())
        return bounds
