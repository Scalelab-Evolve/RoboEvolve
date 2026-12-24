"""Mobile manipulation around a workbench."""

import math

import torch
from roboevolve.observation.utils.values import point_rows
from roboevolve.utils.pose import Pose
from task.base_task import BaseTask
from task.workbench import WorkbenchScene


class MobileTask(WorkbenchScene, BaseTask):
    use_tabletop_collider = True

    def __init__(self, **options):
        options.setdefault("robot_name", "aloha-agilex-mobile")
        if options["robot_name"] == "aloha-agilex":
            raise ValueError("A mobile task requires a mobile embodiment; select aloha-agilex-mobile.")
        options.setdefault("fixed_base", False)
        super().__init__(**options)
        self.cfg.tools = ("interaction", "skill", "skill.navigation")

    def declare_architecture(self):
        super().declare_architecture()
        if self.robot_name == "aloha-agilex-mobile":
            for robot in self.robot_cfgs:
                robot.metadata["mobile_base"]["control"]["hold_target"] = False

    def place_on_collisions(self, session, vertices, *, clearance=.002):
        """Place rotated colliders above each env's horizontal tabletop."""
        from roboevolve.interface import PlaceScene

        batch = session.for_envs(session.env_ids)
        perception = batch.tools("perception")
        surface = perception.read("actor/table/surface_pose")
        placements = []
        for name, points in vertices.items():
            pose = perception.read(f"actor/{name}/pose").clone()
            rotation = Pose(pose).R
            # Curved bodies do not touch the corners of their rotated bbox.
            for row, env in enumerate(session.env_ids):
                lowest = (points[env].to(pose) @ rotation[row].T)[:, 2].amin()
                pose[row, 2] = surface[row, 2] + clearance - lowest
            placements.append(("actor", name, Pose(pose)))
        batch.tools().interaction(interaction=PlaceScene(placements, session.env_ids))

    def front_pickup_ranges(self, category, models, x, spread, *, edge_margin, depth_scale=1.):
        """Keep the entire yawed footprint inset from all four support edges."""
        surface = self.env_builder.scene_layout.observation().read("layout/actor/table/surface_bounds")
        asset = self.asset_resources.describe_actor("rigid", [f"{category}/{model}" for model in models])
        boxes = torch.stack([entry.bbox[:, :2] for entry in asset.entries]).to(surface)
        # A circumscribed circle covers every sampled yaw, including the loaf's base rotation.
        radius = boxes.abs().amax(dim=1).norm(dim=1)
        pad = edge_margin + radius + .005
        low = (surface[:, 0] + pad[:, None]).amax(dim=0)
        high = (surface[:, 1] - pad[:, None]).amin(dim=0)
        if torch.any(high - low < 2 * spread):
            raise ValueError("Table has insufficient space for the pickup footprint and its edge margin")
        center = min(max(x, float(low[0]) + spread), float(high[0]) - spread)
        # The side station draws both Y endpoints toward the table centerline.
        front, back = float(low[1]), float(high[1])
        width = 2 * spread * depth_scale
        y = min(max(front * depth_scale, front), back - width)
        return (center - spread, center + spread), (y, y + width)

    @staticmethod
    def face_station(start, goal, *, allow_reverse=False):
        """Align the base in place with the straight path to the next station."""
        facing = start.clone()
        delta = goal[:, :2] - start[:, :2]
        if allow_reverse:
            behind = (delta * Pose(start).R[:, :2, 0]).sum(dim=1, keepdim=True) < 0
            delta = torch.where(behind, -delta, delta)
        half_yaw = torch.atan2(delta[:, 1], delta[:, 0]) * .5
        facing[:, 3:5] = 0.
        facing[:, 5] = half_yaw.sin()
        facing[:, 6] = half_yaw.cos()
        return facing

    @staticmethod
    def frontal_station(table, target_xy, floor, distance):
        """Center the object or bottle pair on the chassis centerline, facing into the table."""
        goal = Pose(table).add_rotation((0., 0., math.pi / 2))
        goal.p[:, :2] = target_xy - distance * goal.R[:, :2, 0]
        goal.p[:, 2] = floor
        return goal[:]

    @staticmethod
    def approach_front(navigation, perception, dock, *, holonomic=False, staging_distance=.13, align_transit=True, allow_reverse=False, max_turn_drift=None):
        """Use the differential chassis' measured heading for the final straight approach."""
        staging = Pose(dock).add_bias((-staging_distance, 0., 0.))[:]
        if holonomic:
            navigation.move_to_pose(target_pose=staging)
            return navigation.move_to_pose(target_pose=dock)
        if align_transit:
            start = perception.read("robot/robot/chassis/pose")
            facing = MobileTask.face_station(start, staging, allow_reverse=allow_reverse)
            navigation.move_to_pose(target_pose=facing, turn_in_place=True, max_turn_drift=max_turn_drift)
            transit = staging.clone()
            transit[:, 3:] = facing[:, 3:]
            navigation.move_to_pose(target_pose=transit)
            # Pivot at the measured end of the straight drive, within the station tolerance.
            staging[:, :2] = perception.read("robot/robot/chassis/pose")[:, :2]
        navigation.move_to_pose(target_pose=staging, turn_in_place=align_transit)
        parked = Pose(perception.read("robot/robot/chassis/pose"))
        remaining = ((dock[:, :2] - parked.p[:, :2]) * parked.R[:, :2, 0]).sum(-1)
        return navigation.move_by_displacement(x=remaining)

    @staticmethod
    def reverse_jaw_roll(tcp):
        """Exchange the two jaw tips around the TCP's own approach axis."""
        return tcp.add_rotation((math.pi, 0., 0.), coord=tcp)

    @staticmethod
    def front_tcp(perception, actor, *, body_contacts=None):
        """Use the measured side-grasp height and align the jaw approach with the chassis."""
        chassis = Pose(perception.read("robot/robot/chassis/pose"))
        contacts = Pose(point_rows(perception.read(f"actor/{actor}/point/contact/env"))[0][:body_contacts])
        # Contact -Y maps to TCP +X. Prefer a horizontal annotation on the front of this model.
        axes = -contacts.R[:, :, 1]
        score = axes @ chassis.R[0, :, 0] - 2 * axes[:, 2].abs()
        center = contacts.p[score.argmax()]
        return Pose(torch.cat((center[None], chassis.q), dim=-1))

    @staticmethod
    def front_grasp(session, perception, actor, *, body_contacts=None, pitch=None, roll=0.):
        """Register the two parallel-jaw wrist rolls at the calibrated frontal grasp."""
        tcp = MobileTask.front_tcp(perception, actor, body_contacts=body_contacts)
        if pitch is not None:
            tcp = tcp.add_rotation((0., pitch, 0.), coord=tcp)
        if roll:
            tcp = tcp.add_rotation((roll, 0., 0.), coord=tcp)
        forward, left, up = tcp.R[0].unbind(-1)
        # In a contact frame the columns are TCP up, backward, and right.
        basis = torch.stack((up, -forward, -left), dim=-1)
        matrices = torch.eye(4, device=basis.device, dtype=basis.dtype).repeat(2, 1, 1)
        matrices[:, :3, :3] = basis
        matrices[1, :3, (0, 2)] *= -1  # Equivalent parallel-jaw grasp with wrist roll reversed.
        matrices[:, :3, 3] = tcp.p
        local = Pose.from_matrix(matrices).rebase(to_coord=Pose(perception.read(f"actor/{actor}/pose")))
        session.tools("interaction").register_grasp_points(actor=actor, name="chassis_forward", poses=local[:])
        return {"annotation": "chassis_forward", "rotate_num": 4 if pitch is None and not roll else 1, "grasp_mode": "side"}
