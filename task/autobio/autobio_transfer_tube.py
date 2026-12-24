"""Move a closed AutoBio tube between nearby randomized racks."""
from functools import cached_property, partial
import math
import torch

from plugin.check import Check, CheckNode, FINISH
from plugin.perception import gripper_opening
from roboevolve.observation.utils.values import index_points
from roboevolve.scene.actor import configure_body
from roboevolve.utils.pose import Pose, quaternion_slerp
from task.autobio import AutobioTask
from task.registry import task
from task.workbench import workbench_robot_pose


@task("autobio_transfer_tube", category="laboratory")
class AutobioTransferTubeTask(AutobioTask):
    source_task = "autobio_transfer_tube"
    success_criteria_version = "tube_transfer_any_well_v4"
    aloha_expert = True
    bore_clearance = .00103  # Half-play per axis for a 28 mm tube in the square bore.
    expert_slots = (1, 5, 7)  # Zero-based: demonstrated holes 2, 6 and 8.
    camera_lookat = (0., -.2, .95)
    default_robot = "autobio-ur5e-2f85"
    default_robot_pose = (0., .1, .824, 0., 0., -1., 0.)

    def __init__(self, **options):
        self.agilex = options.get("robot_name", self.default_robot) == "aloha-agilex"
        if self.agilex and options.get("robot_pose") is None:
            options["robot_pose"] = workbench_robot_pose("aloha-agilex", "laboratory")
        super().__init__(**options)
        self.integrated_arms |= self.agilex

    def instruction_fields(self, env_id):
        if not self.agilex:
            return dict(source="the source rack", target="the target rack", lead="", arm_suffix="")
        arm = "left" if self.left_source[env_id] else "right"
        return dict(source=f"the {arm} rack", target="the center rack",
                    lead=f"With the {arm} arm, ", arm_suffix=f" with the {arm} arm")

    def architecture(self):
        rng = self.setup_lab()
        self.assets["rack"] = info = self.asset_resources.describe_actor("rigid", "autobio_tube_rack/0")
        slots = torch.tensor([point["matrix"] for point in info.metadata["points"]["functional"]])
        self.rack_top = float(info.bbox[1, 2])
        count = self.asset_num_envs
        self.source_slot = torch.randint(len(slots), (count,), generator=rng)
        if self.agilex:
            view = self.env_builder.scene_layout.observation()
            surface = Pose(view.read("layout/actor/table/surface_pose"))
            bounds = view.read("layout/actor/table/surface_bounds")
            box = info.bbox.to(bounds)
            width = box[1, 1] - box[0, 1]
            center = bounds.new_zeros((count, 7))
            center[:, 5:] = 2**-.5  # Both racks run along the depth of the table.
            center[:, :2] = bounds.mean(dim=1)
            center[:, 2] = -info.model["autobio"]["bottom_z"]
            source = center.clone()
            side = (2 * torch.randint(2, (count,), generator=rng) - 1).to(bounds)
            source[:, 0] += side * (1.25 * width)
            if self.randomize:
                source[:, :2] += (.03 * torch.rand(count, 2, generator=rng) - .015).to(bounds)
            rack = Pose(source).rebase(from_coord=surface)[:]
            target = Pose(center).rebase(from_coord=surface)[:]
            robot = Pose(view.read("layout/robot/robot/pose"))
            self.left_source = (((rack[:, :3] - target[:, :3]) * robot.R[:, :, 1]).sum(-1) > 0).cpu()
            def instruction(env_id):
                arm = "left" if self.left_source[env_id] else "right"
                return f"With the {arm} arm, move the tube from the {arm} rack into an open hole in the center rack."
            self.instruction_for_env = instruction
        else:
            rack = torch.tensor([-.2, -.3, .854, 0., 0., 1., 0.]).repeat(count, 1)
            if self.randomize:
                rack[:, :2] += .02*torch.rand(count, 2, generator=rng)-.01
        tube = Pose.from_matrix(Pose(rack).to_transformation_matrix() @ slots.to(rack)[self.source_slot])[:]
        if not self.agilex:
            tube[:, 3:] = tube.new_tensor((0., 0., -2**-.5, 2**-.5))
        self.source_rack = self.create_actor(type="rigid", name="source_rack", res_path="autobio_tube_rack/0",
            pose=rack.tolist(), configure_prim=partial(configure_body, fixed=True))
        self.assets["tube"] = self.asset_resources.describe_actor("rigid", "autobio_centrifuge_tube/0")
        self.cap_top = self.assets["tube"].model["autobio"]["cap_z_range"][1]
        # The tube starts inside a rack slot; use an explicit native pose without bbox placement.
        self.tube = self.create_actor("tube", actor_type="rigid",
            ref_or_path=self.assets["tube"].path / "object.usd", pose=Pose(tube), frame="env",
            source_prim_path=self.assets["tube"].metadata["source_prim_path"], configure_prim=configure_body)
        self.target_slot = torch.tensor(self.expert_slots)[torch.randint(len(self.expert_slots), (count,), generator=rng)]
        if not self.agilex:
            target = rack.clone()
            target[:, 0], target[:, 1] = .2, -.3
            if self.randomize:
                target[:, :2] += .02*torch.rand(count, 2, generator=rng)-.01
        self.target_rack = self.create_actor(type="rigid", name="target_rack", res_path="autobio_tube_rack/0",
            pose=target.tolist(), configure_prim=partial(configure_body, fixed=True))

    def run_session(self, session):
        skill, perception, scene = self.start(session, settle_steps=10, max_attempts=2)
        if self.agilex:
            arm = "left" if self.left_source[session.env_id] else "right"
            skill = session.tools("skill", robot="robot", arm=arm, max_attempts=2)
            skill.open_gripper()
            def read_tube():
                return Pose(perception.read("actor/tube/pose"))
            def move(goal, tolerance=(.002, .035), *, insert=False):
                skill.follow_path(target_pose=goal[:], steps=2 if insert else 3, max_velocity=1.0,
                                  max_acceleration=2.4, hold=.15 if insert else .1,
                                  max_skipped_waypoints=1, final_tolerance=tolerance)
            def well(rack, slot):
                points = perception.read(f"actor/{rack}/point/functional/env")
                return Pose(index_points(points, (slice(None), int(slot[session.env_id]))))
            # 2. Pinch the barrel just below the cap, from the same angle at every well.
            tube = read_tube()
            rack_yaw = Pose(perception.read("actor/source_rack/pose")).euler[:, 2]
            pitch = torch.full_like(rack_yaw, torch.pi / 6)
            yaw = rack_yaw - pitch if arm == "left" else rack_yaw + pitch
            grasp = Pose.identity(device=tube.p.device).add_rotation(torch.stack((torch.zeros_like(yaw), pitch, yaw), -1))
            shape = self.assets["tube"].model["autobio"]
            grasp.p = tube.add_bias((0., 0., shape["cap_z_range"][0] - shape["cap_contact_radius"][0])).p
            skill.move_to_pose(target_pose=grasp.add_bias((-.04, 0., 0.))[:])
            skill.move_to_pose(target_pose=grasp[:])
            scene.wait(steps=6)
            skill.close_gripper()
            scene.wait(steps=4)
            # 3. Lift along the source bore until the tube tip clears both decks.
            source = well("source_rack", self.source_slot)
            target = well("target_rack", self.target_slot)
            deck = Pose(perception.read("actor/target_rack/pose")).add_bias((0., 0., self.rack_top))
            depth = ((deck.p - target.p) * target.R[:, :, 2]).sum(-1)
            clearance = depth + .02
            lift = clearance[:, None] * source.R[:, :, 2]
            move(Pose(skill.get_tcp_pose()).add_bias(lift, coord="world"))
            if ((read_tube().p-source.p)*source.R[:, :, 2]).sum(-1).min() < clearance.min() - .008:
                raise RuntimeError("Tube did not clear the source rack after the lift")
            # 4. Use the measured tube-to-wrist transform to align the tube with the center rack.
            def align(goal, tolerance=None, *, insert=False):
                tube = read_tube()
                frame = goal.to_transformation_matrix()
                axis, target_axis = tube.R[:, :, 2], goal.R[:, :, 2]
                turn = torch.cat((torch.linalg.cross(axis, target_axis), 1. + (axis*target_axis).sum(-1, keepdim=True)), -1)
                frame[:, :3, :3] = Pose(torch.cat((torch.zeros_like(axis), turn), -1)).R @ tube.R
                held = Pose(skill.get_tcp_pose()).rebase(to_coord=tube)
                wrist = held.rebase(from_coord=Pose.from_matrix(frame))
                if tolerance is None:
                    skill.move_to_pose(target_pose=wrist[:])
                    scene.wait(steps=6)
                else:
                    move(wrist, tolerance, insert=insert)
            align(target.add_bias(clearance[:, None] * target.R[:, :, 2], coord="world"))
            # 5. Center over the bore and let the rack support the tube before opening.
            entry = target.add_bias((depth + .002)[:, None] * target.R[:, :, 2], coord="world")
            tolerance = (.0007, .012)
            align(entry, tolerance)
            # A few millimetres of barrel slip at the lip can jam the entire insertion.
            if read_tube().rebase(to_coord=entry).p[:, :2].abs().amax() > .5 * self.bore_clearance:
                align(entry, tolerance)
            # Re-measure the grasp after the tip enters the bore, before the full descent.
            align(target.add_bias((depth - .004)[:, None] * target.R[:, :, 2], coord="world"), tolerance, insert=True)
            align(target, tolerance, insert=True)
            # Let the fingers physically clear the seated tube before withdrawing along the bore.
            skill.open_gripper()
            # 6. Withdraw the fingers along the bore and let the released tube settle.
            move(Pose(skill.get_tcp_pose()).add_bias(clearance[:, None] * target.R[:, :, 2], coord="world"))
            scene.wait(steps=10)
            return
        skill.command_gripper(arm="left", command=1.,  hold=.4)

        def path(start, end, count):
            alpha = torch.linspace(0., 1., count, device=start.device, dtype=start.dtype)[None, :, None]
            quat = quaternion_slerp(start[:, None, 3:], end[:, None, 3:], alpha)
            return torch.cat((torch.lerp(start[:, None, :3], end[:, None, :3], alpha), quat), dim=-1)

        # 2. Reach the cap using the original approach orientation.
        tube = Pose(perception.read("actor/tube/pose")).to_transformation_matrix()
        grasp = tube.clone()
        grasp[:, :3, :3] = tube[:, :3, :3] @ tube.new_tensor(((-1., 0., 0.), (0., 1., 0.), (0., 0., -1.)))
        grasp[:, :3, 3] += self.cap_top*tube[:, :3, 2]
        grasp[:, 2, 3] -= .005
        grasp = Pose.from_matrix(grasp)[:]
        above = grasp.clone(); above[:, 2] += .04
        approach = torch.cat((path(skill.get_tcp_pose(arm="left"), above, 5), path(above, grasp, 10)[:, 1:]), dim=1)
        skill.follow_path(arm="left", poses=approach, max_velocity=.8, max_acceleration=.8, hold=.2)
        # 3. Close the gripper and lift the tube.
        skill.command_gripper(arm="left", command=1.-240/255,  hold=.4)
        held = skill.get_tcp_pose(arm="left")
        lifted = held.clone(); lifted[:, 2] += .10
        skill.follow_path(arm="left", poses=path(held, lifted, 20), max_velocity=.8, max_acceleration=.8, hold=.2)
        # 4. Carry the tube above the measured target slot.
        target = index_points(perception.read("actor/target_rack/point/functional/env"), (slice(None, None, None), self.target_slot[session.env_id],))
        start = skill.get_tcp_pose(arm="left")
        above = start.clone(); above[:, :2] = target[:, :2]
        skill.follow_path(arm="left", poses=path(start, above, 20), max_velocity=.8, max_acceleration=.8, hold=.2)
        # 5. Insert the tube and release it.
        start = skill.get_tcp_pose(arm="left")
        lowered = start.clone(); lowered[:, 2] = held[:, 2]+.001
        skill.follow_path(arm="left", poses=path(start, lowered, 20), max_velocity=.8, max_acceleration=.8, hold=.2)
        skill.command_gripper(arm="left", command=1., hold=.4)
        # 6. Retract above the rack and let the tube settle.
        start = skill.get_tcp_pose(arm="left")
        retreat = start.clone(); retreat[:, 2] += .10
        skill.follow_path(arm="left", poses=path(start, retreat, 20), max_velocity=.8, max_acceleration=.8, hold=.2)
        scene.wait(steps=10)

    def _tube_transferred(self, observation):
        tube = observation.read("actor/tube/pose")
        rack = Pose(observation.read("actor/target_rack/pose"))
        wells = index_points(observation.read("actor/target_rack/point/functional/env"), slice(None))
        centers = (wells[..., :3] - rack.p[:, None]) @ rack.R
        # A bad pose in one environment must not invalidate the rest of a world.
        valid = torch.isfinite(tube).all(-1) & (tube[:, 3:].norm(dim=-1) > 1e-8)
        upright = tube.new_tensor((0., 0., 0., 0., 0., 0., 1.))
        relative = Pose(torch.where(valid[:, None], tube, upright)).rebase(to_coord=rack)
        tip, axis = relative.p, relative.R[:, :, 2]
        below_deck = self.rack_top - tip[:, 2]
        deck_xy = tip[:, :2] + axis[:, :2] * (below_deck / axis[:, 2].clamp_min(1e-6))[:, None]
        # The tip and the axis at the deck must pass through the same bore.
        tip_offset = (tip[:, None, :2] - centers[..., :2]).abs().amax(-1)
        deck_offset = (deck_xy[:, None] - centers[..., :2]).abs().amax(-1)
        # Functional points locate the seated tip. Allow for sub-mm contact compliance.
        clearance = self.bore_clearance + .0002
        seated = ((tip_offset <= clearance) & (deck_offset <= clearance)
                  & ((tip[:, None, 2] - centers[..., 2]).abs() <= .002))
        transferred = valid & (axis[:, 2] >= math.cos(math.radians(2))) & seated.any(dim=1)
        if self.agilex:
            left = self.left_source[list(observation.env_ids)].to(tube.device)
            released = torch.where(left, (gripper_opening(observation, "robot", "left") > .8).all(-1),
                                   (gripper_opening(observation, "robot", "right") > .8).all(-1))
            transferred &= released
        return transferred

    @cached_property
    def check(self):
        return Check(name=self.source_task, initial_state="working", process_nodes=(
            CheckNode(name="working", targets=(FINISH,),
                      transitions={FINISH: self._tube_transferred}),))
