"""Carry bread with the left arm and operate the upper oven door with the right."""
from roboevolve.observation.utils.values import index_points
import math
from functools import cached_property
import torch
from plugin.randomizer.scene import resolve_place
from plugin.check import Check, CheckNode, FINISH
from plugin.perception import gripper_opening, joint_state
from roboevolve.utils.pose import Pose, quaternion_slerp
from task.mobile import MobileTask


def upper_baking_bounds(asset, *, require_rack=False):
    """Use the rack inside the upper cavity, or its floor when it has no rack."""
    from pxr import Usd, UsdGeom

    bounds = torch.tensor(asset.model["cavities"]["upper"]["bounds"])
    stage = Usd.Stage.Open(str(asset.path / "object.usd"))
    root = stage.GetDefaultPrim()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    for prim in Usd.PrimRange(root):
        name = prim.GetName()
        if not (name.startswith("Rack") and name.endswith("_FrontEdge")):
            continue
        front = cache.ComputeRelativeBound(prim, root).ComputeAlignedRange()
        top = front.GetMax()[2]
        if bounds[0, 2] < top < bounds[1, 2]:
            rear = prim.GetParent().GetChild(name.replace("_FrontEdge", "_BackEdge"))
            back = cache.ComputeRelativeBound(rear, root).ComputeAlignedRange()
            bounds[0] = torch.maximum(bounds[0], bounds.new_tensor((*front.GetMin()[:2], top)))
            bounds[1, :2] = torch.minimum(bounds[1, :2], bounds.new_tensor(back.GetMax()[:2]))
            return bounds
    if require_rack:
        raise ValueError(f"{asset.path} has no rack in the upper oven cavity")
    return bounds

def loaf_on_oven_support(points, cavity, shelf, *, rack_only=False):
    """Accept a contained loaf resting on the rack or the unobstructed floor below."""
    low, high = points.amin(0), points.amax(0)
    contained = (low >= cavity[0] - low.new_tensor((0., 0., .004))).all() & (high <= cavity[1]).all()
    on_floor = ((low[2] - cavity[0, 2]).abs() <= .015) & (
        (shelf[0, 2] == cavity[0, 2]) | (high[2] <= shelf[0, 2] - .004))
    on_rack = ((low[2] - shelf[0, 2]).abs() <= .015) & (low[2] >= shelf[0, 2] - .004)
    on_rack &= (low[:2] >= shelf[0, :2]).all() & (high[:2] <= shelf[1, :2]).all()
    return contained & (on_rack | (on_floor & (not rack_only)))

def handle_gripper_pose(contact_pose, side_pose, oven_pose, shoulder_pose):
    """Slide the grip between this handle's front and outer grasp annotations."""
    oven = Pose(oven_pose)
    grasp = Pose(contact_pose).add_bias((.019, .0015, .035)).rebase(to_coord=oven)
    shoulder = Pose(shoulder_pose).rebase(to_coord=oven)
    front = Pose(contact_pose).rebase(to_coord=oven).p[..., 0]
    side = Pose(side_pose).rebase(to_coord=oven).p[..., 0]
    grasp.p[..., 0] = shoulder.p[..., 0].clamp(torch.minimum(front, side), torch.maximum(front, side))
    grip = grasp.rebase(from_coord=oven)
    return grip.add_rotation((0., 0., -math.pi / 4), coord=grip)[:]

def shelf_gripper_pose(shelf_pose, loaf_pose, wrist_pose, *, release_geometry=None):
    """At release, clear the shelf and lip using the collision hull of the held loaf."""
    wrist = Pose(shelf_pose)
    carried = Pose(loaf_pose).rebase(to_coord=Pose(wrist_pose))
    if release_geometry is not None:
        oven, vertices = release_geometry
        rotation = oven.R.transpose(-1, -2) @ wrist.R @ carried.R
        low = (vertices.to(wrist.p) @ rotation.transpose(-1, -2)).amin(dim=1)
        offset = torch.zeros_like(low)
        offset[:, 1:] = low.new_tensor((.025, .012)) - low[:, 1:]
        wrist = wrist.add_bias(offset, coord=oven)
    return wrist.add_bias(-carried.p)[:]

def station(anchor, local_xy, yaw_degrees, floor):
    """Differential-base goal in the work surface's local frame."""
    frame = Pose(anchor)
    oriented = frame.add_rotation((0., 0., math.radians(yaw_degrees)), coord=frame)
    pose = oriented.add_bias((*local_xy, 0.), coord=frame)
    pose.p[:, 2] = floor
    return pose[:]

def pizza_service_xy(service, oven_frame, half_width, pan_width, shoulder_y):
    """Align the left shoulder and pan alongside the oven, leaving 4 cm clearance."""
    side = (half_width + pan_width + .04 - shoulder_y).clamp_min(0.)
    return service[:, :2] - oven_frame.R[:, :2, 0] * side[:, None]


def place_oven(task, scale, lookie, *, right_of_table=False):
    layout = task.env_builder.scene_layout
    view = layout.observation()
    table = Pose(view.read("layout/actor/table/pose"))
    table_frame = table.to_transformation_matrix()
    table_min, table_max = task.assets["table"].bounds(table[:], frame=table_frame)
    table_scale = view.read("layout/actor/table/scale")
    table_min, table_max = table_min * table_scale, table_max * table_scale
    if not lookie:
        shift = torch.zeros_like(table_max)
        # Anchor the counter edge to the scanned kitchen lane as table widths change.
        shift[:, 0] = .49 - table_max[:, 0] if right_of_table else .31
        if right_of_table:
            shift[:, 1] = .05
        table = table.add_bias(shift)
        layout.execute(resolve_place(view, task.asset_resources, (("actor", "table", table),), env_ids=tuple(range(len(table[:])))))
        table_frame = table.to_transformation_matrix()
    oven_min, oven_max = task.assets["oven"].bounds(table[:], frame=table_frame)
    offset = torch.zeros_like(table_min)
    if lookie:
        # Leave room for the loaded chassis to turn beside the front table legs.
        offset[:, 0] = .67
        offset[:, 1] = table_min[:, 1] + scale * oven_min[:, 0] - .235
    else:
        # Keep the appliance parallel and bring its door ahead of the desk's front apron.
        offset[:, 0] = (table_max[:, 0] - scale * oven_min[:, 0] + .035 if right_of_table else
                        table_min[:, 0] - scale * oven_max[:, 0] - .035)
        # Put the oven dock ahead of the pan pickup while leaving the chassis nose clear of the counter.
        setback = scale * (oven_max[:, 1] - oven_min[:, 1]) * .4 if right_of_table else -.13
        front = table_min[:, 1] + setback
        offset[:, 1] = front - scale * oven_min[:, 1]
    oven = table.add_bias(offset)
    if lookie:
        oven = oven.add_rotation((0., 0., -math.pi / 2), coord=oven)
    oven.p[:, 2] = -scale * oven_min[:, 2]
    return oven


def track_wrist(skill, arm, target, speed, acceleration):
    """Sample the wrist stroke ahead of its measured starting configuration."""
    start = skill.get_tcp_pose(arm=arm)[:, None]
    phase = start.new_tensor((.25, .5, .75, 1.))[:, None]
    path = torch.cat((torch.lerp(start[..., :3], target[:, None, :3], phase),
                      quaternion_slerp(start[..., 3:], target[:, None, 3:], phase)), dim=-1)
    skill.follow_path(arm=arm, poses=path, max_velocity=speed, max_acceleration=acceleration)


def load_oven_shelf(move, skill, perception, target, oven, vertices, *, actor="bread"):
    def measured_release():
        return Pose(shelf_gripper_pose(target, perception.read(f"actor/{actor}/pose"), skill.get_tcp_pose(arm="left"),
                                       release_geometry=(oven, vertices)))

    # The loaf can rotate in the pads as the wrist enters the doorway.
    hand = skill.get_tcp_pose(arm="left")
    held = perception.read(f"actor/{actor}/pose")
    if actor == "pizza_pan":
        # Keep the pan level, with its handle toward the open door, at insertion and release.
        wrist_in_pan = Pose(hand).rebase(to_coord=Pose(held))
        orientations = wrist_in_pan.rebase(from_coord=oven).q[:, None]
    else:
        orientations = torch.stack((hand[:, 3:], target[:, 3:]), dim=1)
    poses = []
    for orientation in orientations.unbind(1):
        goal = torch.cat((target[:, :3], orientation), dim=-1)
        end = Pose(shelf_gripper_pose(goal, held, hand, release_geometry=(oven, vertices)))
        poses.append(torch.stack((end.add_bias((0., -.18, .04), coord=oven)[:],
                                  end.add_bias((0., -.09, .025), coord=oven)[:], end[:]), dim=1))
    path = skill.select_path(arm="left", candidates=torch.stack(poses, dim=1))
    for waypoint in path[:, :-1].unbind(1):
        move(waypoint)
    target = torch.cat((target[:, :3], path[:, -1, 3:]), dim=-1)
    release = measured_release()
    move(release[:])
    return [*path[:, :-1].unbind(1), release[:]]


def choose_handle_approach(skill, contact):
    """Keep the handle grip fixed and plan the approach from the measured right arm."""
    goals = contact[:, None].expand(-1, 3, -1)
    turns = torch.zeros_like(goals[..., :3])
    turns[..., 2] = torch.linspace(0., -math.pi/6, 3, device=contact.device)
    handle_frame = Pose(goals)
    standoff = handle_frame.add_rotation(turns, coord=handle_frame).add_bias((-.06, 0., 0.))[:]
    middle = torch.cat(((standoff[..., :3] + goals[..., :3]) * .5,
                        quaternion_slerp(standoff[..., 3:], goals[..., 3:], turns.new_tensor(.5))), dim=-1)
    return skill.select_path(arm="right", candidates=torch.stack((standoff, middle, goals), dim=2))


def release_oven_handle(skill, oven, *, opening=.72, straight_retreat=True):
    """Slide the half-open fingers past the handle end before backing away."""
    skill.open_gripper(arm="right", pos=opening)
    held = Pose(skill.get_tcp_pose(arm="right"))
    for fraction in (.25, .50, .75, 1.):
        release = held.add_rotation((0., 0., math.radians(8)*fraction), coord=held)
        release = release.add_bias(fraction*oven.new_tensor((.15, -.010, .019)), coord=Pose(oven))
        skill.move_to_pose(arm="right", target_pose=release[:])
    retreat = release.add_bias((0., -.06, 0.), coord=Pose(oven))[:]
    if straight_retreat:
        track_wrist(skill, "right", retreat, .35, .6)
    else:
        skill.move_to_pose(arm="right", target_pose=retreat)


def upper_door_motion(skill, perception, index, handle_grasp, wrist, lookie, *, step_degrees=4):
    """Track the measured hinge opening while keeping the initial grip on the handle."""
    grasp_angle = perception.read("actor/oven/qpos")[:, index:index+1].clone()
    rolled = wrist.add_rotation((0., 0., 0. if lookie else -math.pi/12), coord=wrist)
    def move_door(fraction):
        limits = perception.read("actor/oven/qlimits")
        goal = limits[:, index, 1] * fraction
        increment = math.radians(10 if lookie else step_degrees)
        travel = (goal - perception.read("actor/oven/qpos")[:, index]).abs().amax().item()
        for _ in range(math.ceil(travel / increment) + 8):
            # A passive hinge at its physical stop may measure just below zero.
            qpos = perception.read("actor/oven/qpos").clamp(limits[..., 0], limits[..., 1])
            error = goal - qpos[:, index]
            if bool((error.abs() < math.radians(3)).all()):
                return
            start = qpos[:, index:index+1].clone()
            qpos[:, index] += error.clamp(-increment, increment)
            poses = skill.articulation_wrist_poses("oven", qpos, max_joint_step=math.radians(2), max_position_step=.01, **handle_grasp)
            phase = torch.arange(1, poses.shape[1]+1, device=poses.device) / poses.shape[1]
            angles = torch.lerp(start, qpos[:, index:index+1], phase)
            roll = ((angles - grasp_angle) / .25).clamp(0., 1.)
            poses[:, :, 3:] = quaternion_slerp(wrist.q[:, None], rolled.q[:, None], roll[..., None])
            if fraction == 0. and not lookie:
                poses[:, :, 3:] = quaternion_slerp(skill.get_tcp_pose(arm="right")[:, None, 3:], poses[:, -1:, 3:], phase[:, None])
            if lookie:
                skill.move_to_pose_local(arm="right", poses=poses, max_skipped_waypoints=-1)
            else:
                skill.move_to_pose(arm="right", target_pose=poses[:, -1])
        if bool(((goal-perception.read("actor/oven/qpos")[:, index]).abs() >= math.radians(3)).any()):
            raise RuntimeError("Upper door did not reach its measured target")
    return move_door



class MobileUpperOvenTask(MobileTask):
    """Shared frontal docking, oven-door manipulation and physical shelf checks."""
    success_criteria_version = 1
    oven_scale = 1.4
    carry_beside_oven = False
    pickup_standoff = .705
    oven_standoff = .90
    shelf_depth_fraction = 1/6
    oven_open_fraction = .5
    require_rack = False
    def __init__(self, **options):
        setattr(self, f"{self.payload}_id", options.pop(f"{self.payload}_id", self.default_payload_id))
        self.oven_id = options.pop("oven_id", 0)
        options.pop("chassis_goal", None)
        options.setdefault("robot_name", "aloha-agilex-mobile")
        if options["robot_name"] == "lookie_neo_gripper":
            options.setdefault("drive_profile", "manipulation")
        super().__init__(**options)
        self.cfg.tools = ("interaction", "skill", "skill.navigation")
        self.cfg.physics_dt, self.cfg.decimation = 1/240, 4
    def architecture(self):
        self.setup_table()
        lookie = self.robot_name == "lookie_neo_gripper"
        paths = [f"016_oven/{model}" for model in self.sample_models(self.oven_id, "016_oven", kind="articulation")]
        self.assets["oven"] = self.asset_resources.describe_actor("articulation", paths)
        oven_scale = self.oven_scale
        self.oven_cavities = torch.tensor([a.model["cavities"]["upper"]["bounds"] for a in self.assets["oven"].entries]) * oven_scale
        oven_pose = self.oven_pose(oven_scale, lookie)
        self.declare_payload(lookie)
        self.create_actor(type="articulation", name="oven", res_path=paths, pose=oven_pose, scale=(oven_scale,) * 3,
            fix_root_link=True, joint_positions={".*": 0.}, joint_drives={
                "door": {"joint_names_expr": ["j01_door_hinge_02"], "stiffness": 10. if lookie else 4., "damping": .4, "friction": 1.6, "dynamic_friction": .2, "effort_limit_sim": .45 if lookie else 2.},
                "fixed": {"joint_names_expr": ["j00_.*", "j02_.*"], "stiffness": 100., "damping": 10., "effort_limit_sim": 100.}})
        self.payload_vertices = self.collision_vertices(self.payload)
        self.cavity_bounds = torch.stack([upper_baking_bounds(entry, require_rack=self.require_rack) for entry in self.assets["oven"].entries]) * oven_scale
    def oven_pose(self, scale, lookie):
        return place_oven(self, scale, lookie)

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)
        if shuffle:
            self.payload_vertices = self.collision_vertices(self.payload)
        return session

    def _add_tabletop_collider(self, prim, stage, surface):
        # The loaded pan needs a continuous contact face over the pickup surface.
        super()._add_tabletop_collider(prim, stage, surface, force=True)

    def prepare_episode_scene(self, session):
        session.scene.wait(steps=60)
        self.place_on_collisions(session, {self.payload: self.payload_vertices}, clearance=.004)
        session.scene.wait(steps=5)

    def run_episode(self, session):
        skill, perception, scene = self.start(session, settle_steps=0, max_attempts=3)
        lookie = self.robot_name == "lookie_neo_gripper"
        both = session.tools("skill", robot="robot", arm="left", max_attempts=3, planning_group="both_arms", debug=session.debug)
        skill = both if lookie else skill
        narrow_exit = self.carry_beside_oven and not lookie
        if narrow_exit and self.aloha_expert:
            skill.together_open_gripper(left_pos=.5, right_pos=.5)
        else:
            skill.together_open_gripper()
        navigation = session.tools("navigation", robot="robot")
        oven = perception.read("actor/oven/pose")
        handle = self.assets["oven"].for_env(session.env_id).model["door_grasps"]["upper"]
        handle_grasp = {"arm": "right", "contact_point_id": handle["front_contact_id"]}
        floor = perception.read("robot/robot/chassis/pose")[:, 2]
        table = perception.read("actor/table/pose")
        service = station(oven, (-.08, -.75), 90., floor) if lookie else self.frontal_station(oven, oven[:, :2], floor, self.oven_standoff)
        pickup = self.frontal_station(table, perception.read(f"actor/{self.payload}/pose")[:, :2], floor, .665 if lookie else self.pickup_standoff)
        if not lookie:
            chassis = Pose(perception.read("robot/robot/chassis/pose"))
            shoulder = Pose(perception.read("robot/robot/link/fl_base_link/pose")).rebase(to_coord=chassis)
            pickup[:, :2] -= shoulder.p[:, 1:2] * Pose(pickup).R[:, :2, 1]
        if self.carry_beside_oven and not lookie:
            # Both docks share one approach lane. The left arm picks to the left of the oven.
            oven_frame = Pose(oven)
            half_width = self.assets["oven"].for_env(session.env_id).bbox[1, 0].to(oven) * self.oven_scale
            pan_width = self.assets[self.payload].for_env(session.env_id).bbox[1, 0].to(oven)
            service[:, :2] = pizza_service_xy(service, oven_frame, half_width, pan_width, shoulder.p[:, 1])
            axis = oven_frame.R[:, :2, 0]
            pickup[:, :2] += axis * ((service[:, :2] - pickup[:, :2]) * axis).sum(-1, keepdim=True)
        if self.carry_beside_oven and not lookie:
            names = perception.describe("robot")["joint_names"]
            left_arm = [names.index(f"fl_joint{i}") for i in range(1, 7)]
            left_home = perception.read("robot/robot/qpos")[:, left_arm].clone()
        if narrow_exit and self.frame_station:
            # Already on the service lane. Straighten once and drive to pickup.
            facing = pickup.clone()
            facing[:, :2] = chassis.p[:, :2]
            navigation.move_to_pose(target_pose=facing, turn_in_place=True)
            parked = Pose(perception.read("robot/robot/chassis/pose"))
            navigation.move_by_displacement(x=((pickup[:, :2] - parked.p[:, :2]) * parked.R[:, :2, 0]).sum(-1))
        else:
            self.approach_front(navigation, perception, pickup, holonomic=lookie)
        cavity = self.cavity_bounds[session.env_id].to(oven)
        def shelf_pose(lateral, depth, height, rotation=(180., 0., 0.)):
            local = Pose.identity(device=oven.device).add_rotation(cavity.new_tensor(rotation).deg2rad())
            local.p = torch.stack((torch.as_tensor(lateral).to(cavity), cavity[0, 1] + depth, cavity[0, 2] + height))
            return local.rebase(from_coord=Pose(oven))[:]
        def track(arm, target, speed, acceleration):
            track_wrist(skill, arm, target, speed, acceleration)
        # Grasp and retract the load before driving to the oven.
        if lookie:
            entry = shelf_pose(cavity[0, 0] + .10, -.08, .10)
            target = shelf_pose(cavity[0, 0] + .10, .05, .04)
        else:
            lateral = cavity[:, 0].mean() if self.require_rack else -.10
            target = shelf_pose(lateral, (cavity[1, 1] - cavity[0, 1]) * self.shelf_depth_fraction, 0., (175., 25., 95.))
        def handle_target():
            contact = skill.get_grasp_pose("oven", plan=False, **handle_grasp)
            if lookie:
                wrist = Pose(contact).add_rotation((-math.pi/6, 0., 0.), coord=Pose(oven))
                contact[:, 3:] = self.reverse_jaw_roll(wrist).q
                return contact
            side = index_points(perception.read("actor/oven/point/contact/env"), (slice(None), handle["contact_id"]))
            return handle_gripper_pose(contact, side, oven, perception.read("robot/robot/link/fr_base_link/pose"))

        self.pick_payload(session, skill, perception, table, track, pickup, lookie)
        if narrow_exit:
            # Tuck the pan while the free arm approaches the handle. Leave room for the drive.
            hand = Pose(skill.get_tcp_pose(arm="left"))
            standby = Pose(handle_target()).add_bias((0., -.19, .03), coord=Pose(oven))
            skill.move_both_to_pose(left_target_pose=hand.add_bias((-.055, 0., 0.), coord=Pose(pickup))[:],
                                    right_target_pose=standby[:])
        if lookie:
            navigation.move_to_pose(target_pose=torch.cat((service[:, :3], pickup[:, 3:]), dim=-1))
            service[:, :3] = perception.read("robot/robot/chassis/pose")[:, :3]
            navigation.move_to_pose(target_pose=service)
        else:
            chassis = Pose(perception.read("robot/robot/chassis/pose"))
            if self.carry_beside_oven:
                travel = ((service[:, :2] - chassis.p[:, :2]) * chassis.R[:, :2, 0]).sum(-1)
                navigation.move_by_displacement(x=travel)
            else:
                load = Pose(perception.read(f"actor/{self.payload}/pose")).rebase(to_coord=chassis)
                hull = self.payload_vertices[session.env_id].to(load.p)
                held = Pose(skill.get_tcp_pose(arm="left")).rebase(to_coord=chassis)
                handle_point = index_points(perception.read("actor/oven/point/contact/env"), (slice(None), handle["front_contact_id"]))
                depth = Pose(handle_point).rebase(to_coord=Pose(service)).p[:, 0]
                nose = load.p[:, 0] + (hull @ load.R[:, 0, :, None]).amax(dim=1).squeeze(-1)
                held.p[:, 0] -= (nose - depth + .04).clamp_min(0.)
                track("left", held.rebase(from_coord=chassis)[:], .5, .8)
                self.approach_front(navigation, perception, service, staging_distance=.57, align_transit=False)
        load_position = perception.read(f"actor/{self.payload}/pose")[:, :3]
        box = self.assets[self.payload].for_env(session.env_id).bbox.to(load_position)
        if ((load_position - skill.get_tcp_pose(arm="left")[:, :3]).norm(dim=-1) > (box[1] - box[0]).norm()).any():
            raise RuntimeError(f"{self.payload} left the gripper during the drive to the oven")
        contact = handle_target()
        if not lookie:
            # The pizza approach already starts with both grippers half open.
            if self.aloha_expert and not narrow_exit:
                skill.open_gripper(arm="right", pos=.5)
            elif not self.aloha_expert:
                skill.command_gripper(arm="right", command=.031, unit="device", hold=.35)
        if lookie:
            approach = Pose(contact).add_bias((-.04, 0., 0.))[:]
            skill.move_to_pose(arm="right", planning_group="right_arm", target_pose=approach)
            skill.follow_path(arm="right", planning_group="right_arm", target_pose=contact,
                              steps=4, max_velocity=.5, max_acceleration=.8)
        else:
            for waypoint in choose_handle_approach(skill, contact).unbind(1):
                skill.move_to_pose(arm="right", target_pose=waypoint)
        skill.close_gripper(arm="right")
        index = perception.describe_actor("oven")["joint_names"].index(handle["joint_name"])
        wrist = Pose(skill.get_tcp_pose(arm="right"))
        move_door = upper_door_motion(skill, perception, index, handle_grasp, wrist, lookie,
                                      step_degrees=6 if narrow_exit else 4)
        if not lookie:
            move_door(.2)
            if not self.carry_beside_oven:
                # The bread setup shares the outward pull with the chassis.
                forward = Pose(perception.read("robot/robot/chassis/pose")).R[:, :, 0]
                pull = ((wrist.p - skill.get_tcp_pose(arm="right")[:, :3]) * forward).sum(-1).clamp(0., .06)
                navigation.move_by_displacement(x=-pull)
            if not self.carry_beside_oven:
                parked_left = skill.get_tcp_pose(arm="left").clone()
        move_door(1. if lookie else self.oven_open_fraction)
        if lookie:
            height = index_points(perception.read(f"actor/{self.payload}/point/functional/env"), (slice(None), 0, 2))
            skill.move_both_to_pose(right_target_pose=skill.get_tcp_pose(arm="right"), left_target_pose=skill.move_by_displacement(
                arm="left", z=entry[:, 2] - height, execute=False))
        def move_left(tcp):
            if not lookie:
                return skill.move_to_pose(arm="left", target_pose=tcp)
            distance = (tcp[:, :3] - skill.get_tcp_pose(arm="left")[:, :3]).norm(dim=-1).max()
            return both.follow_path(target_pose=tcp, steps=max(1, math.ceil(float(distance) / .02)))
        if self.carry_beside_oven and not lookie:
            self.clear_prep_counter(session, skill, perception, Pose(oven))
        if lookie:
            approach = []
            for point in (entry, target):
                tcp = skill.get_place_pose(self.payload, point, arm="left", functional_point_id=0, constrain="frame", pre_dis=0.)
                move_left(tcp)
                approach.append(tcp)
        elif self.carry_beside_oven:
            self.feed_pizza(session, skill, perception, Pose(oven))
        else:
            approach = load_oven_shelf(move_left, skill, perception, target, Pose(oven), self.payload_vertices[session.env_id], actor=self.payload)
        release_opening = .5 if self.aloha_expert else .48
        skill.open_gripper(arm="left", pos=release_opening if narrow_exit else 1.)
        if narrow_exit:
            self.seat_pizza(session, skill, perception, Pose(oven))
            skill.open_gripper(arm="left")
        else:
            for tcp in reversed(approach[:-1]):
                move_left(tcp)
        if lookie:
            move_left(skill.move_by_displacement(arm="left", y=.28, execute=False))
        elif self.carry_beside_oven:
            # Ease through two half-strokes on the same clear return path.
            current = perception.read("robot/robot/qpos")[:, left_arm]
            midpoint = torch.lerp(current, left_home, .5)
            travel = (midpoint - current).abs().amax().item()
            dt = self.cfg.physics_dt * self.cfg.decimation
            ticks = max(2, 1 + math.ceil(travel / (1.4 * dt)))
            skill.move_arm_joints(joints=left_arm, targets=midpoint[:, None], ticks=ticks)
            skill.move_arm_joints(joints=left_arm, targets=left_home[:, None], ticks=ticks)
        else:
            move_left(parked_left)
            navigation.move_by_displacement(x=pull)
        # Close only after the released load rests inside without help from the door.
        scene.wait(steps=30)
        if not self._payload_stowed(self.check_observation(session)).all():
            raise RuntimeError(f"{self.payload} did not stay on an upper-oven support after withdrawing the gripper")
        move_door(0.)
        if not lookie:
            release_oven_handle(skill, oven, opening=.5 if self.aloha_expert else .72,
                                straight_retreat=not self.carry_beside_oven)
        skill.open_gripper(arm="right")
        if lookie:
            skill.move_by_displacement(arm="right", z=.05, move_axis="arm")
        scene.wait(steps=60)
    def _payload_stowed(self, observation):
        relative = Pose(observation.read(f"actor/{self.payload}/pose")).rebase(to_coord=Pose(observation.read("actor/oven/pose")))
        inside = []
        for env, rotation, offset in zip(observation.env_ids, relative.R, relative.p):
            points = self.payload_vertices[env].to(offset) @ rotation.T + offset
            inside.append(loaf_on_oven_support(points, self.oven_cavities[env].to(points), self.cavity_bounds[env].to(points), rack_only=self.require_rack))
        return torch.stack(inside)
    def _stowed_and_parked(self, observation):
        angle, _ = joint_state(observation, "oven", "j01_door_hinge_02")
        velocity = observation.read("robot/robot/chassis/velocity")
        stopped = (velocity[:, :2].norm(dim=-1) < .015) & (velocity[:, 5].abs() < .03)
        return self._payload_stowed(observation) & (angle.abs() <= math.radians(5)) & stopped

    def _finished(self, observation):
        return (self._stowed_and_parked(observation)
                & (gripper_opening(observation, "robot", "left") >= .9).all(-1)
                & (gripper_opening(observation, "robot", "right") >= .9).all(-1))
    @cached_property
    def check(self):
        return Check(name=self.source_task, initial_state="loading", process_nodes=(
            CheckNode(name="loading", targets=(FINISH,), transitions={FINISH: self._finished}),))
