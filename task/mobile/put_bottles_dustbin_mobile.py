"""Deliver one bottle with each arm to a floor bin to the left of the pickup station."""
import math
from functools import cached_property

import torch
from plugin.check import Check, CheckNode, FINISH
from plugin.randomizer.scene import resolve_place
from roboevolve.utils.pose import Pose
from task.mobile.base_mobile_task import FrontPickupPose, MobileTask
from task.registry import task


@task("mobile.put_bottles_dustbin_mobile", category="mobile")
class PutBottlesDustbinMobileTask(MobileTask):
    source_task = "put_bottles_dustbin_mobile"
    robot_pose_profile = source_task
    aloha_expert = True
    success_criteria_version = 4
    pickup_distance = .72
    bin_standoff = .44

    def __init__(self, **options):
        options.pop("chassis_goal", None)
        options.setdefault("robot_name", "aloha-agilex-mobile")
        if options["robot_name"] == "lookie_neo_gripper":
            options.setdefault("drive_profile", "manipulation")
        self.follow_table = options.get("robot_pose") is None
        self.front_station = options["robot_name"] == "aloha-agilex-mobile"
        self.first_id = options.pop("first_id", 13)
        self.second_id = options.pop("second_id", 16)
        options.pop("third_id", None)  # Accepted by historical dustbin configurations.
        super().__init__(**options)
        self.cfg.physics_dt, self.cfg.decimation = 1/240, 4

    def architecture(self):
        self.setup_table()
        self.bottles = ("first_bottle", "second_bottle")
        layout = self.env_builder.scene_layout
        view = layout.observation()
        table = view.read("layout/actor/table/pose").clone()
        envs = tuple(range(len(table)))
        if self.front_station:
            table[:, 1] += .71
            layout.execute(resolve_place(view, self.asset_resources, (("actor", "table", Pose(table)),), env_ids=envs))
        positions = (-.195, .195) if self.front_station else (-.255, -.01)
        if self.robot_name == "lookie_neo_gripper":
            positions = (-.3225, .0575)
        for name, requested, center in zip(self.bottles, (self.first_id, self.second_id), positions):
            models = self.sample_models(requested, "001_bottle")
            placement = FrontPickupPose(
                on="table", x=center, spread=.04 if self.front_station else .035,
                depth_scale=.75 if self.front_station else 1., randomize=self.randomize,
                yaw=(-.18, .18) if self.randomize else (0., 0.), clearance=.002, z_offset=.002)
            self.add_asset(name, "001_bottle", models, placement=placement)
        # The two bottles share one episode stream, in the same order as live resets.
        if hasattr(self, "episode_ids"):
            pair = tuple(("actor", obj.name, pose) for obj, pose in self.placements.items())
            layout.execute(resolve_place(layout.observation(), self.asset_resources, pair,
                                         env_ids=envs, **self.layout_keys(envs)))
        low, _ = self.assets["table"].bounds(table)
        paths = [f"011_dustbin/{model}" for model in self.sample_models(0, "011_dustbin")]
        self.assets["dustbin"] = self.asset_resources.describe_actor("rigid", paths)
        bin_pose = table.clone()
        if self.front_station:
            view = layout.observation()
            center = sum(view.read(f"layout/actor/{name}/pose")[:, :2] for name in self.bottles) / 2
            floor = view.read("layout/robot/robot/pose")[:, 2]
            depth = torch.stack([entry.bbox[1, 1] - entry.bbox[0, 1] for entry in self.assets["dustbin"].entries]).to(table)
            self.station_floor, self.bin_depth = floor, depth
            start, bin_pose = self._bottle_stations(table, center, floor, depth)
            if self.follow_table:
                layout.execute(resolve_place(view, self.asset_resources, (("robot", "robot", start),), env_ids=envs))
        elif self.robot_name == "lookie_neo_gripper":
            bin_width = -torch.stack([entry.bbox[0, 1] for entry in self.assets["dustbin"].entries]).to(table)
            bin_pose[:, :2] = torch.stack((low[:, 0] - bin_width - .065, table[:, 1] - .30), dim=-1)
        else:
            bin_pose[:, :2] = torch.stack((table[:, 0] - .635, low[:, 1] - .335), dim=-1)
        bin_pose[:, 2] = 0.
        if self.robot_name != "aloha-agilex-mobile":
            bin_pose[:, 3:] = bin_pose.new_tensor((0., 0., 2**-.5, 2**-.5))
        self.create_actor(type="rigid", name="dustbin", res_path=paths, pose=Pose(bin_pose),
                          configure_prim=self.configure_bin)
        self.vertices = {name: self.collision_vertices(name) for name in self.bottles}
        if self.follow_table and not self.front_station:
            view = layout.observation()
            base = view.read("layout/robot/robot/pose").clone()
            if self.robot_name == "lookie_neo_gripper":
                base[:, :2] += table[:, :2]
            else:
                pickup_y = view.read("layout/actor/second_bottle/pose")[:, 1] - table[:, 1]
                base[:, 1] += (pickup_y + .36).clamp_min(0.)
            layout.execute(resolve_place(view, self.asset_resources, (("robot", "robot", Pose(base)),), env_ids=tuple(range(len(base)))))

    def place_episode(self, session):
        super().place_episode(session)
        if self.front_station:
            perception = session.tools("perception")
            table = perception.read("actor/table/pose")
            center = sum(perception.read(f"actor/{name}/pose")[:, :2] for name in self.bottles) / 2
            ids = list(session.env_ids)
            start, bin_pose = self._bottle_stations(
                table, center, self.station_floor[ids].to(table), self.bin_depth[ids].to(table))
            bin_pose[:, 2] = 0.
            robots = {"robot": start} if self.follow_table else {}
            result = session.tools("interaction").place_objects(actors={"dustbin": Pose(bin_pose)}, robots=robots)
            if not result:
                raise RuntimeError(f"Bottle station placement rejected: {result.reason}")

    def prepare_episode_scene(self, session):
        session.scene.wait(steps=12 if self.robot_name == "aloha-agilex-mobile" else 60)
        self.place_on_collisions(session, self.vertices, clearance=.004)
        session.scene.wait(steps=5)

    def run_episode(self, session):
        lookie = self.robot_name == "lookie_neo_gripper"
        agilex = self.robot_name == "aloha-agilex-mobile"
        skill, perception, scene = self.start(session, settle_steps=0, max_attempts=6 if lookie else 3,
                                             planning_group="both_arms" if lookie else None)
        navigation = session.tools("navigation", robot="robot")
        table = perception.read("actor/table/pose")
        start = perception.read("robot/robot/chassis/pose").clone()

        def retract_wrists(back, up):
            bias = -back * Pose(perception.read("robot/robot/chassis/pose")).R[:, :, 0]
            bias[:, 2] += up
            skill.move_both_to_pose(
                left_target_pose=Pose(skill.get_tcp_pose(arm="left")).add_bias(bias, coord="world")[:],
                right_target_pose=Pose(skill.get_tcp_pose(arm="right")).add_bias(bias, coord="world")[:])

        if agilex:
            retract_wrists(.14, .07)
        center = (perception.read("actor/first_bottle/pose")[:, :2] + perception.read("actor/second_bottle/pose")[:, :2]) * .5
        pickup = self.frontal_station(table, center, start[:, 2], self.pickup_distance if agilex else .73)
        if agilex and self.follow_table:
            self.drive_straight_to(navigation, perception, pickup)
        else:
            self.approach_front(navigation, perception, pickup, holonomic=lookie)
        skill.together_open_gripper()
        base = Pose(perception.read("robot/robot/chassis/pose")).to_transformation_matrix()
        bin_pose = perception.read("actor/dustbin/pose")
        goal = perception.read("robot/robot/chassis/pose").clone()
        goal[:, :2] = bin_pose[:, :2] + goal.new_tensor((.61, -.455))
        goal[:, 3:] = goal.new_tensor((0., 0., .93969262, .34202014))
        low, high = self.assets["dustbin"].bounds(bin_pose, env_ids=(session.env_id,))
        rim = None
        bin_entry = self.assets["dustbin"].for_env(session.env_id)
        if agilex:
            goal, rim = self.front_bin_dock(goal, bin_pose, bin_entry)
        placement = "auto" if agilex else "frame"
        release_height, approach = (.025, .035) if agilex else (.04, .10)
        targets, grasps = {}, []
        if lookie:
            # Solve both frontal poses together so the waist can position both wrists.
            left, right = (self.front_tcp(perception, name, body_contacts=4) for name in self.bottles)
            skill.approach_paired_grasps(left_target_pose=left[:], right_target_pose=right[:])
            skill.together_close_gripper()
            def bottle_heights():
                return torch.stack([perception.read(f"actor/{name}/pose")[:, 2] for name in self.bottles])
            rest_height = bottle_heights()
            def lift_path(arm):
                path = skill.get_tcp_pose(arm=arm)[:, None].repeat(1, 8, 1)
                path[..., 2] += torch.linspace(.0125, .10, 8, device=path.device)
                return path
            skill.follow_paired_path(left_path=lift_path("left"), right_path=lift_path("right"))
            rise = bottle_heights() - rest_height
            if (rise < .05).any():
                raise RuntimeError(f"Both bottles must clear the table before driving, measured lifts (m) {rise.flatten().tolist()}")
        else:
            center, spacing = self.bin_placement_preview(agilex, bin_pose, goal, low, high, rim, bin_entry)
            for name, arm in zip(self.bottles, ("left", "right")):
                target = Pose.from_matrix(Pose(goal).to_transformation_matrix() @ torch.linalg.solve(
                    base, Pose(perception.read(f"actor/{name}/pose")).to_transformation_matrix()))[:]
                points = self.vertices[name][session.env_id].to(target) @ Pose(target).R[0].T
                target[:, :2] = center - (points.amin(0) + points.amax(0))[:2]/2
                target[:, :2] += spacing if arm == "left" else -spacing
                target[:, 2] = high[:, 2] + release_height - points[:, 2].amin()
                targets[name] = target
                preview = Pose.from_matrix(base @ torch.linalg.solve(Pose(goal).to_transformation_matrix(),
                    Pose(target).to_transformation_matrix()))[:]
                grasp = dict(actor=name, arm=arm, pre_grasp_dis=.08, verify_approach=True,
                             **self.front_grasp(session, perception, name, body_contacts=4))
                if agilex:
                    grasp.update(grasp_dis=-.025, continuation={"place": {
                        "target_pose": preview, "constrain": placement, "functional_point_id": None,
                        "pre_dis_axis": (0., 0., -1.), "pre_dis": approach, "dis": 0.}})
                grasps.append(grasp)
            skill.dual_pick(first=grasps[0], second=grasps[1], lift=.12)
        if agilex:
            retract_wrists(.19, .015)
            navigation.move_by_displacement(yaw=math.pi / 2, turn_in_place=True)
            self.drive_straight_to(navigation, perception, goal)
        else:
            aisle = pickup.clone()
            aisle[:, :2] = goal[:, :2]
            navigation.move_to_pose(target_pose=aisle)
            goal[:, :3] = perception.read("robot/robot/chassis/pose")[:, :3]
            navigation.move_to_pose(target_pose=goal)
        if agilex or lookie:
            chassis = Pose(perception.read("robot/robot/chassis/pose")).R
            near_center = (low[:, :2] + high[:, :2])/2 - .08 * chassis[:, :2, 0]
            bin_length = Pose(bin_pose).R[:, :2, 0]
            opening = None
            if agilex:
                near_center = bin_pose[:, :2]
                opening = self.bin_opening_target(bin_entry, rim - near_center)
            left, right = (self.bottle_release_wrist(perception.read(f"actor/{name}/pose"),
                skill.get_tcp_pose(arm=arm), self.vertices[name][session.env_id], side, near_center, bin_length, high[:, 2], opening)
                for name, arm, side in zip(self.bottles, ("left", "right"), (-1., 1.)))
            skill.move_both_to_pose(left_target_pose=left, right_target_pose=right)
            skill.together_open_gripper()
            retract_wrists(0., .12)
        else:
            place = dict(constrain=placement, functional_point_id=None, pre_dis_axis=(0., 0., -1.), pre_dis=approach, dis=0.)
            for name, arm in zip(self.bottles, ("left", "right")):
                skill.place(name, targets[name], arm=arm, **place, retreat={"z": .15})
        scene.wait(steps=60)

    @staticmethod
    def bottles_inside(observation, names, vertices, bin_asset):
        """Check each collision hull against the bin interior in its own frame."""
        envs = observation.env_ids
        frame = Pose(observation.read("actor/dustbin/pose")).to_transformation_matrix()
        bounds = torch.stack([bin_asset.for_env(env).bbox for env in envs]).to(frame)
        low = bounds[:, 0] + bounds.new_tensor((0.03, 0.03, 0.013))
        high = bounds[:, 1] - bounds.new_tensor((0.03, 0.03, 0.005))
        inside = torch.ones(len(envs), dtype=torch.bool, device=frame.device)
        for name in names:
            bottle = Pose(observation.read(f"actor/{name}/pose")).to_transformation_matrix()
            relative = torch.linalg.solve(frame, bottle)
            for row, env in enumerate(envs):
                points = vertices[name][env].to(frame) @ relative[row, :3, :3].T + relative[row, :3, 3]
                inside[row] &= ((points >= low[row]) & (points <= high[row])).all()
        return inside

    def _delivered(self, observation):
        inside = self.bottles_inside(observation, self.bottles, self.vertices, self.assets["dustbin"])
        velocity = observation.read("robot/robot/chassis/velocity")
        return (inside & (velocity[:, :2].norm(dim=-1) < .015)
                & (velocity[:, 5].abs() < .03))

    @cached_property
    def check(self):
        return Check(name=self.source_task, initial_state="delivering", process_nodes=(
            CheckNode(name="delivering", targets=(FINISH,), transitions={FINISH: self._delivered}),))

    @staticmethod
    def configure_bin(prim, stage):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
        from roboevolve.scene.actor import configure_body

        configure_body(prim, stage, fixed=True)
        # The tapered bin's bottom is a thin convex mesh. Preserve its contact height
        # and overlap its wall seams with a solid analytic floor on the same rigid body.
        floor = next(p for p in Usd.PrimRange(prim) if p.GetName() == "ConvexPart_00000")
        body = next(p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI))
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide],
                                  useExtentsHint=False, ignoreVisibility=True)
        bounds = cache.ComputeRelativeBound(floor, prim).ComputeAlignedRange()
        size, center = bounds.GetSize(), bounds.GetMidpoint()
        thickness = size[2]
        size += Gf.Vec3d(2 * thickness, 2 * thickness, thickness)
        center[2] -= thickness / 2
        slab = UsdGeom.Cube.Define(stage, body.GetPath().AppendChild("BinFloorCollision"))
        xf = UsdGeom.XformCache()
        relative = xf.GetLocalToWorldTransform(prim) * xf.GetLocalToWorldTransform(body).GetInverse()
        slab.CreateSizeAttr(1.)
        slab.MakeMatrixXform().Set(Gf.Matrix4d().SetScale(size) * Gf.Matrix4d().SetTranslate(center) * relative)
        slab.MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(slab.GetPrim())
        UsdPhysics.CollisionAPI(floor).CreateCollisionEnabledAttr(False)
        for collider in Usd.PrimRange(prim):
            if collider.HasAPI(UsdPhysics.CollisionAPI):
                collider.CreateAttribute("mjc:priority", Sdf.ValueTypeNames.Int).Set(1)
                collider.CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set([.008, 1.])

    def _bottle_stations(self, table, bottles, floor, bin_depth):
        pickup = Pose(self.frontal_station(table, bottles, floor, self.pickup_distance))
        start = pickup.add_bias((-1.16, 0., 0.))
        bin_pose = pickup.clone()
        bin_pose.p[:, :2] += (bin_depth / 2 + self.bin_standoff + .03)[:, None] * pickup.R[:, :2, 1]
        return start, bin_pose[:]

    @staticmethod
    def front_bin_dock(chassis, bin_pose, entry):
        """Park square to the bin's long side, centered between both release points."""
        front = Pose(bin_pose).R[:, :2, 1]
        half_depth = (entry.bbox[1, 1] - entry.bbox[0, 1]).to(chassis) / 2
        center = bin_pose[:, :2]
        return MobileTask.frontal_station(bin_pose, center, chassis[:, 2], half_depth + PutBottlesDustbinMobileTask.bin_standoff), center - .5 * half_depth * front

    @staticmethod
    def bin_placement_preview(agilex, bin_pose, goal, low, high, rim, entry):
        axes = Pose(bin_pose).R[:, :2]
        if rim is not None:
            return rim, -.25 * (entry.bbox[1, 0] - entry.bbox[0, 0]).to(goal) * axes[:, :, 0]
        spacing = -.08 * axes[:, :, 0] + .055 * axes[:, :, 1] if agilex else .13 * Pose(goal).R[:, :2, 1]
        return (low[:, :2] + high[:, :2]) / 2, spacing

    @staticmethod
    def bin_opening_target(entry, toward_rim):
        half_size = (entry.bbox[1, :2] - entry.bbox[0, :2]) / 2
        return half_size, torch.nn.functional.normalize(toward_rim, dim=-1)

    @staticmethod
    def bottle_release_wrist(held, wrist, hull, side, center, axis, height, opening):
        held = Pose(held)
        hull = hull.to(held.p)
        width = (hull[:, :2].amax(0) - hull[:, :2].amin(0)).max()
        surface = hull @ held.R[0].T + held.p
        center_xy = (surface.amin(0) + surface.amax(0))[:2] / 2
        aim, spacing = center, width
        if opening is not None:
            half_size, toward_rim = opening
            # Keep a full bottle diameter between the bottle wall and the near rim.
            inset = 1.5 * width
            aim = center + (half_size[1].to(width) - inset) * toward_rim.to(center)
            spacing = half_size[0].to(width) / 2
        xy = aim + side * spacing * axis - center_xy
        offset = torch.cat((xy, height[:, None] + .035 - surface[:, 2].min()), dim=-1)
        return Pose(wrist).add_bias(offset, coord="world")[:]
