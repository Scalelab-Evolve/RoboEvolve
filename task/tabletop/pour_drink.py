"""Pour a measured drink into a cup and return the bottle to the table."""
from roboevolve.engine.physics.particles.vessel_occupancy import contains, prepare_vessel_profile
import math
from functools import cached_property
from pathlib import Path

import torch
from plugin.check import Check, CheckNode, FINISH
from plugin.randomizer.declarations import episode_generators
from roboevolve.interface import PlaceScene
from roboevolve.observation.utils.values import index_points
from roboevolve.utils.pose import Pose, math_utils
from task.registry import task
from task.tabletop import TabletopTask


@task("tabletop.pour_drink", category="tabletop")
class PourDrinkTask(TabletopTask):
    use_tabletop_collider = True
    source_task = "pour_drink"
    robot_pose_profile = source_task
    aloha_expert = True
    success_criteria_version = 3
    _topple_streak = None
    initial_volume_ml, minimum_poured_ml = 250., 150.
    placement_tolerance, upright_dot, support_tolerance = .16, .85, .02
    bottle_x, bottle_y, cup_x, cup_y = (.045, .255), (.045, .175), (.045, .155), (.025, .105)
    bottle_yaw, cup_yaw = .15, math.pi
    vessel_names = {
        "bottle_cola": "cola bottle", "bottle_oolong": "oolong tea bottle",
        "bottle_fenta": "soda bottle", "bottle_sprite": "lemon-lime soda bottle",
        "cup_nescafe": "coffee mug", "cup_glass": "glass cup",
    }

    @staticmethod
    def _operation_domain(plane, bounds, scale, base, vessel_radius):
        """Env-local union of the support polygons and both arms' working envelope (m)."""
        xy = torch.stack([torch.stack([bounds[:, i, 0], bounds[:, j, 1]], -1)
                          for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))], 1) * scale[:, None, :2]
        corners = torch.cat((xy, torch.zeros_like(xy[..., :1])), -1) @ plane.R.transpose(1, 2) + plane.p[:, None]
        # Allow for bottle rotation and the outgoing liquid stream.
        pad = vessel_radius + .25
        lower = torch.minimum(corners.amin(1), base - base.new_tensor((1., 1., 0.))) - pad
        upper = torch.maximum(corners.amax(1), base + base.new_tensor((1., 1., 1.8))) + pad
        return lower.amin(0).tolist(), upper.amax(0).tolist()

    def __init__(self, **options):
        if options.pop("stop_on_topple", False):
            self._topple_streak = {}
        self.bottle_id, self.cup_id = options.pop("bottle_id", 0), options.pop("cup_id", 0)
        self.liquid_material = options.pop("liquid_material", "low_viscosity_blue")
        default_look = "container" if self.liquid_material == "low_viscosity_blue" else None
        self.liquid_appearance = options.pop("liquid_appearance", default_look)
        self.fluid_initialization_mode = options.pop("fluid_initialization_mode", "auto")
        self.fluid_solver = options.pop("fluid_solver", "lambdasim_df_sph")
        self.fluid_max_cached_neighbors = options.pop("fluid_max_cached_neighbors", None)
        self.fluid_stagnation_patience = options.pop("fluid_stagnation_patience", None)
        if options.get("robot_name", "aloha-agilex") == "aloha-agilex":
            options.setdefault("arm_profile", "pour_drink")
        super().__init__(**options)
        if self.robot_name == "aloha-agilex":
            if not options.get("table"):
                self.table_options["random_pose"] = self.random_pose(y=.16)  # desk/0 front edge at Y = -.28
        elif self.robot_name == "lookie_neo_gripper":
            self.cup_y = (-.01, .06)

    def instruction_fields(self, env_id):
        fields = {}
        for actor in ("bottle", "cup"):
            model = self.assets[actor].for_env(env_id).model
            source = Path(model.get("provenance", {}).get("source_usd", "")).stem
            fields[actor] = self.vessel_names.get(source, actor)
        return fields

    def _sample_vessel_poses(self, pose_seed, layout, *, episode_ids=None):
        """One draw per slot chooses the arm and both reachable placement ranges."""
        if not self.randomize:
            samples = torch.full((self.asset_num_envs, 7), .5)
        elif episode_ids is not None:
            _, generators = episode_generators(self.replay_key, episode_ids, self.asset_num_envs)
            samples = torch.stack([torch.rand(7, generator=g) for g in generators])
        else:
            generator = torch.Generator().manual_seed(pose_seed)
            samples = torch.rand(self.asset_num_envs, 7, generator=generator)
        side = torch.where(samples[:, 0] < .5, -1., 1.)
        plane = Pose(layout.read("layout/actor/table/surface_pose"))
        table = Pose(layout.read("layout/actor/table/pose"))
        table_top = layout.read("layout/actor/table/bbox")[:, 1, 2] * layout.read("layout/actor/table/scale")[:, 2]
        clearance = (table_top - plane.rebase(to_coord=table).p[:, 2]).clamp_min(0.) + .002
        bottle_x, bottle_y, cup_x, cup_y = self.bottle_x, self.bottle_y, self.cup_x, self.cup_y
        if self.robot_name == "aloha-agilex":
            # The left and right grips have different reach at full tilt.
            # Each row stores bottle X/Y and cup X/Y, in meters from the base.
            layouts = samples.new_tensor((
                ((.075, .180), (.685, .780), (.055, .135), (.675, .765)),
                ((.105, .205), (.685, .754), (.012, .061), (.675, .729)),
            ))
            bottle_x, bottle_y, cup_x, cup_y = layouts[(side > 0).long()].permute(1, 2, 0)
            # Y measures forward reach from the base; X separates the vessels.
            frame = Pose(layout.read("layout/robot/robot/pose")).add_rotation((0., 0., -math.pi/2))
            frame.p[:, 2] = plane.p[:, 2]
        else:
            frame = plane.add_bias((0., -.25 if self.robot_name == "lookie_neo_gripper" else -.17, 0.))
        poses = {}
        for name, x, y, yaw, columns, sign in (
                ("bottle", bottle_x, bottle_y, self.bottle_yaw, (1, 2, 3), side),
                ("cup", cup_x, cup_y, self.cup_yaw, (4, 5, 6), -side)):
            bottom = self._vessel_bottom[name].to(clearance)
            position = torch.stack((sign * (x[0] + (x[1] - x[0]) * samples[:, columns[0]]),
                                   y[0] + (y[1] - y[0]) * samples[:, columns[1]],
                                   clearance - bottom), dim=-1)
            angle = (2 * samples[:, columns[2]] - 1) * yaw
            quaternion = math_utils.quat_from_euler_xyz(torch.zeros_like(angle), torch.zeros_like(angle), angle)
            poses[name] = Pose(torch.cat((position, quaternion), dim=-1)).rebase(from_coord=frame)
        return poses

    def resample_episode_poses(self, pose_seed: int) -> tuple[str, ...]:
        """Reposition the resident batch before settling, preserving assets and the original seed."""
        if not self.randomize:
            return ()
        layout = self.env_builder.scene_layout
        world = self.env_builder.world
        poses = self._sample_vessel_poses(pose_seed, layout.observation())
        # Place both boundaries before the engine restores the bottle-local liquid.
        placement = PlaceScene(tuple(("actor", name, pose) for name, pose in poses.items()))
        world.place_scene(placement)
        layout.execute(placement)
        world.update_reset_state()
        self.bottle_home = self._home_for_pose(poses["bottle"]).to(world.device)
        return tuple(poses)

    def architecture(self):
        self.setup_table()
        self._vessel_bottom = {}
        for name, category, requested in (("bottle", "125_bottle-opened", self.bottle_id),
                                          ("cup", "126_cup-watertight", self.cup_id)):
            models = self.sample_models(requested, category)
            self.assets[name] = self.asset_resources.describe_actor("rigid", [f"{category}/{model}" for model in models])
            self._vessel_bottom[name] = torch.stack([vertices[:, 2].amin() for vertices in self.collision_vertices(name)])
        layout = self.env_builder.scene_layout.observation()
        plane = Pose(layout.read("layout/actor/table/surface_pose"))
        device = self.env_builder.world.device
        bounds = layout.read("layout/actor/table/surface_bounds").to(plane.p)
        scale = layout.read("layout/actor/table/scale").to(plane.p)
        base = layout.read("layout/robot/robot/pose")[:, :3].to(plane.p)
        self.profiles = {}
        poses = self._sample_vessel_poses(self.asset_seed, layout, episode_ids=getattr(self, "episode_ids", None))
        for name, pose in poses.items():
            info = self.assets[name]
            authoring = {"configure_prim": self._configure_pour_bottle} if name == "bottle" else {}
            self.create_actor(type="rigid", name=name, res_path=[str(entry.path) for entry in info.entries], pose=pose, **authoring)
            self.profiles[name] = prepare_vessel_profile(info, device=device, bake_bottom=name == 'bottle')
            if name == "bottle":
                bottle_scale = self.env_builder.scene_layout.observation().read("layout/actor/bottle/scale")
                self._prepare_bottle_check(info.entries, pose, bottle_scale, device)
        radius = self.bottle_corners.norm(dim=-1).amax().item()
        lower, upper = self._operation_domain(plane, bounds, scale, base, radius)
        solver_options = {
            "neighbor_domain_lower": lower,
            "neighbor_domain_upper": upper,
        }
        if self.fluid_solver == "lambdasim_df_sph":
            solver_options.update(surface_bounds=(lower, upper), open_bottom=True)
            if self.fluid_max_cached_neighbors is not None:
                solver_options["max_cached_neighbors"] = self.fluid_max_cached_neighbors
            if self.fluid_stagnation_patience is not None:
                solver_options["stagnation_patience"] = self.fluid_stagnation_patience
        self.add_fluid("drink", "bottle", volume_ml=self.initial_volume_ml, material=self.liquid_material,
            appearance_material=self.liquid_appearance,
            initialization_mode=self.fluid_initialization_mode, solver=self.fluid_solver, max_dt=1/480 if self.robot_name == "aloha-agilex" else 1/240, boundary_containers=("bottle", "cup"),
            support_surface="table", solver_options=solver_options)

    def _home_for_pose(self, pose):
        return Pose.from_matrix(pose.to_transformation_matrix() @ self._bottle_functional)[:]

    def _prepare_bottle_check(self, entries, pose, scale, device):
        """Bind the authored home and the first rigid functional point for each environment."""
        functional = pose[:].new_tensor([entry.metadata["points"]["functional"][0]["matrix"] for entry in entries])
        self._bottle_functional = functional
        self.bottle_home = self._home_for_pose(pose).to(device)
        # Match the actor point observation's scale before applying the live rigid transform.
        self._bottle_functional_local = (functional[:, :3, 3] * scale.to(functional)).to(device)
        self.bottle_corners = torch.stack([torch.cartesian_prod(*entry.bbox.T) for entry in entries]).to(device)

    def run_episode(self, session):
        # 1. Settle the drink and open both grippers.
        lookie = self.robot_name == "lookie_neo_gripper"
        agilex = self.robot_name == "aloha-agilex"
        skill, perception, scene = self.start(session, settle_steps=30, max_attempts=4 if lookie else 3,
                                             planning_group="both_arms" if lookie else None)
        skill.together_open_gripper()
        bottle_start = perception.read("actor/bottle/pose").clone()
        arm = "left" if bottle_start[0, 0] < 0 else "right"
        home = index_points(perception.read("actor/bottle/point/functional/env"), (slice(None, None, None), 0,)).clone()
        bottle = self.assets["bottle"].for_env(session.env_id)
        source = bottle.model["fluid_container"]
        receiver = self.assets["cup"].for_env(session.env_id).model["fluid_container"]
        # 2. Grasp a pose that can also reach the 125 degree pour, then freeze the held reference.
        goal = skill.get_pour_pose("bottle", "cup", arm=arm, source_geometry=source, receiver_geometry=receiver,
            reference_pose=bottle_start, tilt_degrees=125., mouth_depth_fraction=.25,
            rim_clearance=receiver["pour_clearance"]["full_rim_clearance_m"], target_frame="actor")
        skill.pick("bottle", arm=arm, pre_grasp_dis=.075 if lookie else .1,
            contact_point_id=({"left": 4, "right": 5}[arm] if lookie else None),
            rotate_num={"lookie_neo_gripper": 1, "aloha-agilex": 3}.get(self.robot_name, 10),
            grasp_dis=-.030 if agilex else 0., lift=.08, verify_approach=True,
            continuation={"place": {"target_pose": goal, "constrain": "frame", "pre_dis": 0., "dis": 0.}})
        reference = perception.read("actor/bottle/pose").clone()
        # 3. Bring the bottle mouth inside the rim before the liquid starts to flow.
        target = skill.get_pour_pose("bottle", "cup", arm=arm, source_geometry=source, receiver_geometry=receiver,
            reference_pose=reference, tilt_degrees=75., mouth_depth_fraction=.98,
            rim_clearance=receiver["pour_clearance"]["start_rim_clearance_m"])
        skill.move_to_pose(target_pose=target, arm=arm)
        scene.wait(steps=10)
        # 4. Tilt to 125 degrees from the same held reference and hold while the drink drains.
        target = skill.get_pour_pose("bottle", "cup", arm=arm, source_geometry=source, receiver_geometry=receiver,
            reference_pose=reference, tilt_degrees=125., mouth_depth_fraction=.25,
            rim_clearance=receiver["pour_clearance"]["full_rim_clearance_m"])
        skill.move_to_pose(target_pose=target, arm=arm)
        scene.wait(steps=30)
        # 5. Return the bottle to its original support point and release it.
        skill.place("bottle", home, arm=arm, functional_point_id=0, pre_dis=.08,
                    dis=.01, constrain="free", is_open=True)
        scene.wait(steps=30)

    def _frame(self, pose):
        """Actor translation/rotation without Pose() host syncs on the check path."""
        if isinstance(pose, Pose):
            return pose.p, pose.R
        if isinstance(pose, tuple):
            return pose
        pose = pose if pose.ndim == 2 else pose.unsqueeze(0)
        return pose[:, :3], math_utils.matrix_from_quat(pose[:, 3:])

    def _inside(self, name, particles, pose, envs):
        origin, rotation = self._frame(pose)
        local = torch.einsum("npi,nij->npj", particles - origin[:, None], rotation)
        index = torch.as_tensor(envs, device=particles.device, dtype=torch.long)
        return contains(local, index, self.profiles[name])

    def _poured(self, observation):
        particles = observation.read("actor/drink/particles/env")
        envs = torch.as_tensor(observation.env_ids, device=particles.device, dtype=torch.long)
        if self.bottle_home.device != particles.device:
            self.bottle_home = self.bottle_home.to(particles.device)
            self._bottle_functional_local = self._bottle_functional_local.to(particles.device)
            self.bottle_corners = self.bottle_corners.to(particles.device)
        volume_ml = observation.metadata["actors"]["drink"]["particle_volume_ml"]
        cached = getattr(self, "_particle_volume_ml", None)
        if cached is not volume_ml or self._particle_volume.device != particles.device:
            self._particle_volume_ml = volume_ml
            self._particle_volume = particles.new_tensor(volume_ml)
        bottle, bottle_R = self._frame(observation.read("actor/bottle/pose"))
        cup, cup_R = self._frame(observation.read("actor/cup/pose"))
        in_bottle = self._inside("bottle", particles, (bottle, bottle_R), envs)
        in_cup = self._inside("cup", particles, (cup, cup_R), envs) & ~in_bottle
        volume = self._particle_volume[envs]
        poured = in_cup.sum(-1) * volume
        functional = bottle + torch.einsum("nij,nj->ni", bottle_R, self._bottle_functional_local[envs])
        place_error = (functional[:, :2] - self.bottle_home[envs, :2]).norm(dim=-1)
        plane, plane_R = self._frame(observation.read("actor/table/surface_pose"))
        corners = torch.einsum("nij,nkj->nki", bottle_R, self.bottle_corners[envs]) + bottle[:, None]
        support_error = ((corners - plane[:, None]) * plane_R[:, None, :, 2]).sum(-1).amin(-1).abs()
        upright = (bottle_R[:, :, 2] * plane_R[:, :, 2]).sum(-1)
        # isfinite on MUSA lowers to a host-side boolean multiply; comparison also rejects NaNs.
        finite = (particles.abs() < torch.inf).flatten(1).all(-1)
        success = ((poured >= self.minimum_poured_ml)
                   & (place_error <= self.placement_tolerance) & (upright >= self.upright_dot)
                   & (support_error <= self.support_tolerance) & finite)
        if self._topple_streak is None:
            return success

        base = ((bottle - plane) * plane_R[:, :, 2]).sum(-1)
        mouth = base + upright * self.bottle_corners[envs, :, 2].amax(-1)
        down = (upright.abs() < .25) & (torch.maximum(base, mouth) < .055)
        states = []
        flags = torch.stack((success, down), 1).tolist()
        for env, (done, fell) in zip(observation.env_ids, flags):
            episode = observation.metadata["episode_ids"][env]
            previous, count = self._topple_streak.get(env, (episode, 0))
            if previous != episode:
                count = 0
            count = count + 1 if fell else 0
            self._topple_streak[env] = episode, count
            states.append(FINISH if done else "bottle_toppled" if count >= 6 else None)
        return states

    @cached_property
    def check(self):
        if self._topple_streak is not None:
            return Check(name=self.source_task, initial_state="pouring", process_nodes=(
                CheckNode("pouring", targets=(FINISH, "bottle_toppled"), router=self._poured),
                CheckNode("bottle_toppled", failure=True)))
        return Check(name=self.source_task, initial_state="pouring", process_nodes=(
            CheckNode(name="pouring", targets=(FINISH,), transitions={FINISH: self._poured}),))

    @staticmethod
    def _configure_pour_bottle(prim, stage):
        """Use the clear PET shell for RTX transmission and the enabled meshes for rigid contact."""
        from pxr import Sdf, Usd, UsdPhysics, UsdShade
        from roboevolve.scene.actor import configure_body

        configure_body(prim, stage)
        # These opened PET bottles share a clear shell material and a separate printed label.
        shell = next((UsdShade.Material(part) for part in Usd.PrimRange(prim)
                      if part.IsA(UsdShade.Material) and part.GetName() in {"Material_0", "SuppliedMaterial"}), None)
        if shell and not shell.GetSurfaceOutput("mdl"):
            # Native Mode A resolves the universal preview output, not MDL.
            preview = shell.ComputeSurfaceSource()[0]
            if preview and preview.GetIdAttr().Get() == "UsdPreviewSurface":
                for name, value in (("ior", 1.57), ("opacity", .15), ("roughness", .05)):
                    preview.CreateInput(name, Sdf.ValueTypeNames.Float).Set(value)
            shader = UsdShade.Shader.Define(stage, shell.GetPath().AppendChild("OpticalPET"))
            shader.SetSourceAsset("OmniGlass_Opacity.mdl", "mdl")
            shader.SetSourceAssetSubIdentifier("OmniGlass_Opacity", "mdl")
            shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.57)
            shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput("cutout_opacity", Sdf.ValueTypeNames.Float).Set(.15)
            shader.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(.05)
            shell.CreateSurfaceOutput("mdl").ConnectToSource(shader.CreateOutput("out", Sdf.ValueTypeNames.Token))
        for part in Usd.PrimRange(prim):
            if part.HasAPI(UsdPhysics.CollisionAPI) and not UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Get():
                part.RemoveAPI(UsdPhysics.CollisionAPI)
