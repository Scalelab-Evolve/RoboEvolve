"""Retrieve and meter oil into the loaded skillet, then move it to the burner."""

import json
import math
from functools import cached_property, lru_cache, partial

import torch

from plugin.check import FINISH, CheckNode
from roboevolve.scene.actor import configure_body
from roboevolve.utils.pose import Pose
from task.registry import task

from .base_kitchen_task import BaseKitchenTask
from .common import (
    ASSETS,
    BURNER_SURFACE,
    COOKWARE_BURNER_TOLERANCE,
    COOKWARE_HEIGHT_TOLERANCE,
    COOKWARE_SETTLE_STEPS,
    COOKWARE_TILT_TOLERANCE,
    COUNTER_SURFACE,
    DEFAULT_LIQUID_SOLVER,
    KitchenCheck,
    cookware_released,
    hands_clear,
    optional_field,
    planar,
    rotate_about,
    stable_poses,
    supported,
)


def configure_cookware_grip(prim, stage, *, friction=(0.9, 0.75)):
    from pxr import Usd, UsdPhysics, UsdShade

    configure_body(prim, stage)
    material = UsdShade.Material.Define(stage, prim.GetPath().AppendChild("CookwareContactMaterial"))
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(friction[0])
    physics.CreateDynamicFrictionAttr(friction[1])
    for collider in Usd.PrimRange(prim):
        if collider.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(collider).Bind(material, materialPurpose="physics")


def configure_oil_jug(prim, stage):
    from pxr import Gf, Sdf, Usd

    configure_cookware_grip(prim, stage)
    for shader in Usd.PrimRange(prim):
        tint = shader.GetAttribute("inputs:glass_color")
        if tint:
            tint.Set(Gf.Vec3f(1.0, 1.0, 1.0))
            roughness = shader.GetAttribute("inputs:frosting_roughness")
            if roughness:
                roughness.Set(0.045)
            texture = shader.GetAttribute("inputs:glass_color_texture")
            if texture:
                texture.Set(Sdf.AssetPath())


@task("kitchen.C_fry_meat", category="kitchen")
class FryMeat(BaseKitchenTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    review_view = ((-0.08, 2.15, 2.05), (1.0, 2.19, 0.78))
    instruction_text = (
        "Open the large drawer below the stove and take out the glass oil pitcher. "
        "Pour just enough oil into the skillet on the countertop to coat the bottom around the steak, "
        "about 10.6 mL and within 5 mL of that target. Keep the cutting board flat, the steak "
        "in the skillet, and the skillet in place until the oil has been poured. "
        "Set the pitcher upright on the counter, close the drawer, "
        "then lower the skillet onto the nearer burner. Open both grippers and move them slightly "
        "away so they no longer touch the skillet. Leave the skillet steady with the steak inside."
    )
    oil_actor = None
    local_assets = ASSETS / "rigid/kitchen/cooktop"
    room_asset = ASSETS / "articulation/kitchen/cooktop_room/object.usda"
    drawer_asset = ASSETS / "articulation/kitchen/cooktop_drawer"
    chopping_board_asset = ASSETS / "rigid/kitchen/cooktop_board/object.usda"
    turner_asset = ASSETS / "rigid/kitchen/cooktop_turner/object.usda"
    counter, board_top, stove = 0.79705, 0.81206, 0.84244
    # Environment-local xyz and xyzw, with the steak already in the skillet.
    base_jitter = (0.065, 0.08)
    robot_pose = (0.282062410989, 1.369255525572, 0.015, 0.0, 0.0, -0.695483558492, -0.718542009814)
    board_pose = (1.14, 2.82, 0.79705, 0.0, 0.0, 0.0, 1.0)
    object_poses = {
        "oil": (0.984376370673, 2.189037025484, 0.530566327039, 0.0, 0.0, -0.923879532511, 0.382683432365),
        # At this local XY the scaled skillet and steak hulls touch at
        # 4.21 mm above the pan origin. Leave 0.5 mm for initial settling.
        "steak": (1.117093390742, 1.609384551771, 0.80376, 0.0, 0.0, 0.714356948336, 0.699781501873),
        "turner": (0.993446172452, 2.817458706406, 0.81306, 0.0, 0.0, 0.010306397032, 0.999946887680),
        "skillet": (1.016919270639, 1.609885137487, 0.79905, 0.0, 0.0, -0.004978728736, 0.999987606053),
    }
    pan_xy = object_poses["skillet"][:2]
    burner_xy = (1.264, 1.989)
    drawer_origin = (0.81449, 2.1937, 0.58095)
    skillet_scale = 1.65
    pan_center = (0.053346 * skillet_scale, 0, 0.0021 * skillet_scale)
    inner_radius = 0.074 * skillet_scale
    # The measured cavity holds about 170 mL up to the lowest point on the lip.
    oil_jug_rim_z = 0.10444
    oil_jug_capacity_ml = 170.0
    oil_fill_range_ml = (0.40 * oil_jug_capacity_ml, 0.80 * oil_jug_capacity_ml)
    oil_packing_fraction = 0.86
    oil_particle_surface_margin = 0.0005
    # A 0.4 mm film over 359.6 cm² of pan bottom minus the steak's 95.8 cm² footprint.
    oil_target_ml = 10.6
    oil_tolerance_ml = 5.0
    oil_floor_contact_slop = 0.00012
    oil_particles_key = "actor/cooking_oil/particles/env"
    oil_velocities_key = "actor/cooking_oil/particle_velocities/env"
    # Measured inner profile of the 1.65x skillet in actor-local metres.
    oil_pan_profile = (
        (0.003465, 0.10699),
        (0.00746, 0.1090),
        (0.013, 0.1122),
        (0.020, 0.1158),
        (0.026, 0.1187),
        (0.03249, 0.1219),
        (0.039, 0.1249),
        (0.04390, 0.12704),
    )
    # The jug profile includes its neck and the flared lip on the local -X side.
    oil_jug_profile = (
        (0.00498, 0.0298),
        (0.013, 0.0288),
        (0.026, 0.0267),
        (0.038, 0.0248),
        (0.0516, 0.0225),
        (0.064, 0.0202),
        (0.080, 0.0181),
        (0.091, 0.0196),
        (0.099, 0.0212),
        (0.107, 0.0227),
    )

    def initial_drawer(self, obs):
        # A reset can enter the initial check before the task-specific reset hook runs.
        for env in obs.env_ids:
            key = obs.metadata["world_id"], env
            self.rest.pop(key, None)
        ready = (
            self.jug_in_drawer(obs)
            & (obs.read("actor/island_drawer/qpos")[:, 0].abs() < 0.01)
            & ~self.pan_left_counter(obs)
        )
        ready &= self.loaded(obs) & self.pan_bears_steak(obs)
        if self.enable_liquid:
            ready &= (self.oil_count_in_pan(obs) == 0) & self.filled_jug(obs)
        return ready

    def drawer_open(self, obs):
        return (obs.read("actor/island_drawer/qpos")[:, 0] >= 0.15) & self.jug_in_drawer(obs)

    def drawer_closed(self, obs):
        closed = obs.read("actor/island_drawer/qpos")[:, 0].abs() <= 0.006
        velocity = optional_field(obs, "actor/island_drawer/qvel")
        if velocity is not None:
            closed &= velocity[:, 0].abs() < 0.02
        return closed

    def __init__(self, *, enable_liquid=True, steak_transfer="preloaded", liquid_solver=DEFAULT_LIQUID_SOLVER, **options):
        super().__init__(**options)
        if steak_transfer != "preloaded":
            raise ValueError("C1 starts with the steak already in the skillet")
        self.enable_liquid = enable_liquid
        self.liquid_solver = liquid_solver
        self.cfg.observation_keys += (
            "actor/*/qpos",
            "actor/*/qvel",
            "actor/*/qlimits",
            "actor/*/link/*/pose",
        )
        self.cfg.observation_keys += ("sensor/steak_supports/contact_pos/env",)
        if enable_liquid:
            self.cfg.observation_keys += (self.oil_particles_key, self.oil_velocities_key)
        self.drawer = json.loads((self.drawer_asset / "metadata.json").read_text())["geometry"]
        self.rest = {}
        self.oil_actor = None

    def configure_world(self, cfg):
        super().configure_world(cfg)
        if self.enable_liquid and cfg.render.get("backend") == "ovrtx":
            # Two jug walls and a closed oil volume can require six transmission events.
            cfg.render.setdefault("extra_transmission_bounces", 4)
        if self.enable_liquid and cfg.render.get("backend", "isaac_rtx") == "isaac_rtx":
            cfg.render["enable_translucency"] = True
            # Rays can cross both jug walls and the liquid surface in one pixel.
            cfg.render["max_bounces"] = max(8, cfg.render.get("max_bounces") or 0)
            cfg.render["split_glass"] = True
            settings = dict(cfg.render.get("carb_settings") or {})
            key = "/rtx/rtpt/maxSpecularAndTransmissionBounces"
            settings[key] = max(8, settings.get(key) or 0)
            cfg.render["carb_settings"] = settings
        capture = self.cfg.extras.get("capture", {})
        if "render_on_step" in capture:
            cfg.render_on_step = capture["render_on_step"]

    def bind_observations(self, session, world):
        if self.enable_liquid:
            from roboevolve.engine.physics.particles.mpm import WATER_PARTICLE_ML, MeshSource
            from roboevolve.scene.actor.actors.mpm_fluid import attach_mpm_liquid

            self.particle_ml = WATER_PARTICLE_ML
            shell_path = self.local_assets / "liquid_shells.usda"
            jug = MeshSource(shell_path, ("jug",))
            fill_counts = [self.sample_oil_count(env, 0) for env in range(world.cfg.scene.num_envs)]
            self.oil_actor = attach_mpm_liquid(
                world,
                name="cooking_oil",
                solver=self.liquid_solver,
                vessel_meshes={
                    "oil": jug,
                    "skillet": MeshSource(shell_path, ("skillet",)),
                    "steak": MeshSource(ASSETS / "rigid/kitchen/c1_beef_steak/object.usda", ("Hull",)),
                },
                # Spilled oil must land on the island or floor instead of falling indefinitely
                # and expanding the surface extraction volume below the scene.
                fixed_meshes=(MeshSource(self.room_asset, ("P_62f4450dde957457", "P_1348d5f4ec7c89f7")),)
                if self.liquid_solver == "warp_pbf" else (),
                fills={"oil": self.oil_fill_points(str(world.device))},
                fill_counts={"oil": fill_counts},
                material="medium_viscosity_amber",
                density=920.0,
                viscosity=0.06,
                particle_color=(0.86, 0.43, 0.065),
                packing_fraction=self.oil_packing_fraction,
            )
        super().bind_observations(session, world)

    def oil_fill_points(self, device):
        from roboevolve.engine.physics.particles.mpm import MeshSource, sample_particle_fill

        jug = MeshSource(self.local_assets / "liquid_shells.usda", ("jug",))
        count = math.floor(self.oil_fill_range_ml[1] / self.particle_ml)
        return sample_particle_fill(
            jug, count, device, self.oil_jug_rim_z, surface_margin=self.oil_particle_surface_margin
        )

    def sample_oil_count(self, env, episode):
        return self.episode_at(env, episode)[1]

    def layout(self, episode=0, env=0):
        return self.episode_at(env, episode)[0]

    def resample_episode(self, rng, layout):
        self.sample_base(rng, layout)
        layout = dict(self.object_poses)
        floor = self.drawer_origin[2] + self.drawer["floor"]
        front = self.drawer_origin[0] + self.drawer["bounds"][0][0]
        # Only the exposed strip is accessible from above with the drawer open.
        # Keep the leading pad clear of the front and the jug clear of the counter lip.
        yaw = math.radians(rng.uniform(-162, -110))
        reach = 0.079 - 0.077 * math.cos(yaw)
        near = front + max(0.132, reach)
        x = rng.uniform(near, self.drawer_origin[0] + 0.225 - 0.030)
        y = self.drawer_origin[1] + rng.uniform(-0.205, 0.125)
        layout["oil"] = planar(x, y, floor + 0.001, yaw)

        # Rotate the supported steak about the pan frame, keeping its local pose.
        # The nose of the handle may overhang, but the entire round base stays supported.
        x0, y0 = self.pan_xy
        angle = math.radians(rng.uniform(-30, 30))
        x = rng.uniform(0.941, 1.125)
        y = rng.uniform(1.47, 1.673 - self.pan_center[0] * max(0, math.sin(angle)))
        for name in ("skillet", "steak"):
            pose = rotate_about(layout[name], (x0, y0), angle)
            layout[name] = (x + pose[0] - x0, y + pose[1] - y0, *pose[2:])
        from roboevolve.engine.physics.particles.mpm import WATER_PARTICLE_ML

        low, high = self.oil_fill_range_ml
        count = rng.choice(
            range(math.ceil(low / WATER_PARTICLE_ML), math.floor(high / WATER_PARTICLE_ML) + 1)
        )
        return layout, count

    def create_actor(self, *args, name=None, **options):
        if name == "chopping_board":
            options["pose"] = self.board_pose
            options["type"] = "rigid"
            options["kinematic"] = True
            options["configure_prim"] = configure_body
        if name == "steak":
            options["collision_exclusions"] = ("skillet",)
        return super().create_actor(*args, name=name, **options)

    def build_station(self):
        self.create_actor(
            name="island_drawer",
            type="articulation",
            fix_root_link=True,
            res_path=str(self.drawer_asset / "object.usda"),
            configure_prim=configure_body,
            pose=[*self.drawer_origin, 0, 0, 0, 1],
            joint_positions={".*": 0.0},
            joint_drives={
                "slide": {
                    "joint_names_expr": ["slide"],
                    "stiffness": 0.0,
                    "damping": 2.0,
                    "effort_limit_sim": 100.0,
                    "friction": 1.0,
                    "dynamic_friction": 0.8,
                }
            },
        )
        rows = [self.layout(env=env) for env in range(self.cfg.scene.num_envs)]
        layout = {name: [row[name] for row in rows] for name in self.object_poses}
        self.create_actor(
            name="oil",
            type="rigid",
            res_path=str(ASSETS / "rigid/kitchen/glass_oil_jug/object.usda"),
            pose=layout["oil"],
            collision_exclusions=("island_drawer",),
            configure_prim=configure_oil_jug,
        )
        self.create_actor(
            name="skillet",
            type="rigid",
            res_path="106_skillet/0",
            scale=(self.skillet_scale,) * 3,
            mass=0.85,
            pose=layout["skillet"],
            configure_prim=partial(configure_cookware_grip, friction=(1.25, 1.05)),
        )
        self.create_actor(
            name="turner",
            type="rigid",
            res_path=str(self.turner_asset),
            pose=layout["turner"],
            configure_prim=configure_body,
        )
        self.create_actor(
            name="steak",
            type="rigid",
            res_path=str(ASSETS / "rigid/kitchen/c1_beef_steak/object.usda"),
            pose=layout["steak"],
            configure_prim=configure_body,
        )
        pads = [f"robot/Embodies/aloha_agilex/Links/{arm}_link{i}" for arm in ("fl", "fr") for i in (7, 8)]
        self.contact_sensor("jug_fingers", "oil", pads[2:])
        self.contact_sensor("jug_counter", "oil", [COUNTER_SURFACE])
        self.contact_sensor("steak_fingers", "steak", pads)
        self.contact_sensor("skillet_fingers", "skillet/RigidBody", pads)
        self.contact_sensor("skillet_burner", "skillet/RigidBody", [BURNER_SURFACE])
        self.contact_sensor("turner_fingers", "turner", pads)
        self.contact_sensor("steak_supports", "steak", ["turner", "skillet/RigidBody", "chopping_board"])
        chassis = [
            f"robot/Embodies/aloha_agilex/Links/{name}" for name in ("base_link", "box1_Link", "box2_Link")
        ]
        self.contact_sensor("drawer_chassis", "island_drawer/drawer", chassis)
        self.cfg.observation_keys += (
            "sensor/steak_supports/force_matrix_w",
            "sensor/drawer_chassis/force_matrix_w",
        )

    def clear_history(self, session):
        for env in session.env_ids:
            self.rest.pop((session.world_id, env), None)

    def place_station(self, session, rows):
        self.place_rows(session, (row[0] for row in rows.values()))
        if self.oil_actor is not None:
            self.oil_actor.reset_fills(session.env_ids, {"oil": [row[1] for row in rows.values()]})

    @staticmethod
    def point(pose, local):
        return pose[:, :3] + torch.einsum("nij,j->ni", Pose(pose).R, pose.new_tensor(local))

    def jug_in_drawer(self, obs):
        drawer = Pose(obs.read("actor/island_drawer/link/drawer/pose"))
        oil = obs.read("actor/oil/pose")
        center = self.point(oil, (0.0054, 0, 0.0537))
        local = torch.einsum("nji,nj->ni", drawer.R, center - drawer.p)
        half = oil.new_tensor([0.0411, 0.0329, 0.0537])
        extent = (drawer.R.transpose(1, 2) @ Pose(oil).R).abs() @ half
        lo, hi = oil.new_tensor(self.drawer["bounds"])
        return (
            ((local - extent)[:, :2] > lo[:2]).all(-1)
            & ((local + extent)[:, :2] < hi[:2]).all(-1)
            & ((local[:, 2] - extent[:, 2] - self.drawer["floor"]).abs() < 0.009)
            & ((local + extent)[:, 2] <= self.drawer["rim"] + 0.001)
        )

    def jug_at_hand(self, obs, oil):
        center = self.point(oil, (0.042, 0, 0.070))
        wrist = obs.read("robot/robot/link/fr_link6/pose")
        tcp = self.point(wrist, (0.146, 0, 0))
        return (tcp - center).norm(dim=-1) < 0.072

    def sensed_jug_grasp(self, obs):
        points = optional_field(obs, "sensor/jug_fingers/contact_pos_w")
        if points is None:
            return obs.read("actor/oil/pose").new_zeros(len(obs.env_ids), dtype=torch.bool)
        return torch.isfinite(points).all(-1).any(-2).all(-1) & self.jug_at_hand(
            obs, obs.read("actor/oil/pose")
        )

    def extracted_oil(self, obs):
        oil = obs.read("actor/oil/pose")
        return (oil[:, 2] > 0.79) & ~self.jug_in_drawer(obs)

    def vessel_particles(self, obs, vessel):
        pose = Pose(obs.read(f"actor/{vessel}/pose"))
        particles = obs.read(self.oil_particles_key)
        return (particles - pose.p[:, None]) @ pose.R

    @staticmethod
    def sample_profile(profile, value):
        lower = (torch.searchsorted(profile[:, 0].contiguous(), value) - 1).clamp(0, len(profile) - 2)
        lo, hi = profile[lower], profile[lower + 1]
        fraction = ((value - lo[..., 0]) / (hi[..., 0] - lo[..., 0])).clamp(0.0, 1.0)
        return torch.lerp(lo[..., 1], hi[..., 1], fraction)

    def oil_count_in_pan(self, obs):
        if not self.enable_liquid:
            return torch.zeros(
                len(obs.env_ids), dtype=torch.int64, device=obs.read("actor/skillet/pose").device
            )
        local = self.vessel_particles(obs, "skillet")
        z = local[..., 2].contiguous()
        profile = local.new_tensor(self.oil_pan_profile)
        radius = self.sample_profile(profile, z)
        dist_sq = (local[..., :2] - local.new_tensor(self.pan_center[:2])).square().sum(-1)
        inside = (
            (z >= profile[0, 0] - self.oil_floor_contact_slop)
            & (z <= profile[-1, 0])
            & (dist_sq <= radius.square())
        )
        return inside.sum(-1)

    def oil_volume_in_pan(self, obs):
        return self.oil_count_in_pan(obs) * getattr(self, "particle_ml", 0.0)

    def oil_in_jug_mask(self, local):
        x, y, z = local.unbind(-1)
        z = z.contiguous()
        profile = local.new_tensor(self.oil_jug_profile)
        x = x + 0.0029
        lip = (1.0 - torch.atan2(y.abs(), -x) / 0.43).clamp(0.0, 1.0)
        flare = ((z - 0.091) / 0.015).clamp(0.0, 1.0) * lip
        radius = self.sample_profile(profile, z) + 0.010 * flare
        # Collision projection can leave surface particles fractionally past the profile.
        slop = 0.0015
        return (
            (z >= profile[0, 0] - slop)
            & (z <= profile[-1, 0] - 0.0024 * lip)
            & (x.square() + y.square() <= (radius + slop).square())
        )

    def oil_count_in_jug(self, obs):
        return self.oil_in_jug_mask(self.vessel_particles(obs, "oil")).sum(-1)


    def initial_oil_count(self, obs):
        from roboevolve.engine.physics.particles.mpm import INACTIVE_PARTICLE_Z

        particles = obs.read(self.oil_particles_key)
        parked = particles.new_tensor([0.0, 0.0, INACTIVE_PARTICLE_Z])
        return (~(particles == parked).all(dim=-1)).sum(dim=-1)

    def filled_jug(self, obs):
        initial = self.initial_oil_count(obs)
        return (initial > 0) & ((initial - self.oil_count_in_jug(obs)).abs() * self.particle_ml <= 0.15)

    def dose_in_range(self, obs):
        if not self.enable_liquid:
            return self.oil_count_in_pan(obs) > 0
        return (self.oil_volume_in_pan(obs) - self.oil_target_ml).abs() <= self.oil_tolerance_ml

    def excess_oil(self, obs):
        if not self.enable_liquid:
            return self.oil_count_in_pan(obs) > 0
        return self.oil_volume_in_pan(obs) > self.oil_target_ml + self.oil_tolerance_ml


    def portioned(self, obs):
        oil = obs.read("actor/oil/pose")
        upright = Pose(oil).R[:, 2, 2] > math.cos(math.radians(15))
        return self.dose_in_range(obs) & upright & self.extracted_oil(obs)

    def jug_placed(self, obs):
        oil = Pose(obs.read("actor/oil/pose"))
        on_counter = supported(obs, "jug_counter")
        pads = optional_field(obs, "sensor/jug_fingers/contact_pos_w")
        if pads is not None:
            on_counter &= ~pads.isfinite().all(-1).flatten(1).any(-1)
        return on_counter & (oil.R[:, 2, 2] > 0.98) & ((oil.p[:, 2] - self.counter).abs() < 0.006)


    def supports(self, obs):
        return torch.isfinite(obs.read("sensor/steak_supports/contact_pos_w")).all(-1).any(-2)


    def pan_bears_steak(self, obs):
        upward = obs.read("sensor/steak_supports/force_matrix_w")[:, 0, 1, 2]
        return self.supports(obs)[:, 1] & (upward > 0.70 * 0.160 * 9.81)


    @staticmethod
    @lru_cache(maxsize=8)
    def steak_hull(device, dtype):
        from pxr import Usd, UsdGeom

        path = ASSETS / "rigid/kitchen/c1_beef_steak/object.usda"
        stage = Usd.Stage.Open(str(path), load=Usd.Stage.LoadNone)
        mesh = UsdGeom.Mesh.Get(stage, "/World/Hull")
        return torch.tensor(
            [tuple(vertex) for vertex in mesh.GetPointsAttr().Get()], device=device, dtype=dtype
        )

    def steak_in_pan_frame(self, pan, meat):
        local = torch.einsum("nji,nj->ni", Pose(pan).R, meat[:, :3] - self.point(pan, self.pan_center))
        # Use every vertex of the physical steak. Its rounded ends do not occupy
        # the corners of its axis-aligned bounding box.
        vertices = self.steak_hull(meat.device, meat.dtype)
        relative_rotation = Pose(pan).R.transpose(1, 2) @ Pose(meat).R
        positions = local[:, None] + vertices @ relative_rotation.transpose(1, 2)
        return local[:, 2], positions[:, :, :2].norm(dim=-1).amax(-1)

    def loaded(self, obs):
        z, radius = self.steak_in_pan_frame(obs.read("actor/skillet/pose"), obs.read("actor/steak/pose"))
        return (radius < self.inner_radius) & (z > -0.006) & (z < 0.026)

    def failed(self, obs):
        oil = obs.read("actor/oil/pose")
        board_tipped = Pose(obs.read("actor/chopping_board/pose")).R[:, 2, 2].to(oil.device) < 0.999
        invalid = board_tipped | self.dropped(obs)
        if self.enable_liquid:
            invalid |= ~obs.read(self.oil_particles_key).isfinite().all(dim=(1, 2))
        return invalid

    def dropped(self, obs):
        floor = self.drawer_origin[2] + self.drawer["floor"]
        failures = self.oil_actor.system.failures if self.oil_actor is not None else {}
        invalid = torch.tensor(
            [env in failures for env in obs.env_ids], device=obs.read("actor/oil/pose").device
        )
        return (
            invalid
            | (obs.read("actor/oil/pose")[:, 2] < floor - 0.065)
            | (obs.read("actor/skillet/pose")[:, 2] < 0.72)
            | (obs.read("actor/steak/pose")[:, 2] < 0.72)
        )

    def pan_left_counter(self, obs):
        pan = obs.read("actor/skillet/pose")
        starts = pan.new_tensor([self.layout(env=env)["skillet"][:2] for env in obs.env_ids])
        return ((pan[:, :2] - starts).norm(dim=-1) > 0.06) | (
            (pan[:, 2] - self.counter).abs() > 0.035
        )

    def premature(self, obs):
        return self.failed(obs) | ~self.loaded(obs) | self.pan_left_counter(obs)

    def before_retrieval(self, obs):
        return self.premature(obs) | (self.oil_count_in_pan(obs) > 0)

    def served(self, obs):
        pan = obs.read("actor/skillet/pose")
        center = self.point(pan, self.pan_center)
        return (
            self.drawer_closed(obs)
            & self.jug_placed(obs)
            & hands_clear(obs, obs.read("actor/oil/pose")[:, :3])
            & self.loaded(obs)
            & (Pose(pan).R[:, 2, 2] > math.cos(COOKWARE_TILT_TOLERANCE))
            & ((center[:, :2] - center.new_tensor(self.burner_xy)).norm(dim=-1) < COOKWARE_BURNER_TOLERANCE)
            & ((pan[:, 2] - self.stove).abs() < COOKWARE_HEIGHT_TOLERANCE)
            & supported(obs, "skillet_burner")
            & cookware_released(obs, "skillet")
        )

    def settled_on_burner(self, obs):
        served = self.served(obs) & self.pan_bears_steak(obs) & self.dose_in_range(obs) & ~self.failed(obs)
        poses = torch.stack([obs.read(f"actor/{name}/pose") for name in ("skillet", "steak", "oil")], dim=1)
        return stable_poses(obs, poses, served, self.rest, steps=COOKWARE_SETTLE_STEPS,
                            distance=0.004, dt=getattr(self, "step_seconds", 1 / 60))

    @cached_property
    def check(self):
        blocked = dict.fromkeys(
            ("ready", "open_drawer", "grasp_handle", "retrieve_oil"), self.before_retrieval
        )
        blocked.update(
            dict.fromkeys(("dose", "close_drawer"), lambda o: self.premature(o) | self.excess_oil(o))
        )
        blocked["carry"] = self.failed

        def ready_to_carry(obs):
            return self.drawer_closed(obs) & self.jug_placed(obs) & self.dose_in_range(obs)

        def carrying(obs):
            return ready_to_carry(obs) & self.loaded(obs) & (
                (obs.read("actor/skillet/pose")[:, 2] > self.counter + 0.06) | self.served(obs)
            )

        return KitchenCheck(
            task=self,
            name=self.task_name,
            initial_state="ready",
            dropped=self.dropped,
            blocked=blocked,
            process_nodes=(
                CheckNode(name="ready", transitions={"dose": self.extracted_oil, "grasp_handle": self.drawer_open, "open_drawer": self.initial_drawer}),
                CheckNode(name="open_drawer", transitions={"dose": self.extracted_oil, "grasp_handle": self.drawer_open}),
                CheckNode(
                    name="grasp_handle", progress=0.1, transitions={"dose": self.extracted_oil, "retrieve_oil": self.sensed_jug_grasp}
                ),
                CheckNode(name="retrieve_oil", progress=0.12, transitions={"dose": self.extracted_oil}),
                CheckNode(name="dose", progress=0.25, transitions={"close_drawer": self.portioned}),
                CheckNode(name="close_drawer", progress=0.40, transitions={"carry": ready_to_carry}),
                CheckNode(
                    name="carry",
                    progress=0.7,
                    transitions={"release": carrying},
                ),
                CheckNode(name="release", progress=0.85, transitions={FINISH: self.settled_on_burner}),
                CheckNode(name=FINISH, success=True, progress=1.0),
            ),
        )
