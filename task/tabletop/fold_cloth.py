"""Unified XPBD T-shirt, dress-shirt, and sweater folding expert."""
from copy import deepcopy
import math
from functools import cached_property
from random import Random

import torch
from plugin.check import Check, CheckNode, FINISH
from plugin.perception import gripper_opening
from roboevolve.utils.pose import Pose
from task.registry import task
from task.tabletop import TabletopTask


@task("fold_cloth", category="tabletop")
class FoldClothTask(TabletopTask):
    asset_category = "122_T-shirt"
    # Center height, sleeve X correction, XPBD pair and contact capacities.
    garments = {
        "122_T-shirt": (.025, .025, 200000, 20000),
        "123_dress_shirt": (.025, 0., 800000, 100000),
        "124_sweater": (.045, 0., 800000, 100000),
    }
    garment_names = {
        "122_T-shirt": "T-shirt", "123_dress_shirt": "dress shirt", "124_sweater": "sweater",
    }
    sleeve_target_height, sleeve_clearance, sleeve_retreat = .05, .08, .055
    use_tabletop_collider = True
    replace_table_collision = True
    source_task = "fold_cloth"
    robot_pose_profile = source_task
    aloha_expert = True
    release_opening = .9  # Normalized measured opening used by the tabletop tasks.
    x_range, y_range = (-.04, .04), (-.135, -.095)
    yaw_range = (math.radians(-5), math.radians(5))
    sleeve_tolerance, fold_tolerance, hem_height_spread = .15, .1, .09
    table_contact_tolerance = .02  # Resting VBD cloth can penetrate the desktop by 11 mm locally.

    def __init__(self, **options):
        self.model_id = options.pop(
            "model_id",
            2 if options.get("robot_name", "aloha-agilex") == "aloha-agilex" else 3,
        )
        garments = options.pop("garment_category", self.asset_category)
        self.garment_categories = (garments,) if isinstance(garments, str) else tuple(garments)
        supported = tuple(self.garments)
        if not self.garment_categories or any(name not in supported for name in self.garment_categories):
            raise ValueError(f"garment_category must select from {supported}, got {garments!r}")
        if len(set(self.garment_categories)) != len(self.garment_categories):
            raise ValueError(f"garment_category contains duplicates: {garments!r}")
        yaw_range = options.pop("yaw_range", None)
        if yaw_range is not None:
            bounds = tuple(float(item) for item in yaw_range)
            if (len(bounds) != 2 or not all(math.isfinite(item) for item in bounds)
                    or bounds[0] > bounds[1]):
                raise ValueError(
                    f"yaw_range must be a finite [lower, upper] interval, got {yaw_range!r}"
                )
            self.yaw_range = bounds
        self.cloth_solver = options.pop("cloth_solver", None) or "verafiber_xpbd"
        self.solver_options = deepcopy(options.pop("solver_options", {}) or {})
        self.garment_x_offset = float(options.pop("garment_x_offset", 0.))
        self.garment_y_offset = float(options.pop("garment_y_offset", 0.))
        if not math.isfinite(self.garment_x_offset) or not math.isfinite(self.garment_y_offset):
            raise ValueError("garment position offsets must be finite")
        fingertip_offset = options.pop("fingertip_offset", None)
        self.fingertip_offset = None if fingertip_offset is None else float(fingertip_offset)
        if options.get("robot_name") == "lookie_neo_gripper":
            options.setdefault("robot_pose", (0., -.75, .04, 0., 0., 2**-.5, 2**-.5))
        super().__init__(**options)
        if self.robot_name == "aloha-agilex":
            if not options.get("table"):
                self.table_options["random_pose"] = self.random_pose(
                    y=.16
                )  # desk/0 front edge at Y = -.28
        if self.robot_name == "lookie_neo_gripper":
            self.cfg.physics_dt, self.cfg.decimation = 1/240, 4
        if self.fingertip_offset is not None:
            if self.fingertip_offset < 0. or not math.isfinite(self.fingertip_offset):
                raise ValueError("fingertip_offset must be finite and nonnegative")
            self.cfg.robot["fingertip_offset"] = self.fingertip_offset

    def instruction_fields(self, env_id):
        return {"garment": self.garment_names[self.asset_category], "start": "hem", "end": "collar"}

    def architecture(self):
        self.asset_category = Random(self.asset_seed).choice(self.garment_categories)
        self.setup_table()
        self._add_garment(self.asset_category, center_height=self.garments[self.asset_category][0])
        self._setup_fold_check()

    def _setup_fold_check(self):
        pairs = tuple(f"{arm}_{patch}_{point}" for patch in ("sleeve", "hem")
                      for arm in ("left", "right") for point in ("contact", "place"))
        self.fold_weights = self._particle_region_weights(pairs)
        self.hem_mask = self._particle_region_weights(("hem_boundary",))[:, 0] > 0
        if self.asset_category == "123_dress_shirt":
            for weights, entry in zip(self.fold_weights, self.assets["shirt"].entries, strict=True):
                regions = self._action_regions(entry)
                for row, name in zip(weights, pairs, strict=True):
                    ids = regions[name]
                    row.zero_()
                    row[ids] = 1. / len(ids)

    def _action_regions(self, entry):
        cloth = entry.model["deformable"]
        regions = cloth["semantic_regions"]
        targets = entry.model.get("target_points", {})
        regions |= {
            name: target["particle_ids"] if isinstance(target, dict) else target
            for name, target in targets.items()
        }
        if self.asset_category == "123_dress_shirt":
            # The projected upper sheet can slide away from the authored cuff.
            adjusted = cloth["provenance"]["calibration"]["original_group_adjustments"]
            return regions | {name: patch["original_ids"] for name, patch in adjusted.items()}
        return regions

    def _particle_region_weights(self, names):
        """Resolve packed semantic groups together with target-point groups."""

        entries = self.assets["shirt"].entries
        models = [entry.model["deformable"] for entry in entries]
        particle_count = max(model["particle_count"] for model in models)
        weights = torch.zeros(
            (len(models), len(names), particle_count),
            dtype=torch.float32,
        )
        for env, entry in enumerate(entries):
            regions = self._action_regions(entry)
            for group, name in enumerate(names):
                indices = regions[name]
                if not indices:
                    raise ValueError(f"Cloth fold group {name!r} is empty")
                weights[env, group, indices] = 1. / len(indices)
        return weights

    def run_session(self, session):
        # 1. Settle the shirt and open both grippers.
        skill, perception, scene = self.start(session, settle_steps=30, max_attempts=3)
        lookie = self.robot_name == "lookie_neo_gripper"
        if lookie:
            skill = session.tools("skill", robot="robot", arm="left", debug=session.debug,
                                  max_attempts=3, planning_group="both_arms")
        skill.together_open_gripper()
        if lookie:
            # Bring the folded elbows above the desk before approaching the fabric.
            arms = tuple(f'{side}_arm_joint{i}' for side in ('l', 'r') for i in range(1, 8))
            ready = perception.read('robot/robot/qpos').new_tensor((
                -1.54, 1.04, -.06, 1.10, 1.63, -.57, .47, 1.75, 1.07, -.39, 1.07, 1.97, -.50, -.22, .27, .52))
            self._working_posture(session, perception, (*arms, 'torso_joint1', 'torso_joint2'), ready, 240)
        regions = self._action_regions(self.assets["shirt"].for_env(session.env_id))
        frame = perception.read("actor/shirt/pose").clone()
        sleeve_skills = {arm: session.tools("skill", robot="robot", arm=arm, max_attempts=3)
                         for arm in ("left", "right")}
        self._fold_long_sleeves(sleeve_skills, perception, scene, frame, regions)
        self._fold_hem(skill, perception, scene, frame, regions)

    def _fold_long_sleeves(self, skills, perception, scene, frame, regions):
        # Both cuffs cross the centerline. Return each arm before the other crosses.
        transverse = Pose(frame).R[:, :, 0]
        initial_particles = perception.read("actor/shirt/particles/env")
        targets = {}
        for arm, sign in (("left", -1.), ("right", 1.)):
            target = initial_particles[:, regions[f"{arm}_sleeve_place"]].mean(1)
            target = target - sign * self.garments[self.asset_category][1] * transverse
            target[:, 2] += self.sleeve_target_height
            targets[arm] = target

        for arm in ("left", "right"):
            skill = skills[arm]
            ids = regions[f"{arm}_sleeve_contact"]
            angles = (180., 20., 0.) if arm == "left" else (0., -20., 0.)
            skill.grasp_cloth("shirt", frame_pose=frame, grasps={arm: {
                "particle_ids": ids, "relative_orientation": angles, "mirror": arm == "right"}})
            # Incline the wrist toward its base and flip it 90 degrees inward
            # while the cuff crosses the torso.
            end_angles = (90., 45., -25.) if arm == "left" else (90., -45., -25.)
            wrist = skill.get_cloth_grasp_pose(
                "shirt",
                arm=arm,
                particle_ids=ids,
                frame_pose=frame,
                relative_orientation=end_angles,
                mirror=arm == "right",
            )[:, 3:]
            skill.move_cloth(
                "shirt",
                contacts={arm: ids},
                targets={arm: targets[arm]},
                orientations={arm: wrist},
                waypoints=4,
                curve="parabola",
                clearance=self.sleeve_clearance,
            )
            scene.wait(steps=20)
            skill.release_cloth("shirt", arms=(arm,))
            skill.move_by_displacement(arm=arm, z=self.sleeve_retreat)
            skill.back_to_origin(arm=arm)

    def _fold_hem(self, skill, perception, scene, frame, regions):
        contacts = {arm: regions[f"{arm}_hem_contact"] for arm in ("left", "right")}
        grasps = {arm: {"particle_ids": ids, "mirror": arm == "right",
                        "relative_orientation": (180., 45., 0.) if arm == "left" else (0., -45., 0.)}
                  for arm, ids in contacts.items()}
        skill.grasp_cloth(
            "shirt",
            frame_pose=frame,
            grasps=grasps,
        )
        points = perception.read("actor/shirt/particles/env")
        skill.move_cloth("shirt", contacts=contacts, targets={
            arm: points[:, ids].mean(1) + points.new_tensor((0., -.08, .10))
            for arm, ids in contacts.items()}, waypoints=2, curve="linear")
        points = perception.read("actor/shirt/particles/env")
        surface_z = perception.read("actor/table/surface_pose")[:, 2:3]
        frame_pose = Pose(frame)
        rotation = frame_pose.R[:, :3, :3]
        inverse_rotation = rotation.transpose(-1, -2)
        origin = frame_pose.p
        targets = {}
        for arm in contacts:
            contact = points[:, contacts[arm]].mean(1)
            target = points[:, regions[f"{arm}_hem_place"]].mean(1)
            contact_local = inverse_rotation @ (contact - origin)[..., None]
            target_local = inverse_rotation @ (target - origin)[..., None]
            # Keep the current grip's lateral position and fold along the
            # garment-local Y axis to the asset-authored target Y.
            goal_local_xy = torch.stack(
                (contact_local[:, 0, 0], target_local[:, 1, 0]), dim=-1
            )
            world_xy = origin[:, :2] + (
                rotation[:, :2, :2] @ goal_local_xy[..., None]
            ).squeeze(-1)
            targets[arm] = torch.cat((world_xy, surface_z + .08), dim=-1)
        skill.move_cloth(
            "shirt",
            contacts=contacts,
            targets=targets,
            waypoints=5,
            curve="reciprocal",
            clearance=.055,
        )
        scene.wait(steps=20)
        skill.release_cloth("shirt")
        scene.wait(steps=60)

    def _folded(self, observation):
        particles = observation.read("actor/shirt/particles/env")
        envs = list(observation.env_ids)
        centers = self.fold_weights.to(particles)[envs] @ particles
        errors = (centers[:, ::2] - centers[:, 1::2]).norm(dim=-1)
        mask = self.hem_mask.to(particles.device)[envs]
        heights = particles[:, :, 2]
        spread = heights.masked_fill(~mask, -torch.inf).amax(-1) - heights.masked_fill(~mask, torch.inf).amin(-1)
        tolerances = particles.new_tensor((
            self.sleeve_tolerance,
            self.sleeve_tolerance,
            self.fold_tolerance,
            self.fold_tolerance,
        ))
        geometry = (errors <= tolerances).all(-1) & (spread <= self.hem_height_spread)
        if self.asset_category == "123_dress_shirt":
            # A folded shape can survive a fall through the desktop. Require table contact.
            table_z = observation.read("actor/table/surface_pose")[:, 2]
            geometry &= (heights.amin(-1) - table_z).abs() <= self.table_contact_tolerance
        return (geometry
                & torch.isfinite(particles).all(dim=(1, 2))
                & (gripper_opening(observation, "robot", "left") >= self.release_opening).all(-1)
                & (gripper_opening(observation, "robot", "right") >= self.release_opening).all(-1))

    @cached_property
    def check(self):
        return Check(name=self.source_task, initial_state="folding", process_nodes=(
            CheckNode(name="folding", targets=(FINISH,), transitions={FINISH: self._folded}),))

    def _add_garment(self, category="122_T-shirt", *, center_height=.025):
        models = self.sample_models(self.model_id, category, kind="flexible")
        options = {"solver_options": self._solver_options_for(category)}
        x = self.x_range
        y = (-.185, -.185) if self.robot_name == "lookie_neo_gripper" else self.y_range
        if self.robot_name == "aloha-agilex":
            x = (-.055, .055)
            center_y = .13
            y = (center_y, center_y)
            robot = Pose(
                self.env_builder.scene_layout.observation().read(
                    "layout/robot/robot/pose"
                )
            )
            options["placement_frame"] = robot.add_bias((.65, 0., 0.)).add_rotation((0., 0., -math.pi/2))
        x = (x[0] + self.garment_x_offset, x[1] + self.garment_x_offset)
        y = (y[0] + self.garment_y_offset, y[1] + self.garment_y_offset)
        if self.robot_name == "aloha-agilex":
            if self.cloth_solver == "verafiber_xpbd":
                options["solver_options"].setdefault("collider_radius", .001)
                options["solver_options"].setdefault("collider_max_eta", .001)
        if self.cloth_solver == "verafiber_xpbd":
            options["solver_options"].setdefault("finite_tabletop", True)
        self.add_cloth("shirt", category, models, x=x, y=y, yaw=self.yaw_range,
                       height=center_height, solver=self.cloth_solver, **options)

    def _add_tabletop_collider(self, prim, stage, surface):
        super()._add_tabletop_collider(prim, stage, surface, force=True)

    def _solver_options_for(self, category):
        options = deepcopy(self.solver_options)
        if self.cloth_solver == "verafiber_xpbd":
            _, _, pairs, contacts = self.garments[category]
            if category == "124_sweater" and self.robot_name == "aloha-agilex":
                options.setdefault("post_collision_passes", 1)
            options.setdefault("pair_capacity", pairs)
            options.setdefault("contact_capacity", contacts)
        return options

    @staticmethod
    def _working_posture(session, perception, names, target, duration):
        joints = perception.describe('robot')['joint_names']
        indices = [joints.index(name) for name in names]
        start = perception.read('robot/robot/qpos')
        end = start.clone()
        end[:, indices] = target
        phase = torch.linspace(0., 1., duration, device=start.device)[:, None, None]
        positions = torch.lerp(start[None], end[None], phase.square() * (3. - 2. * phase))
        mask = torch.zeros_like(positions, dtype=torch.bool)
        mask[:, :, indices] = True
        session.call('action', robot='robot', qpos=positions, valid_mask=mask)
