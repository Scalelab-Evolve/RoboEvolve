"""Grasp and raise the lid, then clear its front edge and push its upper face."""
from roboevolve.observation.utils.values import index_points
from functools import cached_property
from plugin.check import Check, CheckNode, FINISH
import math
import torch

from roboevolve.utils.pose import Pose
from plugin.perception import joint_state, touching
from task.tabletop import TabletopTask
from task.registry import task
from task.base_task import validate_model_ids


@task("open_laptop", category="tabletop")
class OpenLaptopTask(TabletopTask):
    """Lid reaches its opening target and settles on a supported, upright base."""
    use_tabletop_collider = True
    aloha_expert = True
    source_task = "open_laptop"
    robot_pose_profile = source_task
    success_criteria_version = 2
    _success_opening = math.pi / 2

    def __init__(self, **options):
        model_id = options.pop('model_id', None)
        lid_drive = options.pop('lid_drive', None)
        initial_angle = options.pop('initial_angle', 30.0)
        target_angle = options.pop('target_angle', 108.0)
        fix_base = options.pop('fix_base', True)
        verify_grasp_approach = options.pop('verify_grasp_approach', True)
        validate_model_ids(model_id)
        if not 20. <= initial_angle < target_angle <= 110. or target_angle < 95.:
            raise ValueError("Require 20 <= initial_angle < target_angle <= 110 and target_angle >= 95 degrees")
        super().__init__(**options)
        self.model_id = model_id
        self.fix_base = bool(fix_base)
        self.lid_drive = dict(lid_drive or {})
        self.verify_grasp_approach = bool(verify_grasp_approach)
        self.initial_angle, self.target_angle = float(initial_angle), float(target_angle)

    def architecture(self):
        self.model_id = self.sample_models(self.model_id, "015_laptop", kind="articulation")
        self.setup_table()
        x = (-.12, -.08) if self.robot_name == "lookie_neo_gripper" else (-.06, .06)
        y, yaw = ((-.14, -.12), math.pi/12) if self.robot_name == "lookie_neo_gripper" else ((-.065, -.005), math.pi/4)
        self.laptop = self.add_asset("laptop", "015_laptop", self.model_id, initial_random=True,
            kind="articulation", x=x, y=y, yaw=(-yaw, yaw),
            quaternion=(0., 0., 0., 1.), fix_root_link=self.fix_base,
            joint_drives={"lid": {"joint_names_expr": ["j00_lid_hinge"], "stiffness": None,
                                  "damping": None, "effort_limit_sim": None, **self.lid_drive},
                          "extras": {"joint_names_expr": ["j0[1-9]_.*"], "stiffness": 10., "damping": 1., "effort_limit_sim": 1.}})
        info = self.assets["laptop"].for_env(0)
        hinge = info.joint("lid_hinge")
        self.hinge = hinge["native_joint_name"]
        self.base_link = hinge["parent_link"].rsplit("/", 1)[-1]
        self.lid_link = hinge["child_link"].rsplit("/", 1)[-1]
        self._configure_lid_hinge(self.env_builder, self.assets["laptop"], self.hinge, self.initial_angle, self.target_angle)
        for side, prefix in (("left", "fl"), ("right", "fr")):
            if self.robot_name == "aloha-agilex":
                fingers = [f"robot/Embodies/aloha_agilex/Links/{prefix}_link{i}" for i in (7, 8)]
            else:
                arms = self.env_builder.scene_layout.robot("robot").metadata["manipulation"]
                fingers = ["robot/" + path for path in arms[side]["gripper_body_paths"]]
            for part, link in (("base", self.base_link), ("lid", self.lid_link)):
                self._contact_sensor(f"laptop_{part}_{side}", "laptop"+info.bodies[link], fingers)
        self._contact_sensor("laptop_table", "laptop"+info.bodies[self.base_link],
                            ["table"+self.assets["table"].body_path(allow_root=True)])

    def _contact_sensor(self, name, source, targets):
        from isaaclab.sensors import ContactSensorCfg
        from roboevolve.scene.sensor import SensorCfg

        self.cfg.observation_keys.append(f"sensor/{name}/contact_pos_w")
        sensor = ContactSensorCfg(
            prim_path=source, track_contact_points=True, track_pose=False,
            filter_prim_paths_expr=["{ENV_REGEX_NS}/" + path for path in targets],
            max_contact_data_count_per_prim=1024,
        )
        self.create_sensor(SensorCfg(name=name, prim_path=source, native_cfg=sensor,
                                     metadata={"observation_fields": ("contact_pos_w",)}))

    def reset_session(self, session, *, shuffle=False):
        super().reset_session(session, shuffle=shuffle)
        if self.fix_base:
            perception = session.tools("perception")
            laptop = Pose(perception.read("actor/laptop/pose"))
            table = Pose(perception.read("actor/table/pose").to(laptop.p))
            local = laptop.rebase(to_coord=table)
            scale = self.env_builder.scene_layout.observation().read("layout/actor/table/scale").detach().cpu().numpy()
            corrections = local.p.new_zeros(len(session.env_ids))
            for row, env in enumerate(session.env_ids):
                desk = self.assets["table"].for_env(env)
                collision = self.asset_resources.get_collision_geometry(self.asset_resources.load_actor("rigid", desk.path))
                if collision is None:
                    continue
                top = self._desktop_height(collision.vertices, local.p[row, :2].detach().cpu().numpy(), scale[env])
                if top is not None:
                    feet = local.p[row, 2] + self.assets["laptop"].for_env(env).bbox[0, 2].item()
                    corrections[row] = (top + .0002 - feet).clamp_min(0.)
            if corrections.any():
                seated = laptop.add_bias(corrections[:, None] * table.R[:, :, 2], coord="world")
                placed = session.tools("interaction").place_objects(actors={"laptop": seated})
                if not placed:
                    raise RuntimeError(f"Laptop placement on the physical desktop failed: {placed.reason}")
                session.tools("scene").update_reset_state()
        return session

    def run_session(self, session):
        max_grasp_failures = 3  # Initial plan plus at most two retries.
        pre_dis, contact_overlap = .05, .005

        def tool_frame(base, pitch):
            x = math.cos(pitch)*base[:, :3, 1]-math.sin(pitch)*base[:, :3, 2]
            y = -base[:, :3, 0]
            return torch.stack((x, y, torch.linalg.cross(x, y)), dim=-1)

        def hinge_target(reference, hinge, delta):
            turn = Pose(hinge.new_tensor((0., 0., 0., 0., 0., math.sin(delta/2), math.cos(delta/2))))
            return hinge @ turn.to_transformation_matrix() @ torch.linalg.solve(hinge, reference)
        settle_steps = 12 if self.aloha_expert and self.fix_base else 90
        skill, perception, scene = self.start(session, settle_steps=settle_steps, max_attempts=3)
        env = session.env_id
        info = self.assets["laptop"].for_env(env)
        joint_index = perception.describe_actor("laptop")["joint_names"].index(self.hinge)
        calibration = info.metadata["articulation"]["lid_opening"]
        def opening():
            return float((perception.read("actor/laptop/qpos")[0, joint_index]-calibration["closed_qpos"])
                         /calibration["qpos_per_opening_radian"])

        # Each environment retains its own measured opening through the handoff.
        measured_initial = opening()
        if not abs(measured_initial - math.radians(self.initial_angle)) <= math.radians(5.):
            raise RuntimeError("Laptop lid must start within five degrees of its configured initial angle")
        if self.robot_name == "lookie_neo_gripper":
            skill = session.tools("skill", robot="robot", arm="left", planning_group="both_arms", max_attempts=3, debug=session.debug)
        rows = info.model["legacy"]["contact_points"]
        names = [row if isinstance(row, str) else row["ref"] for row in rows]
        points = {point["id"]: point for point in info.model["points"]}
        grasp_ids = []
        for name in ("grasp/contact_0", "grasp/contact_1"):
            if name not in names or points.get(name, {}).get("frame") != self.lid_link:
                raise ValueError(f"Laptop requires lid-bound edge grasp calibration: {name}")
            grasp_ids.append(names.index(name))
        base_key = f"actor/laptop/link/{self.base_link}/pose"
        baseline = Pose(perception.read(base_key)).to_transformation_matrix()
        arm = ("left" if float(baseline[0, 0, 3]) < 0 else "right") if self.robot_name == "lookie_neo_gripper" else (
            "left" if float(-baseline[0, 0, 1]) <= 1e-5 else "right")
        brace_arm = "right" if arm == "left" else "left"

        functional_names = [row if isinstance(row, str) else row["ref"] for row in info.model["legacy"]["functional_points"]]
        def marked_point(name):
            index = functional_names.index(name)
            return Pose(index_points(perception.read("actor/laptop/point/functional/env"), (slice(None, None, None), index,))).to_transformation_matrix()

        def contact(part, side):
            positions = perception.read(f"sensor/laptop_{part}_{side}/contact_pos_w")
            return bool(torch.isfinite(positions).all(-1).any())

        def base_frame():
            frame = Pose(perception.read(base_key)).to_transformation_matrix()
            displacement = (frame[:, :3, 3]-baseline[:, :3, 3]).norm(dim=-1)
            upright = (frame[:, :3, 2]*baseline[:, :3, 2]).sum(-1)
            heading = (frame[:, :3, 1]*baseline[:, :3, 1]).sum(-1)
            if (displacement > .03).any() or (upright < math.cos(math.radians(10))).any() or (heading < math.cos(math.radians(12))).any():
                raise RuntimeError(f"Laptop base slipped or tipped during braced pushing (env {env}: "
                    f"shift={float(displacement.max())*1000:.1f} mm, "
                    f"tilt={math.degrees(math.acos(float(upright.min().clamp(-1., 1.)))):.1f} deg, "
                    f"heading={math.degrees(math.acos(float(heading.min().clamp(-1., 1.)))):.1f} deg)")
            return frame

        def brace_target(depth):
            base = base_frame()
            p = marked_point(f"press/base_{brace_arm}")[:, :3, 3]
            target = base.clone()
            target[:, :3, :3] = tool_frame(base, math.radians(20.))
            target[:, :3, 3] = p-depth*base[:, :3, 2]-target[:, :3, :3] @ p.new_tensor(brace_local)
            return Pose.from_matrix(target)[:]

        def establish_brace(clearance=0.):
            if self.fix_base or (clearance == 0. and contact("base", brace_arm)):
                return
            depths = torch.linspace(-clearance, 0., math.ceil(clearance/.02)+1)[1:].tolist() or [0.]
            for depth in (*depths, .00075, .0015):
                skill.move_to_pose_local(arm=brace_arm, target_pose=brace_target(depth))
                scene.wait(steps=3)
                base_frame()
            if not contact("base", brace_arm):
                raise RuntimeError("Laptop brace did not establish measured base contact")
        skill.together_close_gripper()
        if not self.fix_base:
            brace_local = self._brace_pad(skill, self.robot_name, brace_arm)
            skill.move_to_pose(arm=brace_arm, target_pose=brace_target(-pre_dis))
            establish_brace(pre_dis)

        goal = math.radians(self.target_angle)
        hinge = info.joint("lid_hinge")["reference_frame"]["matrix"]
        sign = info.metadata["articulation"]["lid_opening"]["qpos_per_opening_radian"]
        skill.open_gripper(arm=arm)
        shallow = opening() < math.radians(20.)
        skill = self._grasp_lid(session, skill, self.robot_name, arm, grasp_ids, shallow, self.verify_grasp_approach)
        skill.command_gripper(arm=arm, command=0., hold=.4)
        if not contact("lid", arm):
            raise RuntimeError("Laptop edge grasp did not establish measured lid contact")
        base = base_frame()
        held = torch.linalg.solve(base, Pose(skill.get_tcp_pose(arm=arm)).to_transformation_matrix())
        local_hinge = base.new_tensor(hinge)[None]
        lid_key = f"actor/laptop/link/{self.lid_link}/pose"
        attachment = torch.linalg.solve(Pose(perception.read(lid_key)).to_transformation_matrix(),
                                       Pose(skill.get_tcp_pose(arm=arm)).to_transformation_matrix())
        # 4. Raise the lid to at most 60 degrees with up to two planning retries.
        grasp_start = opening()
        grasp_goal = math.radians(60.)
        command, checked_command, checked_angle = grasp_start, grasp_start, grasp_start
        radius = float((held[:, :3, 3]-local_hinge[:, :3, 3]).norm(dim=-1).max())
        step = min(math.radians(3.), .006/max(radius, .01))
        window = math.radians(5.)
        failures = 0
        while command < grasp_goal-1e-6:
            if opening() >= grasp_goal-math.radians(.5):
                break
            establish_brace()
            base = base_frame()
            angle = min(command+window, grasp_goal)
            count = max(1, math.ceil((angle-command)/step))
            targets = [Pose.from_matrix(base @ hinge_target(held, local_hinge,
                sign*(min(command+step*i, angle)-grasp_start)))[:] for i in range(1, count+1)]
            result = skill.move_to_pose_local(arm=arm, poses=torch.stack(targets, dim=1),
                                              on_failure="return", max_attempts=1,
                                              max_joint_excursion=.25, max_joint_travel=.45)
            if not result["executed"]:
                failures += 1
                if failures >= max_grasp_failures:
                    break
                step /= 2
                window /= 2
                continue
            command = angle
            scene.wait(steps=3)
            base_frame()
            measured = opening()
            if measured >= grasp_goal-math.radians(.5):
                break
            if not contact("lid", arm):
                break
            current = torch.linalg.solve(Pose(perception.read(lid_key)).to_transformation_matrix(),
                                         Pose(skill.get_tcp_pose(arm=arm)).to_transformation_matrix())
            rotation = attachment[:, :3, :3].transpose(-1, -2) @ current[:, :3, :3]
            if ((current[:, :3, 3]-attachment[:, :3, 3]).norm(dim=-1) > .015).any() or (
                    rotation.diagonal(dim1=-2, dim2=-1).sum(-1) < 1+2*math.cos(math.radians(12))).any():
                break
            if command-checked_command >= math.radians(5.)-1e-6 or command >= grasp_goal:
                if measured-checked_angle < math.radians(1.):
                    break
                checked_command, checked_angle = command, measured
        skill.open_gripper(arm=arm)
        if self.robot_name == "lookie_neo_gripper":
            target = skill.move_by_displacement(arm=arm, z=.05, move_axis="arm", execute=False)
            skill.follow_path(arm=arm, target_pose=target, steps=5)
        else:
            outward = -.065 * base_frame()[:, :2, 1] * (self.robot_name == "aloha-agilex")
            skill.move_by_displacement(arm=arm, x=outward[:, 0], y=outward[:, 1], z=.05, move_axis="arm")
        scene.wait(steps=15)
        base_frame()
        if opening() < measured_initial - math.radians(5.):
            raise RuntimeError("Laptop lid fell below its initial opening during grasp-to-push handoff")
        if opening() < goal-math.radians(.5):
            skill.close_gripper(arm=arm)
            base = reference_base = base_frame()
            # Reorient outside the front edge, then approach the inner surface along its normal.
            frame = tool_frame(base, math.radians(10.))
            point = marked_point(f"push/lid_{arm}")
            ready_pose = point.clone()
            ready_pose[:, :3, :3] = frame
            ready_pose[:, :3, 3] -= pre_dis * frame[:, :, 0]
            def live_target(pose):
                establish_brace()
                relative = torch.linalg.solve(reference_base, Pose(pose).to_transformation_matrix())
                return Pose.from_matrix(base_frame() @ relative)[:]

            ready_tcp = skill.get_tcp_pose(arm=arm, reference_pose=Pose.from_matrix(ready_pose)[:], source_frame="fingertip")
            skill.move_to_pose(arm=arm, target_pose=live_target(ready_tcp))
            if opening() < measured_initial - math.radians(5.):
                raise RuntimeError("Laptop lid fell during push handoff; cannot approach the inner face")

            entry = skill.get_grasp_pose(actor="laptop", arm=arm, plan=False, point_type="functional",
                contact_point_id=functional_names.index(f"push/lid_{arm}"), quat=skill.get_tcp_pose(arm=arm)[:, 3:],
                contact_frame="fingertip", pre_dis=pre_dis)
            mark = marked_point(f"push/lid_{arm}")
            skill.move_to_pose(arm=arm, target_pose=entry)
            reference_base = base_frame()

            failures = 0
            def attempt(pose):
                nonlocal failures
                result = skill.move_to_pose_local(arm=arm, target_pose=live_target(pose),
                                                 max_attempts=1, on_failure="return",
                                                 max_joint_excursion=.25, max_joint_travel=.45)
                if not result["executed"]:
                    failures += 1
                    if failures == 2 and opening() < self._success_opening:
                        raise RuntimeError(f"Laptop pushing exceeded two planning failures: {result['failure'].failures}")
                return result["executed"]
            # 8. Approach in 1 cm steps, halving on failure, and confirm contact.
            travel, step = 0., .01
            while travel < pre_dis+contact_overlap-1e-6 and opening() < goal-math.radians(.5) and failures < 2:
                distance = min(travel+step, pre_dis+contact_overlap)
                target = skill.move_by_displacement(arm=arm, reference_pose=entry, z=-min(distance, pre_dis),
                                                    move_axis="arm", execute=False)
                point = marked_point(f"push/lid_{arm}")
                target[:, :3] += point[:, :3, 3]-mark[:, :3, 3]-max(0., distance-pre_dis)*point[:, :3, 2]
                if attempt(target):
                    travel = distance
                    if contact("lid", arm):
                        break
                else:
                    step /= 2
            scene.wait(steps=3)
            touching_lid = contact("lid", arm)
            if not touching_lid and opening() < self._success_opening:
                raise RuntimeError(f"Laptop push approach did not establish measured lid contact (env {env})")

            # 9. Push the lid open using the shared two-failure budget.
            base = reference_base = base_frame()
            frame = Pose(skill.get_tcp_pose(arm=arm)).R
            point = marked_point(f"push/lid_{arm}")
            joint_frame = base @ base.new_tensor(hinge)
            axis = sign*joint_frame[:, :3, 2]
            radius = point[:, :3, 3]-joint_frame[:, :3, 3]
            axial = axis*(radius*axis).sum(-1, keepdim=True)
            radial = radius-axial
            start = command = opening()
            crest = max(start, math.radians(min(75., 180.-self.target_angle)))

            def push_target(angle):
                delta = angle-start
                radial_next = math.cos(delta)*radial+math.sin(delta)*torch.linalg.cross(axis, radial)
                if angle > crest:
                    peak = math.cos(crest-start)*radial+math.sin(crest-start)*torch.linalg.cross(axis, radial)
                    up = base[:, :3, 2]
                    radial_next *= (peak*up).sum(-1, keepdim=True)/(radial_next*up).sum(-1, keepdim=True)
                normal = point[:, :3, 2]
                normal = (math.cos(delta)*normal+math.sin(delta)*torch.linalg.cross(axis, normal)
                    +(1-math.cos(delta))*axis*(normal*axis).sum(-1, keepdim=True))
                target = point.clone()
                target[:, :3, :3] = frame
                target[:, :3, 3] = joint_frame[:, :3, 3]+axial+radial_next-.0005*normal
                return skill.get_tcp_pose(arm=arm, reference_pose=Pose.from_matrix(target)[:], source_frame="fingertip")
            step = math.radians(10.)
            while touching_lid and opening() < goal-math.radians(.5) and failures < 2:
                before = opening()
                stop = crest if command < crest-1e-6 else goal
                if stop < goal and before >= stop-math.radians(.5):
                    command = stop
                    continue
                angle = min(command+step, stop)
                if not attempt(push_target(angle)):
                    step /= 2
                    continue
                command = angle
                scene.wait(steps=3)
                after = opening()
                if after < angle-math.radians(.5) and after-before < math.radians(1.):
                    failures += 1
            if opening() < self._success_opening:
                return False
            # 10. Retract after the bounded pushes and evaluate the settled opening.
            skill.move_by_displacement(arm=arm, z=pre_dis, move_axis="arm")
            base_frame()
        # 11. Withdraw the brace and verify that the lid stays open.
        if not self.fix_base:
            skill.move_by_displacement(arm=brace_arm, z=.05)
        scene.wait(steps=60)
        base_frame()
        if opening() < self._success_opening:
            raise RuntimeError("Laptop lid did not remain open after release")

    def _lid_settled(self, observation):
        position, _ = joint_state(observation, "laptop", self.hinge)
        envs = observation.env_ids
        calibration = [self.assets["laptop"].for_env(env).metadata["articulation"]["lid_opening"] for env in envs]
        opening = torch.stack([(position[row]-item["closed_qpos"])/item["qpos_per_opening_radian"]
                               for row, item in enumerate(calibration)])
        base = Pose(observation.read(f"actor/laptop/link/{self.base_link}/pose"))
        table = Pose(observation.read("actor/table/surface_pose").to(base.p.device))
        upright = (base.R[:, :, 2]*table.R[:, :, 2]).sum(-1) >= math.cos(math.radians(10))
        index = observation.metadata["actors"]["laptop"]["joint_names"].index(self.hinge)
        quiet = observation.read("actor/laptop/qvel")[:, index].abs() < .05
        supported = ((base.p[:, 2]-table.p[:, 2]).abs() < .01 if self.fix_base
                     else touching(observation, "laptop_table"))
        return (opening >= self._success_opening) & upright & quiet & supported

    def _lid_opened(self, observation):
        position, _ = joint_state(observation, "laptop", self.hinge)
        envs = observation.env_ids
        calibration = [self.assets["laptop"].for_env(env).metadata["articulation"]["lid_opening"] for env in envs]
        opening = torch.stack([(position[row]-item["closed_qpos"])/item["qpos_per_opening_radian"]
                               for row, item in enumerate(calibration)])
        return opening >= self._success_opening

    @cached_property
    def check(self):
        return Check(name=self.source_task, initial_state="opening", process_nodes=(
            CheckNode(name="opening", targets=(FINISH, "settling"),
                      transitions={FINISH: self._lid_settled, "settling": self._lid_opened}),
            CheckNode(name="settling", targets=(FINISH,), progress=.7,
                      transitions={FINISH: self._lid_settled}),))

    @staticmethod
    def _desktop_height(parts, xy, scale=(1., 1., 1.)):
        """Intersect the vertical line through the laptop with the desk's convex colliders."""
        import numpy as np
        from scipy.spatial import ConvexHull

        heights = []
        for vertices in parts:
            planes = ConvexHull(np.asarray(vertices) * scale).equations
            nz = planes[:, 2]
            intercept = -(planes[:, :2] @ xy + planes[:, 3])
            if (intercept[np.abs(nz) < 1e-8] < -1e-7).any():
                continue
            top = (intercept[nz >= 1e-8] / nz[nz >= 1e-8]).min()
            bottom = (intercept[nz <= -1e-8] / nz[nz <= -1e-8]).max()
            if bottom <= top + 1e-7:
                heights.append(top)
        return max(heights, default=None)

    @staticmethod
    def _brace_pad(skill, robot, arm):
        if robot == "lookie_neo_gripper":
            tip = skill.get_forward_offset(arm=arm, frame="fingertip", reference="tcp")
            return (tip - .015, 0., -.012)
        return (.14 - skill.get_forward_offset(arm=arm, frame="tcp"), 0., -.012)

    @staticmethod
    def _grasp_lid(session, skill, robot, arm, contacts, shallow, verify_approach):
        options = dict(actor="laptop", arm=arm, contact_point_id=contacts, grasp_mode="top_down" if shallow else "side",
                       rotate_num=8 if shallow else 1, verify_approach=verify_approach)
        if robot == "lookie_neo_gripper":
            selection = skill.select_grasp(**options, pre_grasp_dis=.08, grasp_dis=-.008)
            skill.approach(actor="laptop", arm=arm, selection=selection, distance=.08)
            # Orient the open fingers outside the lid before entering along its edge.
            wrist = session.tools("skill", robot="robot", arm=arm, max_attempts=3, debug=session.debug)
            pre = wrist.move_by_displacement(z=-.06, move_axis="arm", execute=False)
            skill.follow_path(arm=arm, target_pose=pre, steps=5)
            contact = wrist.move_by_displacement(z=-.028, move_axis="arm", execute=False)
            wrist.follow_path(target_pose=contact, steps=3)
            wrist.close_gripper()
            return wrist
        skill.grasp_actor(**options, pre_grasp_dis=.08, grasp_dis=-.014 if robot == "aloha-agilex" else 0.)
        return skill

    @staticmethod
    def _configure_lid_hinge(builder, batch, hinge, initial_angle, target_angle):
        """Apply each model's opening calibration and authored holding friction."""
        import math

        rows = batch.entries
        info = batch.for_env(0)
        initial = {name: [item.metadata["articulation"]["default_qpos"].get(name, value) for item in rows]
                   for name, value in info.metadata["articulation"]["default_qpos"].items()}
        for env, item in enumerate(rows):
            calibration = item.metadata["articulation"]["lid_opening"]
            lo, hi = item.joint("lid_hinge")["limits"]
            values = [calibration["closed_qpos"]+calibration["qpos_per_opening_radian"]*math.radians(angle)
                      for angle in (initial_angle, target_angle)]
            if not all(lo <= value <= hi for value in values):
                raise ValueError(f"Laptop {item.path}: requested opening exceeds calibrated hinge limits")
            initial[hinge][env] = values[0]
        from copy import deepcopy
        declaration = builder.scene_layout.actor("laptop")
        options = deepcopy(declaration.options)
        options["joint_positions"] = {name: values[0] for name, values in initial.items()}
        options["initial_qpos"] = initial
        def configure_hinge(prim, stage):
            from pxr import Sdf
            from roboevolve.scene.actor.actors.rigid_body import configure_body
            configure_body(prim, stage, drives=True)
            joint = prim.GetPrimAtPath("Joints/" + hinge)
            holding = joint.GetAttribute("physxJointAxis:angular:staticFrictionEffort").Get()
            joint.CreateAttribute("newton:friction", Sdf.ValueTypeNames.Float).Set(holding)
            joint.CreateAttribute("mjc:solimpfriction", Sdf.ValueTypeNames.FloatArray).Set((.999, .9999, .001, .5, 2.))
        options["configure_prim"] = configure_hinge
        if len(initial) == 1:
            del options["joint_drives"]["extras"]
        builder.configure_actor("laptop", **options)
