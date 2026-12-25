"""Unscrew a tube cap using bounded physical strokes and a second stabilizing arm."""
from functools import cached_property, lru_cache
import math
import torch
from plugin.check import Check, CheckNode, FINISH
from roboevolve.utils.pose import Pose, math_utils, quaternion_slerp
from task.autobio import AutobioScrewTask
from task.registry import task


@task('autobio.screw_loose', category="autobio")
class AutobioScrewLooseTask(AutobioScrewTask):
    source_task = 'autobio_screw_loose'
    max_cap_separation = 4.0  # metres; outside the reach of either arm
    early_failure_states = ('tube_outside_initial_well', 'cap_wall_intersects_tube', 'cap_out_of_workspace', 'cap_dropped')
    aloha_expert = True
    shoulder_height = .01588  # Start of the straight wall above the conical base.
    lip_height = .11465
    sleeve_bottom = .10731

    def architecture(self):
        rng = self.setup_lab(profile='screw_loose')
        if not self.integrated_arms:
            self.tube_robot = self.create_robot(name='tube_robot', res_path=self.robot_name, instance_index=1)
        rack, rack_info, slot, wells = self.screw_wells(rng)
        self.initial_well = torch.tensor([p['matrix'] for p in rack_info.metadata['points']['functional']])[slot, :2, 3]
        self.rack_top = float(rack_info.bbox[1, 2])
        tube = Pose.from_matrix(wells[torch.arange(len(slot)), slot])[:]
        tube[:, 3:] = tube.new_tensor((0., 0., -2**-.5, 2**-.5))
        self.create_screw_assembly(rack, tube, tube, profile='screw_loose', seed=rng.initial_seed(),
                                   wall_contacts=self.cap_wall_contacts() if self.agilex else None,
                                   max_cap_separation=self.max_cap_separation)
        if self.agilex:
            cylinder = self.assets['cap'].model['autobio']['derived_changes']['contact_geoms'][0]
            self.cap_bound = math.hypot(*cylinder['size'])

    @classmethod
    def cap_wall_contacts(cls):
        """Contact between the measured hollow cap and the outer tube neck (metres)."""
        # The solid cap cylinder is for the fingers only. The sleeve has a 15 mm bore.
        inner, outer = .015, .01754
        bottom, ceiling, top = cls.sleeve_bottom, .11765, .11965
        sectors = 16

        def geom(name, kind, size, position, yaw=0.):
            return dict(name=name, type=kind, size=size, position=position,
                        quaternion=[math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)])

        roof = geom('lid_roof', 'cylinder', [outer, (top - ceiling) / 2], [0., 0., (top + ceiling) / 2])
        walls = [roof]
        mid = (inner + outer) / 2
        half_size = [(outer - inner) / 2, outer * math.tan(math.pi / sectors), (ceiling - bottom) / 2]
        for i in range(sectors):
            angle = math.tau * i / sectors
            center = [mid * math.cos(angle), mid * math.sin(angle), (bottom + ceiling) / 2]
            walls.append(geom(f'lid_side_{i}', 'box', half_size, center, angle))
        base, lip = cls.shoulder_height, cls.lip_height
        neck = geom('neck', 'cylinder', [.01397, (lip - base) / 2], [0., 0., (lip + base) / 2])
        # Normal contact prevents wall crossings. The authored threads still provide tangential resistance.
        low, high = .10274, .11285
        crest = geom('crest', 'cylinder', [.01457, (high - low) / 2], [0., 0., (high + low) / 2])
        # The wider thread crests can touch the sleeve below the smooth lip.
        contacts = [(wall, neck) for wall in walls] + [(side, crest) for side in walls[1:]]
        pairs = [dict(first={'actor': 'cap', 'geom': wall['name']}, second={'actor': 'tube', 'geom': part['name']},
                      condim=1, friction=[0.] * 5, solref=[.004, 1.], solimp=[.95, .99, .0003, .5, 2.])
                 for wall, part in contacts]
        return {'cap': walls, 'tube': [neck, crest]}, pairs

    def run_episode(self, session):
        # 1. Settle the rack and open both grippers.
        _, perception, _ = self.start(session, settle_steps=10, max_attempts=2)
        def stop_if_failed():
            result = self.check_result(session)
            if result.failure[0]:
                raise RuntimeError(result.task_state[0])
        stop_if_failed()
        skill, tube_skill = self.screw_hands(session)
        opened, cap_grip, tube_grip = (1., 0., 0.) if self.agilex else ((.07, 0., 0.) if self.integrated_arms else (.037, .02, .005))
        grip_unit = 'normalized' if self.agilex else 'device'
        if self.agilex:
            skill.together_open_gripper()
        else:
            initial_opening = .06 if self.integrated_arms else .030
            skill.command_gripper(command=initial_opening, unit='device', hold=.4)
            tube_skill.command_gripper(command=initial_opening, unit='device', hold=.4)
        tube_pose = perception.read('actor/tube/pose')
        pose_device = tube_pose.device
        frame = Pose([0., 0., 0., 0., 0., -2**-.5, 2**-.5], device=pose_device).to_transformation_matrix()
        lookie = self.robot_name == 'lookie_neo_gripper'
        arc = math.radians(60. if lookie else 48. if self.agilex else 72.)
        tube = tube_pose[:, :3]
        if self.agilex:
            seated = Pose(perception.read('actor/cap/pose')).rebase(to_coord=Pose(perception.read('actor/tube/pose')))
            last_yaw = torch.atan2(seated.R[:, 1, 0], seated.R[:, 0, 0])
            rotation_sum = torch.zeros_like(last_yaw)
            seated_height = seated.add_bias((0., 0., self.cap_contact_height)).p[:, 2]
        down = frame @ Pose([0., 0., 0., 0., 2**-.5, 0., 2**-.5], device=pose_device).to_transformation_matrix()
        if self.agilex:
            # Center the cap stroke on the shoulder-to-tube bearing, including randomized rack slots.
            reach = tube - perception.read('robot/robot/link/fr_base_link/pose')[:, :3]
            yaw = torch.atan2(reach[:, 1], reach[:, 0]) - arc / 2
            angles = torch.stack((torch.zeros_like(yaw), torch.full_like(yaw, math.radians(65)), yaw), dim=-1)
            down = Pose.identity(device=tube.device).add_rotation(angles).to_transformation_matrix()
        side = Pose.identity(device=pose_device).add_rotation(
            (0., 0., math.pi/4 if self.integrated_arms else 0.)
        ).to_transformation_matrix()
        meet = torch.cat((perception.read('actor/table/pose')[:, :2], perception.read('actor/table/surface_pose')[:, 2:3]), dim=-1)
        meet += tube.new_tensor((0., self.workspace_y - (.06 if self.integrated_arms else 0.), .226))
        def move(position, orientation, control=skill, *, free_space=False, approach=False):
            stop_if_failed()
            pose = torch.cat((position, Pose.from_matrix(orientation.to(position)).q.expand(len(position), 4)), dim=-1)
            if free_space:
                control.move_to_pose(target_pose=pose)
            elif self.agilex and approach:
                control.move_to_pose_local(target_pose=pose, max_joint_excursion=.35, max_joint_travel=.45)
            else:
                control.follow_path(target_pose=pose, steps=5, max_velocity=3., max_acceleration=2.5, hold=.2)
        # 2. Approach the cap and brace the tube for the first turn.
        if lookie:
            down = Pose.identity(device=pose_device).add_rotation(
                (0., math.radians(80.), math.radians(170.))
            ).to_transformation_matrix()
            side = Pose.identity(device=pose_device).add_rotation(
                (0., 0., math.radians(50.))
            ).to_transformation_matrix()
        vx = self.robot_name == 'autobio-aloha-vx300s'
        in_rack = self.agilex or vx
        forward = side.to(tube)[:, :3, 0]
        body_height = .035 if lookie else .085 if self.agilex else .065 if in_rack else .057325
        pre = tube + tube.new_tensor([0., 0., body_height]) - .075*forward if in_rack else meet + meet.new_tensor([0., 0., -.055]) - .1*forward
        def brace_tube():
            body = Pose(perception.read('actor/tube/pose'))
            insertion = .001 if lookie else .005 if self.integrated_arms else .008
            hold = body.p + body_height*body.R[:, :, 2] + insertion*forward
            move(hold, side, tube_skill, free_space=self.agilex)
            tube_skill.command_gripper(command=tube_grip, unit=grip_unit, hold=.4)
        contact_height = self.cap_contact_height if self.integrated_arms else .125
        if lookie:
            # With the assembly clear of the rack the left pads can brace the lower tube.
            approach = down.to(tube)[:, :3, 0]
            cap = Pose(perception.read('actor/cap/pose')).add_bias((0., 0., self.cap_contact_height)).p
            pinch = cap - .001 * approach
            move(pinch - .060 * approach, down, free_space=True)
            move(pinch, down)
            skill.command_gripper(command=cap_grip, unit=grip_unit, hold=.4)
            move(skill.get_tcp_pose()[:, :3] + tube.new_tensor((0., 0., .10)), down)
            move(skill.get_tcp_pose()[:, :3] + tube.new_tensor((-.025, -.110, -.040)), down)
            body = Pose(perception.read('actor/tube/pose'))
            hold = body.add_bias((0., 0., body_height)).p + .001 * forward
            move(hold - .070 * forward, side, tube_skill, free_space=True)
        else:
            if vx:  # Brace the occupied rack row before the cap hand crosses it.
                move(pre, side, tube_skill, free_space=True)
                brace_tube()
                tube = perception.read('actor/tube/pose')[:, :3]
            move(tube+tube.new_tensor([0., 0., .205 if vx else .14]), down, free_space=True)
            move(tube+tube.new_tensor([0., 0., contact_height]), down, approach=True)
            if not vx:
                move(pre, side, tube_skill, free_space=True)
            skill.command_gripper(command=cap_grip, unit=grip_unit, hold=.4)
            if not in_rack:
                tcp = skill.get_tcp_pose()[:, :3]
                move(tcp+tcp.new_tensor([0., 0., .1]), down)
                move(meet, down)
        if not vx:
            brace_tube()
        # 3. Unscrew in measured strokes until the thread clears.
        nut, bolt = (self.assets[name].metadata['mechanisms']['threads'][0] for name in ('cap', 'tube'))
        pitch = nut['pitch']
        thread_span = (bolt['high'] - nut['low']) * pitch
        turns = (thread_span + nut['gauge'] + bolt['gauge'])/pitch
        fraction = torch.linspace(0., 1., 13 if lookie else 5 if self.agilex else 81, device=tube.device)[1:]  # 12° per AgileX interval.
        angles = arc*fraction
        def crest_reached():
            if self._uses_thread_guide:
                return perception.read('sensor/screw/thread_released').all()
            cap, tube = (Pose(perception.read(f'actor/{name}/pose')) for name in ('cap', 'tube'))
            axis = tube.R[:, :, 2]
            offset = cap.add_bias(nut['position']).p - tube.add_bias(bolt['position']).p
            rim = nut['radius'] * torch.linalg.cross(cap.R[:, :, 2], axis).norm(dim=-1)
            # Measured contact already includes the tooth gauges. At the crest the fingers can lift directly.
            return ((offset*axis).sum(-1) + rim >= thread_span).all()
        def disengaged():
            stop_if_failed()
            clear = (perception.read('sensor/screw/contacts')[:, -2] == 0).all()
            return clear and (not (self.agilex or lookie) or crest_reached())
        def grasp_center():
            cap = Pose(perception.read('actor/cap/pose'))
            if lookie:
                return cap.add_bias((0., 0., self.cap_contact_height)).p - .001 * approach
            return cap.add_bias((0., 0., contact_height)).p
        if self.agilex:
            names = perception.describe('robot')['joint_names']
            right = [names.index(f'fr_joint{i}') for i in range(1, 7)]
        for stroke in range(math.ceil(2*math.pi*turns/arc)):
            if stroke or not self.agilex:
                skill.command_gripper(command=cap_grip, unit=grip_unit, hold=.4)
            start = Pose(skill.get_tcp_pose()).to_transformation_matrix()
            live_cap = Pose(perception.read('actor/cap/pose'))
            body = Pose(perception.read('actor/tube/pose'))
            axis, cap_axis = body.R[:, :, 2], live_cap.R[:, :, 2]
            grip_offset = live_cap.p + self.cap_contact_height*cap_axis - body.p
            center = body.p + (grip_offset*axis).sum(-1, keepdim=True)*axis
            align = torch.linalg.cross(cap_axis, axis, dim=-1)
            tilt = torch.atan2(align.norm(dim=-1), (cap_axis*axis).sum(-1)).clamp_max(math.radians(4.))
            rotation = (math_utils.matrix_from_quat(math_utils.quat_from_angle_axis(angles.expand(len(axis), -1), axis[:, None]))
                        @ math_utils.matrix_from_quat(math_utils.quat_from_angle_axis(fraction*tilt[:, None], align[:, None])))
            path = start[:, None].expand(-1, len(angles), -1, -1).clone()
            path[:, :, :3, :3] = rotation @ start[:, None, :3, :3]
            path[:, :, :3, 3] = center[:, None] + (rotation @ (start[:, :3, 3]-center)[:, None, :, None]).squeeze(-1)
            rise = pitch * arc / math.tau
            if self.agilex:
                # Re-indexing can let the cap settle back. Recover its measured
                # helical lead gradually, without pushing down on the closed end.
                relative = live_cap.rebase(to_coord=body)
                yaw = torch.atan2(relative.R[:, 1, 0], relative.R[:, 0, 0])
                change = yaw - last_yaw
                rotation_sum += torch.atan2(change.sin(), change.cos())
                last_yaw = yaw
                height = (grip_offset * axis).sum(-1)
                # Guide the measured pinch center back onto the tube axis as the wrist turns.
                eccentricity = grip_offset - height[:, None] * axis
                recenter = (rotation @ eccentricity[:, None, :, None]).squeeze(-1)
                path[:, :, :3, 3] -= fraction[None, :, None] * recenter
                error = seated_height + pitch * rotation_sum / math.tau - height
                rise = (rise + error.clamp(min=-rise, max=nut['gauge']))[:, None, None]
            path[:, :, :3, 3] += axis[:, None] * fraction[None, :, None] * rise
            rewind = []
            for segment in Pose.from_matrix(path)[:].chunk(2 if self.agilex or lookie else 1, dim=1):
                # At the last crest probe axially so another twist cannot knock the cap sideways.
                if self.agilex:
                    stop_if_failed()
                    if crest_reached():
                        break
                    rewind.append(perception.read('robot/robot/qpos')[:, right].clone())
                elif disengaged():
                    break
                skill.follow_path(poses=segment, max_velocity=4. if self.agilex else 3.,
                                  max_acceleration=4. if self.agilex else 2.5, hold=.1 if self.agilex else .2,
                                  max_skipped_waypoints=-1 if self.agilex else 0)
            if self.agilex and crest_reached() and not disengaged():
                # At the last crest, clear the tooth gauges with the fingers closed before a regrip.
                wrist = Pose(skill.get_tcp_pose())
                axis = Pose(perception.read('actor/tube/pose'))
                probe = wrist.add_bias((0., 0., nut['gauge'] + bolt['gauge']), coord=axis)
                skill.move_to_pose_local(target_pose=probe[:], on_failure='return')
            if disengaged():
                # 4. Lift the detached cap along the tube axis.
                end = Pose(skill.get_tcp_pose())
                pivot = Pose(perception.read('actor/tube/pose'))
                pivot.p = Pose(perception.read('actor/cap/pose')).add_bias((0., 0., self.cap_contact_height)).p
                weight = end.p.new_tensor((1/3, 2/3, 1.) if self.agilex else (0., .2, .4, .6, .8, 1.))[None, :, None]
                for height in ((.012, .024) if self.agilex else (.045,)):
                    lifted = end.add_bias((0., 0., height), coord=pivot)
                    start = skill.get_tcp_pose()[:, None]
                    poses = torch.cat((torch.lerp(start[..., :3], lifted.p[:, None], weight),
                                       quaternion_slerp(start[..., 3:], lifted.q[:, None], weight)), -1)
                    skill.follow_path(poses=poses, max_velocity=.45 if self.agilex else 3.,
                                      max_acceleration=.8 if self.agilex else 2.5, hold=.15 if self.agilex else .2)
                if self.agilex:
                    # Keep the right fingers closed as the elbow lifts the free cap clear of the rim.
                    joints = right[1:3]
                    elbow = perception.read('robot/robot/qpos')[:, joints]
                    target = elbow + elbow.new_tensor((-.16, -.10))
                    skill.move_arm_joints(joints=joints, targets=target[:, None], ticks=46)
                    session.scene.wait(steps=8)
                return
            # Half-open for wrist indexing beside the other hand, then grasp the same cap again.
            skill.command_gripper(command=.5 if self.agilex else opened, unit=grip_unit, hold=.4)
            back = down if in_rack or self.integrated_arms else frame @ Pose(
                [0., 0., 0., .430454196, .560977785, -.430454196, .560977785],
                device=pose_device,
            ).to_transformation_matrix()
            if self.agilex:
                # Retrace the two measured arm configurations with the fingers clear of the cap.
                if rewind:
                    skill.move_arm_joints(joints=right, targets=torch.stack(rewind[::-1], dim=1), ticks=14)
            else:
                grip = grasp_center()
                clearance = grip.new_tensor([0., 0., .035])
                move(grip+clearance, path[:, -1])
                move(grip+clearance, back, free_space=True)
            center = grasp_center()
            if self.agilex:
                shoulder = perception.read('robot/robot/link/fr_base_link/pose')[:, :3]
                back = self._centered_regrip(Pose.from_matrix(down), shoulder, center, math.degrees(arc)).to_transformation_matrix()
            move(center, back, approach=self.agilex)

    def _initial_rack_misaligned(self, observation):
        rack = Pose(observation.read('actor/rack/pose'))
        tube = Pose(observation.read('actor/tube/pose')).rebase(to_coord=rack)
        center = self.initial_well[list(observation.env_ids)].to(tube.p)
        axis = tube.R[:, :, 2]
        # At the upper plate the 50 mL shaft has ~1 mm of radial play. Allow 0.5 mm for contact.
        dz = self.rack_top - tube.p[:, 2]
        offset = (tube.p[:, :2] - center) * axis[:, 2:] + dz[:, None] * axis[:, :2]
        return offset.norm(dim=-1) > .0015 * axis[:, 2]

    @classmethod
    @lru_cache(maxsize=4)
    def _tube_wall_points(cls, device, dtype):
        # Interior of the 50 mL tube wall (12.97–13.92 mm radii), including the threaded neck.
        angle = torch.arange(32, device=device, dtype=dtype) * (2 * math.pi / 32)
        z = torch.arange(math.ceil(cls.shoulder_height * 1000), math.ceil(cls.lip_height * 1000),
                         device=device, dtype=dtype) * .001
        z, angle = torch.meshgrid(z, angle, indexing='ij')
        return torch.stack((.0135 * angle.cos(), .0135 * angle.sin(), z), -1).reshape(-1, 3)

    def _cap_wall_intersects_tube(self, observation):
        cap = Pose(observation.read('actor/cap/pose'))
        tube = Pose(observation.read('actor/tube/pose')).rebase(to_coord=cap)
        points = self._tube_wall_points(tube.p.device, tube.p.dtype) @ tube.R.transpose(1, 2) + tube.p[:, None]
        radius = points[..., :2].norm(dim=-1)
        z = points[..., 2]
        # Strictly inside the visible cap's side wall or closed top, excluding its hollow and thread clearance.
        sleeve = (radius > .0153) & (radius < .0168) & (z > .10765) & (z < .1173)
        roof = (radius < .0168) & (z > .1185) & (z < .1193)
        return (sleeve | roof).any(dim=-1)

    def _cap_out_of_workspace(self, observation):
        cap = observation.read('actor/cap/pose')[:, :3]
        tube = observation.read('actor/tube/pose')[:, :3]
        return (cap - tube).square().sum(dim=1) > self.max_cap_separation ** 2

    @property
    def _uses_thread_guide(self):
        # The native Newton solver publishes this sensor; LambdaSim uses SDF contacts.
        return self.agilex and self.cfg.physics == 'mujoco-autobio'

    def _cap_dropped(self, observation):
        # The asset origin is at the tube base, far below the actual cap.
        cap = Pose(observation.read('actor/cap/pose'))
        center_z = cap.p[:, 2] + self.cap_contact_height * cap.R[:, 2, 2]
        # The fixed rack stays put even if the other hand lifts the tube.
        below = center_z + self.cap_bound < observation.read('actor/rack/pose')[:, 2].to(center_z) + self.rack_top
        unheld = (observation.read('sensor/screw/contacts')[:, :-2].chunk(2, dim=1)[0] == 0).all(dim=1)
        return below & unheld & observation.read('sensor/screw/thread_released')[:, 0].bool()

    def _cap_loosened(self, observation):
        cap = Pose(observation.read('actor/cap/pose')).to_transformation_matrix()
        tube = observation.read('actor/tube/pose')
        height = (cap @ self.cap_frame.to(cap))[:, 2, 3]-tube[:, 2]
        contacts = observation.read('sensor/screw/contacts')
        cap_hand = contacts[:, :-2].chunk(4, dim=1)[0]  # Cap fingers precede the tube and thread pairs.
        lifted = (height > .15) & (cap_hand > 0).any(dim=1)
        if self._uses_thread_guide:
            released = observation.read('sensor/screw/thread_released')[:, 0].bool()
            return lifted & released & (contacts[:, -2:] == 0).all(dim=1)
        return lifted & (contacts[:, -2] == 0)

    @cached_property
    def check(self):
        failures = {"cap_out_of_workspace": self._cap_out_of_workspace,
                    "cap_wall_intersects_tube": self._cap_wall_intersects_tube}
        if self._uses_thread_guide:
            failures['cap_dropped'] = self._cap_dropped
        initial = {**failures, "tube_outside_initial_well": self._initial_rack_misaligned,
                   "working": lambda obs: [True] * len(obs.env_ids)}
        # CheckManager advances at most one node per revision, independently per env.
        def hold(name, target):
            return CheckNode(name, transitions={**failures, target: self._cap_loosened,
                                                "working": lambda obs: [True] * len(obs.env_ids)})
        return Check(name=self.source_task, initial_state="initial", process_nodes=(
            CheckNode("initial", transitions=initial),
            CheckNode("working", transitions={**failures, "lifting": self._cap_loosened}),
            hold("lifting", "holding"),
            hold("holding", FINISH),
            CheckNode("tube_outside_initial_well", failure=True),
            *(CheckNode(name, failure=True) for name in failures)))

    @staticmethod
    def _centered_regrip(wrist, shoulder, center, sweep):
        """Center the next signed rotation on the line from the shoulder to the cap."""
        direction = center - shoulder
        bearing = torch.atan2(direction[:, 1], direction[:, 0])
        heading = torch.atan2(wrist.R[:, 1, 0], wrist.R[:, 0, 0])
        turn = torch.zeros_like(wrist.p)
        turn[:, 2] = bearing - heading - math.radians(sweep) / 2
        result = Pose(wrist[:].clone())
        result.q = wrist.add_rotation(turn, coord="world").q
        return result
