"""Tidy two desk items into separate spaces in the lower drawer."""
from roboevolve.observation.utils.values import index_points, is_packed_points
from functools import cache, cached_property
from plugin.check import Check, CheckNode, FINISH
import math
from random import Random
import torch
from dataclasses import replace
from task.tabletop import TabletopTask
from isaaclab.utils.math import pose_inv
from roboevolve.utils.pose import Pose
from task.registry import task
from task.base_task import validate_model_ids
from plugin.randomizer.collision import parts_intersect, transform_parts
from plugin.randomizer.layout import PlacementError
from plugin.randomizer.scene_catalog import load_task_profile
from plugin.randomizer.scene import geometry, recover_creation_pair, resolved_actor
from plugin.interaction.actor import SceneObject
from roboevolve.interface import CreateScene


@task("put_object_cabinet", category="tabletop")
class PutObjectCabinetTask(TabletopTask):
    use_tabletop_collider = True
    source_task = "put_object_cabinet"
    robot_pose_profile = source_task
    aloha_expert = True
    success_criteria_version = 5
    _check_geometry = None
    lower_drawer_closed_tolerance = .012  # metres from the closed joint limit
    drawer_wall_tolerance = .002
    drawer_geometry = {0: ((-.168, -.113, 0.), (.168, .167, .123), .170),
                       1: ((-.0993, -.0637, 0.), (.0993, .1347, .116), .0791)}
    item_names = {
        '048_stapler': 'stapler', '057_toycar': 'toy car', '073_rubikscube': 'puzzle cube',
        '112_tea-box': 'tea box', '113_coffee-box': 'coffee box',
    }

    def __init__(self, **options):
        cabinet_id = options.pop('model_id', None)
        self.model_id = 0 if cabinet_id is None else cabinet_id
        self.object_category = options.pop('object_category', None)
        self.companion_category = options.pop('companion_category', None)
        self.object_y = options.pop('object_y', (-.085, -.060))
        self.companion_y = options.pop('companion_y', (-.210, -.195))
        self.object_id = options.pop('object_id', None)
        self.object_side = options.pop('object_side', 'left')
        validate_model_ids(self.model_id)
        validate_model_ids(self.object_id)
        if self.object_side not in ('left', 'right'):
            raise ValueError("Choose left or right object_side")
        self.place_dock = options.get('robot_name') == 'lookie_neo_gripper' and options.get('robot_pose') is None
        self.align_base = options.get('robot_pose') is None
        super().__init__(**options)
        self.cfg.physics_dt, self.cfg.decimation = 1/240, 4

    def instruction_fields(self, env_id):
        item = self.item_names[self.object_category]
        partner = self.item_names[self.companion_category]
        return {'items': f'the {item} and the {partner}'}

    @staticmethod
    def _item_pair(objects, seed, primary=None, companion=None):
        categories = tuple(dict.fromkeys(row['category'] for row in objects))
        rng = Random(f'{seed}:cabinet')
        primary = primary or rng.choice([c for c in categories if c != companion])
        remaining = [c for c in categories if c != primary]
        companion = companion or rng.choice(remaining)
        if primary not in categories or companion not in remaining:
            raise ValueError("Choose two different cabinet items from the task catalog")
        return primary, companion

    def architecture(self):
        self.model_id = list(self.sample_models(self.model_id, "036_cabinet", kind="articulation"))
        if any(model != 0 for model in self.model_id):
            raise ValueError("put_object_cabinet requires the large drawer (036_cabinet/0)")
        selection = getattr(self, 'scene_selection', None)
        profile = load_task_profile(self.source_task, selection['pool']) if selection else load_task_profile(self.source_task)
        self.object_category, self.companion_category = self._item_pair(
            profile['objects'], self.asset_seed, self.object_category, self.companion_category)
        if selection:
            selection['task_options'].update(object_category=self.object_category, companion_category=self.companion_category)
        kind = 'articulation' if self.object_category == '048_stapler' else 'rigid'
        self.object_id = self.sample_models(self.object_id, self.object_category, kind=kind)
        self.setup_table()
        left = self.object_side == 'left'
        cabinet_x = (.075, .125) if left else (-.125, -.075)
        cabinet_y = (.005, .035)
        object_x = (-.25, -.20) if left else (.185, .225)
        yaw = math.pi/12
        if self.object_category == '048_stapler':
            cabinet_x = (.08, .12) if left else (-.12, -.08)
            cabinet_y = (.005, .005)
            object_x = (-.245, -.21) if left else (.18, .22)
            yaw = math.pi/24
        elif self.object_category == '057_toycar' and not left:
            cabinet_x = (-.125, -.100)
            object_x = (.205, .225)
        self.cabinet = self.add_asset("cabinet", "036_cabinet", self.model_id,
            kind="articulation", x=cabinet_x,
            y=cabinet_y, fix_root_link=True,
            joint_positions={".*": .001}, initial_qpos=(.001, .001), joint_drives={"drawers": {
                "joint_names_expr": [".*"], "stiffness": 0., "damping": 10., "effort_limit_sim": 5.}})
        self.lower_drawer_joint = self.assets['cabinet'].for_env(0).joint('drawer_slide_01')['native_joint_name']
        self.object = self.add_asset("object", self.object_category, self.object_id, kind=kind,
            x=object_x, yaw=(-yaw, yaw),
            y=self.object_y, mass=.01)
        category = self.companion_category
        item = category.split('_', 1)[1].replace('-', '_')
        kind = 'articulation' if category == '048_stapler' else 'rigid'
        model_ids = self.sample_models(None, category, kind=kind)
        secondary_x = (-.215, -.185) if left else (.185, .215)
        options = dict(kind=kind, x=secondary_x, y=self.companion_y, mass=.03 if kind == 'articulation' else .01)
        try:
            self.add_asset(item, category, model_ids, **options)
        except PlacementError as error:
            if not self.randomize or error.asset_name != item:
                raise
            # The primary has been declared, while the rejected companion has only a recipe.
            view = self.env_builder.scene_layout
            plan = self.randomization.actors[item]
            primary = replace(view.actor('object'), pose=self.placements[self.object])
            primary_pose, item_pose = recover_creation_pair(view.observation(), self.asset_resources, primary, plan, error)
            entries = tuple(self.asset_resources.load_actor(kind, path) for path in plan.res_path)
            command = CreateScene(actors=(resolved_actor(plan, entries, item_pose),),
                                  expected_revision=view.revision)
            view.execute(command, actor_poses={'object': primary_pose} if primary_pose is not None else None)
            self.placements[SceneObject(item, 'actor', self)] = plan.pose
        self._items = ('object', item)
        self.floor_vertices = {}
        for name, kind in zip(self._items, (self.object_category, self.companion_category)):
            if kind == '048_stapler':
                links = (self._stapler_vertices(entry.path) for entry in self.assets[name].entries)
                self.floor_vertices[name], self.floor_vertices[f'{name}/link/Head'] = zip(*links)
            else:
                self.floor_vertices[name] = self.collision_vertices(name)
        self._check_geometry = None
        self._configure_drawer_station()

    def reset_session(self, session, *, shuffle=False):
        with self.custom_reset(session, shuffle=shuffle) as should_setup:
            if should_setup:
                actors = {obj.name: pose for obj, pose in self.placements.items()}
                cabinet = actors['cabinet']
                actors['cabinet'] = replace(cabinet, y=tuple(y+.015 for y in cabinet.y))
                options = {'retry_pair': self._items} if self.randomize else {}
                result = session.tools('interaction').place_objects(actors=actors, **options)
                if not result:
                    raise RuntimeError(f'{self.source_task} initial layout rejected: {result.reason}')
        return session
    def run_session(self, session):
        lookie = self.robot_name == 'lookie_neo_gripper'
        agilex = self.robot_name == 'aloha-agilex'
        skill, perception, scene = self.start(session, settle_steps=12 if agilex else 90, max_attempts=3,
                                             planning_group='both_arms' if lookie else None)
        info, joints = self.assets['cabinet'].for_env(session.env_id), perception.describe_actor('cabinet')['joint_names']
        drawer = info.joint('drawer_slide_01')
        lower, arm = joints.index(drawer['native_joint_name']), self.object_side
        holder = 'right' if arm == 'left' else 'left'
        if lookie:
            skill.open_gripper(arm=arm)
            skill.command_gripper(arm=holder, command=.03, unit='device', hold=.25)
        else:
            skill.together_open_gripper()
        items, receiver_key = self._items, 'actor/cabinet/point/functional/env'
        def category_of(name):
            return self.assets[name].for_env(session.env_id).path.parent.name
        def is_primary_stapler(name):
            return agilex and name == 'object' and self.object_category == '048_stapler'
        def pick(name):
            category = category_of(name)
            grasp = dict(lift=.12, pre_grasp_dis=.06)
            if category == '048_stapler' or (category == '057_toycar' and agilex):
                contact = index_points(perception.read(f'actor/{name}/point/contact/env'), (slice(None), 0, 2))
                height = float((contact - perception.read(f'actor/{name}/pose')[:, 2])[0])
                box = self.assets[name].for_env(session.env_id).bbox
                grasp.update(self._item_pinch(skill, arm, self.robot_name, category, box, height))
            if is_primary_stapler(name):
                grasp.update(rotate_num=4, lift=.08)
            skill.pick(actor=name, arm=arm, grasp_mode='top_down', verify_approach=True, **grasp)
        receiver = Pose(index_points(perception.read(receiver_key), (slice(None), 0))).R
        handle = next(i for i, point in enumerate(info.metadata['points']['contact'])
                      if point['base'] == drawer['child_link'].rsplit('/', 1)[-1])
        limits = perception.read('actor/cabinet/qlimits')
        edge_margin, object_margin = .013, .005
        upper = joints.index(info.joint('drawer_slide_02')['native_joint_name'])
        boxes = torch.stack([self.assets[name].for_env(session.env_id).bbox for name in items])
        low, high, overhang = self.drawer_geometry[0]
        depth = (boxes[:, 1, :2] - boxes[:, 0, :2]).norm(dim=1).max() + 2*(edge_margin + object_margin)
        opening = perception.read('actor/cabinet/qpos')[:, upper] + overhang + low[1] + depth.to(limits)
        open_position = opening.clamp(min=limits[:, lower, 0], max=limits[:, lower, 1])
        frame = Pose(skill.get_grasp_pose(actor='cabinet', arm=holder, contact_point_id=handle, plan=False))
        pull = (open_position-perception.read('actor/cabinet/qpos')[:, lower])[:, None]*receiver[:, :, 1]
        poses = self._handle_candidates(skill, holder, frame, pull, self.robot_name)
        selected = skill.select_path(arm=holder, candidates=poses, grasp_mode=None if lookie else 'side')
        skill.move_to_pose(arm=holder, target_pose=selected[:, 0])
        wrist = skill
        if lookie:
            wrist = session.tools('skill', robot='robot', arm=holder, max_attempts=3)
            wrist.follow_path(target_pose=selected[:, 1], steps=8, max_velocity=.4, max_acceleration=.7)
        else:
            skill.move_to_pose(arm=holder, target_pose=selected[:, 1])
        skill.close_gripper(arm=holder)
        def slide(position, *fractions):
            for fraction in fractions:
                q = perception.read('actor/cabinet/qpos').clone()
                q[:, lower] = torch.lerp(q[:, lower], position, fraction)
                wrist.follow_articulation_point(actor='cabinet', arm=holder, contact_point_id=handle, target_qpos=q,
                    max_position_step=.008, max_joint_step=.008, local_motion=True, continuous=True,
                    joint_limit_tolerance=.0003)
                scene.wait(steps=30)
        slide(open_position, .55, 1.)
        measured = perception.read('actor/cabinet/qpos')
        if (measured[:, lower] < open_position-.003).any():
            raise RuntimeError('Lower drawer did not open far enough')
        def plan_entry(name, entry_pose=None):
            qpos = perception.read('actor/cabinet/qpos')
            bounds = qpos.new_tensor([low, high])[None]
            bounds[:, 1, 1] = torch.minimum(bounds[:, 1, 1], qpos[:, lower]-qpos[:, upper]-overhang+.003)
            floor = index_points(perception.read(receiver_key), (slice(None), 0))
            sign = -1 if arm == 'left' else 1
            near, far = (0, 1) if arm == 'left' else (1, 0)
            if name == items[0]:
                bounds[:, far, 0] += sign*.35*(high[0]-low[0])
            else:
                first = self.assets['object'].bounds(perception.read('actor/object/pose'),
                    Pose(floor).to_transformation_matrix(), env_ids=session.env_ids)
                bounds[:, near, 0] = first[far][:, 0] - sign*.004
            yaws = (sign*math.pi/4, 0.)
            if entry_pose is not None:
                rotation = Pose(floor).R.transpose(-1, -2) @ Pose(entry_pose).R
                yaws = (float(torch.atan2(-rotation[0, 0, 2], rotation[0, 1, 2])),)
            tilt = 20. if is_primary_stapler(name) else 45.
            return skill.select_container_entry(actor=name, arm=arm, receiver_pose=floor, bounds=bounds,
                object_bbox=self.assets[name].for_env(session.env_id).bbox.to(qpos),
                lateral_preference='low' if arm == 'left' else 'high', grasp_mode='top_down',
                edge_margin=edge_margin, object_margin=object_margin, front_bias=.03, approach_clearance=.015,
                release_clearance=.003, yaw_angles=yaws, tcp_tilt_degrees=tilt)
        direction = 1. if arm == 'left' else -1.
        aisle = (-.16*direction, -.05, .065)
        for index, name in enumerate(items):
            pick(name)
            entry = plan_entry(name)
            outside = Pose(entry[:, 0]).add_bias(receiver @ entry.new_tensor(aisle), coord='world')[:]
            skill.move_to_pose(arm=arm, target_pose=outside)
            skill.move_to_pose(arm=arm, target_pose=entry[:, 0])
            scene.wait(steps=20)
            kind = category_of(name)
            entry = plan_entry(name, entry_pose=entry[:, 0])
            low_release = is_primary_stapler(name) or (agilex and kind != '048_stapler')
            offset = (0., 0., .035 if low_release else .090)
            skill.move_to_pose(arm=arm, target_pose=Pose(entry[:, 1]).add_bias(receiver @ entry.new_tensor(offset), coord='world')[:])
            scene.wait(steps=30)
            skill.open_gripper(arm=arm, pos=(.5 if agilex else .4) if kind == '048_stapler' else 1.)
            scene.wait(steps=30)
            skill.move_to_pose(arm=arm, target_pose=entry[:, 0])
            if kind == '048_stapler':
                skill.open_gripper(arm=arm)
            scene.wait(steps=60)
            if index + 1 < len(items):
                skill.move_to_pose(arm=arm, target_pose=outside)
            if not bool(self._object_contained(self.check_observation(session), items[:index+1]).all()):
                raise RuntimeError(f'{name} is not resting inside the drawer; closure stopped')
        skill.back_to_origin(arm=arm)
        slide(limits[:, lower, 0], .5, 1.)
        if agilex and (perception.read("actor/cabinet/qpos")[:, lower] > limits[:, lower, 0] + .003).any():
            slide(limits[:, lower, 0], 1.)
        self._release_drawer_handle(skill, holder, -receiver[:, :, 1], agilex=agilex)
        scene.wait(steps=30)

    @staticmethod
    @cache
    def _stapler_vertices(path):
        """Cache each link in its own frame. Base is the stapler's actor frame."""
        from pxr import Usd
        from roboevolve.scene.layout.collision_geometry import usd_collision_geometry

        stage = Usd.Stage.Open(str(path / 'object.usd'))
        return tuple(torch.cat(usd_collision_geometry(stage, f'/World/{link}').vertices)
                     for link in ('Base', 'Head'))

    def _get_check_geometry(self, ref):
        """Keep static geometry in global env order on the observation device."""
        key = ref.device, ref.dtype
        if self._check_geometry is not None and self._check_geometry[0] == key:
            return self._check_geometry[1]

        bounds = ref.new_tensor([self.drawer_geometry[i][:2] for i in self.model_id])
        bounds[:, 0, :2] -= self.drawer_wall_tolerance
        bounds[:, 1, :2] += self.drawer_wall_tolerance
        vertices = {
            name: torch.stack([torch.cartesian_prod(*entry.bbox.T)
                               for entry in self.assets[name].entries]).to(ref)
            for name in self._items if name not in self.floor_vertices
        }
        for name, batches in self.floor_vertices.items():
            count = max(map(len, batches))
            vertices[name] = torch.stack([
                torch.cat((v, v[:1].expand(count - len(v), -1))) for v in batches
            ]).to(ref)
        geometry = bounds, vertices
        self._check_geometry = key, geometry
        return geometry

    def _object_contained(self, observation, items=None):
        points = observation.read('actor/cabinet/point/functional/env')
        if is_packed_points(points):
            poses, starts = points
            floor = poses[starts]
        else:
            floor = points[:, 0]
        bounds, vertices = self._get_check_geometry(floor)
        ids = observation.env_ids
        rows = slice(None) if ids == tuple(range(len(bounds))) else torch.as_tensor(ids, device=floor.device, dtype=torch.long)
        bounds = bounds[rows]

        items = self._items if items is None else items
        parts = [key for key in vertices if key.partition('/')[0] in items]
        poses = torch.stack([floor] + [observation.read(f'actor/{key}/pose') for key in parts])
        transforms = Pose(poses).to_transformation_matrix()
        relative = pose_inv(transforms[0]) @ transforms[1:]
        points = {key: matrix[:, :3, :3] @ vertices[key][rows].transpose(1, 2) + matrix[:, :3, 3:]
                  for key, matrix in zip(parts, relative)}

        def inside(name):
            xyz = points[name]
            head = f'{name}/link/Head'
            if head in points:
                xyz = torch.cat((xyz, points[head]), dim=2)
            low, high = torch.aminmax(xyz, dim=2)
            return ((low[:, :2] >= bounds[:, 0, :2]).all(-1) & (high[:, :2] <= bounds[:, 1, :2]).all(-1)
                    & (low[:, 2].abs() <= .008) & (high[:, 2] <= bounds[:, 1, 2]))

        return torch.stack([inside(name) for name in items]).all(0)

    def _drawer_closed(self, observation):
        qpos = observation.read("actor/cabinet/qpos")
        limits = observation.read("actor/cabinet/qlimits")
        lower = observation.metadata['actors']['cabinet']['joint_names'].index(self.lower_drawer_joint)
        gap = (qpos[:, lower] - limits[:, lower, 0]).abs()
        return gap <= self.lower_drawer_closed_tolerance

    def _contained_and_closed(self, observation):
        return self._object_contained(observation) & self._drawer_closed(observation)

    def _loading_transition(self, observation):
        flags = torch.stack((self._object_contained(observation), self._drawer_closed(observation)), dim=1)
        return [None if not inside else (FINISH if closed else "closing")
                for inside, closed in flags.cpu().tolist()]

    @cached_property
    def check(self):
        return Check(name=self.source_task, initial_state="loading", process_nodes=(
            CheckNode(name="loading", targets=(FINISH, "closing"), router=self._loading_transition),
            CheckNode(name="closing", targets=(FINISH,), progress=.7,
                      transitions={FINISH: self._contained_and_closed}),))

    @staticmethod
    def _drawer_station(view, resources, stance, cabinets, items):
        """Face the lower handle at arm's reach, leaving clearance for the sampled desk legs."""
        surface = Pose(view.read('layout/actor/table/surface_pose'))
        envs = tuple(range(len(stance)))
        _, bodies = geometry(view, resources, envs, omit=('cabinet', *items))
        by_name = {body[0]: body for body in bodies}
        robot, table = by_name['robot'], by_name['table']
        desk_parts = transform_parts(table[5], table[2], table[3])
        forward = surface.R[:, :2, 1]
        facing = surface.add_rotation((0., 0., math.pi/2), coord=surface).q
        for env, cabinet in enumerate(cabinets.entries):
            child = cabinet.joint('drawer_slide_01')['child_link'].rsplit('/', 1)[-1]
            contact = next(point for point in cabinet.metadata['points']['contact'] if point['base'] == child)
            handle_y = contact['matrix'][1][3] + .035
            candidate = stance[env:env+1].clone()
            candidate[:, 3:] = facing[env]
            for reach in (.58, .61, .64, .69, .74):
                candidate[:, :2] = surface.p[env, :2] + (handle_y-reach)*forward[env]
                chassis = transform_parts((robot[5][env],), Pose(candidate), robot[3])[0]
                if not parts_intersect(chassis, desk_parts[env], .03):
                    stance[env] = candidate[0]
                    break
        return stance

    @staticmethod
    def _item_pinch(skill, arm, robot, category, box, height):
        if category == '057_toycar':
            # Pinch the car body below its roof, with preload relative to the measured body width.
            bottom, top = box[:, 2]
            depth = float(bottom + (top - bottom) / 3)
            return dict(contact_point_id=(0, 1), grasp_dis=depth-height)
        depth, closing = .016, .14
        if robot == 'lookie_neo_gripper':
            # Leave the pads 8 mm off the desk and close inside the width of this item.
            depth = .008 + skill.get_forward_offset(arm=arm, frame='fingertip', reference='tcp')
            closing = .65 * float(box[1, 0] - box[0, 0]) / .10
        return dict(contact_point_id=(0, 1), rotate_num=1, grasp_dis=depth-height, gripper_pos=0. if robot == "aloha-agilex" else closing, lift=.14)

    @staticmethod
    def _handle_candidates(skill, arm, frame, pull, robot):
        yaw = (0., -1., 1.) if robot == 'lookie_neo_gripper' else (-1., 0., 1.)
        angles = frame.p.new_zeros(3, 3)
        angles[:, 2] = frame.p.new_tensor(yaw) * (math.pi/6)
        rotations = frame.R[:, None] @ Pose.identity(device=frame.p.device).add_rotation(angles).R
        if robot == 'lookie_neo_gripper':
            # The wrist flange is off-axis. Register the tips on the far side of the handle.
            depth = .012 - skill.get_forward_offset(arm=arm, frame='fingertip', reference='tcp')
        else:
            depth = skill.get_forward_offset(arm=arm, frame='tcp') - .144
        grip = frame.p[:, None] + depth * rotations[..., 0]
        poses = frame.to_transformation_matrix()[:, None, None].repeat(1, len(angles), 3, 1, 1)
        poses[..., :3, :3] = rotations[:, :, None]
        pre = .10 if robot == 'lookie_neo_gripper' else .056
        poses[..., :3, 3] = torch.stack((grip - pre*rotations[..., 0], grip, grip - pull[:, None]), dim=2)
        return Pose.from_matrix(poses)[:]

    def table_configurator(self):
        from pxr import Sdf, Usd, UsdPhysics
        configure = super().table_configurator()

        def configure_table(prim, stage):
            configure(prim, stage)
            for shape in Usd.PrimRange(prim):
                if shape.HasAPI(UsdPhysics.CollisionAPI):
                    shape.CreateAttribute('mjc:priority', Sdf.ValueTypeNames.Int).Set(1)
                    shape.CreateAttribute('mjc:solref', Sdf.ValueTypeNames.DoubleArray).Set([.002, 1.])

        return configure_table

    def _configure_drawer_station(self):
        """Author lower-drawer contact and place the robot at the sampled cabinet."""
        from pxr import Sdf, Usd
        configure_cabinet = self.env_builder.scene_layout.actor('cabinet').options['configure_prim']
        def configure_floor(prim, stage):
            configure_cabinet(prim, stage)
            for mesh in Usd.PrimRange(prim.GetChild('Links').GetChild('drawer_01')):
                if mesh.GetName() in ('Drawer0_Floor_0001', 'ConvexPart_00005', 'ConvexPart_00006'):
                    mesh.CreateAttribute('mjc:priority', Sdf.ValueTypeNames.Int).Set(1)
                    mesh.CreateAttribute('mjc:solref', Sdf.ValueTypeNames.DoubleArray).Set([.002, 1.])
        self.env_builder.configure_actor('cabinet', configure_prim=configure_floor)
        layout = self.env_builder.scene_layout
        view = layout.observation()
        shift = (view.read('layout/actor/table/surface_pose')[:, 1] - .10).clamp_max(0.)
        if self.place_dock or (self.align_base and shift.any()):
            from plugin.randomizer.scene import resolve_place
            stance = view.read('layout/robot/robot/pose').clone()
            if self.place_dock:
                stance = PutObjectCabinetTask._drawer_station(view, self.asset_resources, stance, self.assets['cabinet'], self._items)
            else:
                stance[:, 1] += shift
            layout.execute(resolve_place(view, self.asset_resources, (('robot', 'robot', Pose(stance)),), env_ids=tuple(range(len(stance)))))

    @staticmethod
    def _release_drawer_handle(skill, holder, opening_axis, *, agilex):
        """Clear the AgileX fingers horizontally, opening halfway before retreat."""
        skill.open_gripper(arm=holder, pos=.5)
        if agilex:
            start = Pose(skill.get_tcp_pose(arm=holder))
            skill.move_to_pose(arm=holder, target_pose=start.add_bias(.065 * opening_axis, coord="world")[:])
        else:
            skill.move_by_displacement(arm=holder, z=.065, move_axis="arm")
        skill.open_gripper(arm=holder)
