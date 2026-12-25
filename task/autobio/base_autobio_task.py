"""Shared setup for AutoBio tasks on the native MuJoCo-AutoBio backend."""

import json
from pathlib import Path
import tempfile

import torch
import yaml

from plugin.randomizer.declarations import episode_generators
from roboevolve.utils.pose import Pose
from task.base_task import BaseTask
from task.workbench import WorkbenchScene, workbench_robot_pose


class TubeTransferInstructions:
    """Both tube transfer implementations use the same prompts and arm assignment."""

    def instruction_fields(self, env_id):
        if not self.agilex:
            return dict(source="the source rack", target="the target rack", lead="", arm_suffix="")
        arm = "left" if self.left_source[env_id] else "right"
        return dict(source=f"the {arm} rack", target="the center rack",
                    lead=f"With the {arm} arm, ", arm_suffix=f" with the {arm} arm")

    def instruction(self, env_id: int) -> str:
        if not self.agilex:
            return super().instruction(env_id)
        arm = "left" if self.left_source[env_id] else "right"
        return f"With the {arm} arm, move the tube from the {arm} rack into an open hole in the center rack."


class LabDraws:
    """Independent episode draws, with a World stream for replicated fixtures."""

    def __init__(self, task, world):
        self.world = world
        self.count = task.asset_num_envs
        self.rows = None
        ids = getattr(task, "episode_ids", None)
        if ids is not None:
            _, self.rows = episode_generators(task.replay_key, ids, self.count)

    def randint(self, low, high):
        if self.rows is None:
            return torch.randint(low, high, (self.count,), generator=self.world)
        return torch.stack([torch.randint(low, high, (), generator=row) for row in self.rows])

    def rand(self, width):
        if self.rows is None:
            return torch.rand(self.count, width, generator=self.world)
        return torch.stack([torch.rand(width, generator=row) for row in self.rows])


class AutobioTask(WorkbenchScene, BaseTask):
    """White lab table, front camera, ``mujoco_autobio`` physics and a per-run native robot cache.

    Subclasses keep their assets, motions and Check graph. ``default_robot`` and
    ``default_robot_pose`` only fill options the caller did not pass. Scenes use
    explicit native poses, so the inherited ``reset_session`` has nothing to place.
    """
    default_physics = 'mujoco-autobio'
    robot_cache_root = Path('.cache/autobio_robot').resolve()
    success_criteria_version = 'autobio_beta_v1'
    default_robot = None
    default_robot_pose = None
    head_camera_view = {"eye": (0., -1.2, .626),
                        "target": (0., -.2600107774457453, .2847958653799049)}

    def __init__(self, **options):
        options.setdefault('robot_name', self.default_robot)
        options.setdefault('table', {'res_path': 'desk/3FO4AYGVYYEB', 'pose': (0., 0., .449, 0., 0., 0., 1.)})
        if self.default_robot_pose is not None:
            options.setdefault('robot_pose', self.default_robot_pose)
        super().__init__(**options)
        self.integrated_arms = self.robot_name == 'lookie_neo_gripper'
        builder_type = type(getattr(self, 'env_builder', None))
        self.cfg.physics = getattr(builder_type, 'autobio_physics', self.default_physics)
        self.cfg.physics_dt, self.cfg.decimation = .002, 25
        if self.integrated_arms:
            self.cfg.physics_dt, self.cfg.decimation = 1/600, 10

    def setup_lab(self, *, profile=None):
        """Declare the table, robot and (with sensors) head camera, then return the layout RNG for this seed."""
        if not self.integrated_arms:
            self.robot_cache_root.mkdir(parents=True, exist_ok=True)
            # The robot factory refuses to overwrite a differing planner file, so each
            # run writes its own directory instead of sharing one cache.
            self.cfg.robot['cache_dir'] = tempfile.mkdtemp(prefix='run_', dir=self.robot_cache_root)
            if profile is not None:
                self.cfg.robot['profile'] = profile
        self.setup_table()
        if self.cfg.robot['include_sensors'] and not self.integrated_arms:
            self.add_camera("head_camera", **self.head_camera_view, parent="table", fovy=45.)
        return torch.Generator().manual_seed(1234 if self.asset_seed is None else self.asset_seed)

    def add_camera(self, name, *, eye, target, parent="table", fovy=None, hfov=None,
                   width=320, height=240, near=.01, far=30., data_types=("rgb", "depth")):
        """Declare a camera in tabletop-surface or env coordinates, independent of the robot."""
        from isaaclab.sensors import CameraCfg
        from isaaclab.sim import PinholeCameraCfg
        from roboevolve.scene.sensor import SensorCfg
        from roboevolve.scene.sensor.sensors.camera import aperture_from_fov, look_at_offset

        view = look_at_offset(eye, target)
        if parent == "table":
            surfaces = {tuple(self.assets['table'].for_env(env).metadata['surface']['pose'])
                        for env in range(self.asset_num_envs)}
            if len(surfaces) != 1 or not torch.all(torch.as_tensor(self.table_options.get('scale', 1.)) == 1):
                raise ValueError('Task camera requires one unscaled table surface shared by every env')
            local = Pose.from_matrix(Pose(surfaces.pop(), device='cpu').to_transformation_matrix()
                                     @ Pose([*view.pos, *view.rot], device='cpu').to_transformation_matrix())
            view = CameraCfg.OffsetCfg(pos=tuple(local.p.reshape(-1).tolist()),
                                       rot=tuple(local.q.reshape(-1).tolist()), convention=view.convention)
        if fovy is not None:
            vertical = aperture_from_fov(fovy)
            horizontal = vertical*width/height
        else:
            horizontal = aperture_from_fov(hfov)
            vertical = horizontal*height/width
        camera = CameraCfg(prim_path=name, width=width, height=height,
            update_period=0., update_latest_camera_pose=True, data_types=list(data_types),
            spawn=PinholeCameraCfg(focal_length=24., vertical_aperture=vertical,
                horizontal_aperture=horizontal, clipping_range=(near, far)), offset=view)
        return self.create_sensor(SensorCfg(name, parent=parent, prim_path=name,
                                           requires_render=True, native_cfg=camera))

    def embodiment_data(self, name):
        """Parse one YAML/JSON file of the selected embodiment in the asset library."""
        path = self.asset_resources.assets_root / 'embodiments' / self.robot_name / name
        text = path.read_text()
        return yaml.safe_load(text) if path.suffix in ('.yml', '.yaml') else json.loads(text)


class AutobioScrewTask(AutobioTask):
    """The cap and tube tasks share the rack, contact sensor and working height."""

    use_tabletop_collider = True
    default_robot = 'aloha-agilex'
    agilex_table = 'desk/3FO4AYGVYYEB_short'
    camera_lookat = (0., 0., 1.)

    def __init__(self, **options):
        self.lab_supply = options.pop("lab_supply", None)
        options.setdefault('robot_name', self.default_robot)
        self.agilex = options['robot_name'] == 'aloha-agilex'
        if self.agilex:
            options.setdefault('table', {'res_path': self.agilex_table, 'pose': (0., 0., .449, 0., 0., 0., 1.)})
            options.setdefault('robot_pose', workbench_robot_pose('aloha-agilex', 'autobio'))
        super().__init__(**options)
        self.integrated_arms |= self.agilex
        self.cfg.observation_keys += ('sensor/screw/contacts',)
        self.workspace_y = -.17 if self.integrated_arms else 0.

    def screw_hands(self, session):
        options = {'planning_group': 'both_arms', 'max_attempts': 4} if self.robot_name == 'lookie_neo_gripper' else {}
        cap = session.tools('skill', robot='robot', arm='right' if self.integrated_arms else 'left', **options)
        tube = session.tools('skill', robot='robot' if self.integrated_arms else 'tube_robot', arm='left', **options)
        return cap, tube

    def screw_wells(self, rng, *, tightening=False):
        """Place the working well inside the common reach of the cap and tube arms."""
        count = self.asset_num_envs
        draws = LabDraws(self, rng)
        # Replay the same two reachable wells even when a single ID is run alone.
        shared_rack = self.agilex and not tightening and (count > 1 or draws.rows is not None)
        slot = torch.full((count,), 7)
        if shared_rack and self.randomize:
            # Center a neighboring pair in the two-arm workspace. Every front-row
            # well can be selected across batches without moving the replicated fixture.
            first = torch.randint(5, 9, (1,), generator=rng)
            anchor = torch.stack((first, first + 1), dim=1).expand(count, -1)
            if draws.rows is None:
                order = torch.rand(count, generator=rng).argsort()
                slot = first + order.remainder(2)
            else:
                slot = first + draws.randint(0, 2)
        else:
            if self.randomize or not self.integrated_arms:
                end = 8 if self.agilex and tightening else 10
                slot = draws.randint(5 if self.integrated_arms else 0, end)
            if tightening and self.robot_name == 'lookie_neo_gripper':
                slot.fill_(8)
            anchor = slot[:, None] if self.agilex else None
        center = (0., self.workspace_y)
        if self.agilex:
            center = (.005, self.workspace_y - .085) if tightening else (.05, self.workspace_y - .03)
        rack, info = self.place_rack(center, draws, working_well=anchor, shared_rack=shared_rack)
        wells = torch.tensor([point['matrix'] for point in info.metadata['points']['functional']])
        return rack, info, slot, Pose(rack).to_transformation_matrix()[:, None] @ wells

    def place_rack(self, center, draws, *, working_well=None, shared_rack=False):
        """Sample a reachable rack pose and keep every occupied well inside the tabletop."""
        view = self.env_builder.scene_layout.observation()
        surface = Pose(view.read("layout/actor/table/surface_pose"))
        bounds = view.read("layout/actor/table/surface_bounds")
        info = self.assets["rack"] = self.asset_resources.describe_actor("rigid", "autobio_tube_rack/0")
        heading = (0., 0., 0., 1.) if self.integrated_arms else (0., 0., 2**-.5, 2**-.5)
        rack = Pose(bounds.new_tensor((*center, .085, *heading)).repeat(len(bounds), 1))
        if self.randomize:
            samples = torch.rand(1, 3, generator=draws.world) if shared_rack else draws.rand(3)
            offsets = (2 * samples - 1).to(bounds).expand(len(bounds), -1)
            spread = (.022, .022) if working_well is not None else (.035, .025)
            rack.p[:, :2] += offsets[:, :2] * bounds.new_tensor(spread)
            angles = torch.zeros_like(offsets)
            angles[:, 2] = offsets[:, 2] * .09
            rack = rack.add_rotation(angles)
        if working_well is not None:
            slots = bounds.new_tensor([p["matrix"] for p in info.metadata["points"]["functional"]])
            displacement = rack.R @ slots[working_well, :3, 3:4].mean(dim=1)
            rack.p[:, :2] -= displacement[:, :2, 0]
        low, high = info.bounds(rack[:])
        # The 2 cm allowance also covers a cap overhanging an outer well.
        inset = .10 + .02
        lower = bounds[:, 0] + inset - low[:, :2]
        upper = bounds[:, 1] - inset - high[:, :2]
        if (lower > upper).any():
            raise ValueError("Table is too small for the tube rack with a 10 cm edge margin")
        rack.p[:, :2] += torch.zeros_like(lower).clamp(min=lower, max=upper)
        # The rack origin is above its feet. Fill the gap while preserving the calibrated working height.
        footprint = info.bbox[1] - info.bbox[0]
        height = float(rack.p[0, 2] + info.bbox[0, 2])
        center_pose = rack.add_bias(info.bbox.mean(0).to(rack.p))
        center_pose.p[:, 2] = height / 2
        self.add_wood_support("rack_support", (float(footprint[0]), float(footprint[1]), height), center_pose[:])
        mounted = rack.rebase(from_coord=surface)[:]
        # MuJoCo copies the template's fixed collision geometry in environment coordinates.
        return (mounted[:1].expand_as(mounted) if shared_rack else mounted), info

    def create_screw_assembly(self, rack_pose, tube_pose, cap_pose, *, profile, seed, wall_contacts=None, max_cap_separation=None):
        """Declare the bolted rack, free tube and cap, and their measured native contact pairs."""
        from functools import partial
        from roboevolve.engine.physics.mujoco_autobio.assets import configure_asset
        from roboevolve.scene.sensor import SensorCfg
        if self.lab_supply:
            supply = self.assets["lab_supply"] = self.asset_resources.describe_actor("rigid", self.lab_supply)
            surface = Pose(self.env_builder.scene_layout.observation().read("layout/actor/table/surface_pose"))
            rng = torch.Generator().manual_seed(seed + 1)
            noise = torch.zeros_like(rack_pose[:, :3])
            if self.randomize:
                # The supply is another fixed fixture in the replicated MuJoCo template.
                count = 1 if getattr(self, "episode_ids", None) is not None else len(rack_pose)
                noise = (torch.rand(count, 3, generator=rng) - .5).to(rack_pose).expand_as(noise)
            local = Pose(rack_pose.new_tensor((-.22, .12, .002-float(supply.bbox[0, 2]), 0., 0., 0., 1.)).expand(len(rack_pose), -1).clone())
            local.p[:, :2] += noise[:, :2] * .08
            angle = torch.zeros_like(noise)
            angle[:, 2] = noise[:, 2] * .70
            placed = local.add_rotation(angle).rebase(from_coord=surface)
            self.create_actor("lab_supply", actor_type="static", ref_or_path=supply.path/"object.usd", pose=placed,
                              source_prim_path=supply.metadata["source_prim_path"],
                              configure_prim=self._configure_fixed_support)
        rack = self.assets['rack']
        self.rack = self.create_actor('rack', actor_type='static', ref_or_path=rack.path/'object.usd',
            pose=Pose(rack_pose), source_prim_path=rack.metadata['source_prim_path'], points=rack.metadata['points'],
            configure_prim=self._configure_fixed_support)

        fingers, grip_friction = self.screw_fingers(profile)
        contacts = [(finger, {'actor': name, 'geom': geom}, 1.)
                    for name, geom in (('cap', 'cap_cyl'), ('tube', 'body_cyl')) for finger in fingers]
        barrel_friction = .01 if profile == 'screw_tighten' else 1.
        contacts += [({'actor': 'cap', 'geom': 'nut'}, {'actor': 'tube', 'geom': geom}, friction)
                     for geom, friction in (('bolt', 1.), ('body_cyl', barrel_friction))]
        pairs = [{'first': a, 'second': b, 'friction': grip_friction if grip_friction and 'path' in a else [f, 1., .005, .0001, .0001],
                  'solref': [.002, 1.], 'solimp': [.9, .95, .001, .5, 2.]} for a, b, f in contacts]
        if profile == 'screw_loose' and not self.integrated_arms:
            for pair in pairs[6:8]:
                pair['friction'] = [2., 2., .02, .0001, .0001]

        wall_geoms, wall_pairs = wall_contacts or ({}, ())
        def part(name, asset, pose, contact_pairs=None):
            info = self.assets[name] = self.asset_resources.describe_actor('rigid', f'autobio_centrifuge_tube_50ml_{asset}/0')
            mechanisms = info.metadata['mechanisms']
            if name == 'cap' and max_cap_separation is not None:
                rule = {'other': 'tube', 'distance': max_cap_separation}
                if profile == 'screw_loose' and self.agilex:
                    rule['sleeve_travel'] = self.lip_height - self.sleeve_bottom
                mechanisms = {**mechanisms, 'terminal_separation': rule}
            if name in wall_geoms:
                mechanisms = {**mechanisms, 'contact_geoms': [*mechanisms['contact_geoms'], *wall_geoms[name]]}
            configure = partial(configure_asset, mechanisms=mechanisms, contact_pairs=contact_pairs)
            return self.create_actor(name, actor_type='rigid', ref_or_path=info.path/'object.usd', pose=Pose(pose),
                frame='env', source_prim_path=info.metadata['source_prim_path'], configure_prim=configure)

        groups = {'screw': pairs}
        if wall_pairs:
            groups['cap_wall'] = wall_pairs
        self.tube = part('tube', 'body', tube_pose, groups)
        self.cap = part('cap', 'cap', cap_pose)
        lid = self.assets['cap'].model['autobio']
        self.cap_frame = torch.tensor(lid['body_frames']['centrifuge_50ml_screw_cap'])
        self.cap_contact_height = lid['derived_changes']['contact_geoms'][0]['position'][2]
        self.mouth_height = {name: self.assets[name].model['autobio']['mouth_height'] for name in ('tube', 'cap')}
        if self.cfg.physics == 'mujoco-autobio':
            from roboevolve.engine.physics.mujoco_autobio.sensor import MechanismSensorCfg

            sensor = MechanismSensorCfg(prim_path='{ENV_REGEX_NS}/tube', contact_group='screw', output_fields=('contacts',))
            if profile == 'screw_loose' and self.agilex:
                from roboevolve.engine.physics.mujoco_autobio.thread import thread_state
                sensor.output_callback = thread_state
                sensor.output_fields += ('thread_released',)
                self.cfg.observation_keys += ('sensor/screw/thread_released',)
            self.create_sensor(SensorCfg(name='screw', native_cfg=sensor, wrapper=sensor))
        else:
            self.create_sensor(SensorCfg(
                name='screw',
                native_cfg=None,
                metadata={
                    'kind': 'autobio_screw_contacts',
                    'contact_group': 'screw',
                    'pairs': pairs,
                    'output_fields': ('contacts',),
                },
            ))

    def agilex_finger_bodies(self, arm):
        prefix = {'left': 'fl', 'right': 'fr'}[arm]
        return tuple(f'robot/Embodies/aloha_agilex/Links/{prefix}_link{i}' for i in (7, 8))

    def screw_fingers(self, profile):
        """Enumerate the cap hand's colliders first, as required by the task check."""
        config = self.embodiment_data('config.yml')
        if self.robot_name == 'aloha-agilex':
            from pxr import Usd, UsdPhysics

            asset = self.asset_resources.assets_root / 'embodiments' / self.robot_name / config['usd_path']
            stage = Usd.Stage.Open(str(asset))
            root = stage.GetDefaultPrim().GetPath()
            links = root.AppendPath('Embodies/aloha_agilex/Links')
            fingers = (stage.GetPrimAtPath(links.AppendChild(f'{side}_link{index}'))
                       for side in ('fr', 'fl') for index in (7, 8))
            shapes = (prim for finger in fingers for prim in Usd.PrimRange(finger, Usd.TraverseInstanceProxies())
                      if prim.HasAPI(UsdPhysics.CollisionAPI))
            return [{'path': 'robot/' + str(p.GetPath().MakeRelativePath(root))} for p in shapes], [2., 2., .02, .0001, .0001]
        if self.integrated_arms:
            fingers = [{'path': 'robot/' + path} for arm in ('right', 'left')
                       for path in config['autobio']['finger_geometries'][arm]]
            return fingers, config['autobio']['grip_friction']
        fingers = config['robot_profiles'][profile]['autobio']['finger_geometries'].values()
        return [{'path': robot + '/' + path} for robot in ('robot', 'tube_robot') for path in fingers], None
