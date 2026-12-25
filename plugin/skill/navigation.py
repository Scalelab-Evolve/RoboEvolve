"""Closed-loop navigation through chassis pose actions and Observation only."""
import math
import torch
from roboevolve.interface import ActionCommand, ControlGroup, ActionType
from roboevolve.scene.robot.controller.mobile import yaw, wrap
from roboevolve.plugin.plugin_manager import BaseTool, ToolSpec
from plugin.common.batch import selected_env_ids
from plugin.tool.planner.common.results import PlanningFailure


def _validate_motion_limits(limits):
    """Validate caller configuration once, before planning or executing a move."""
    unknown = limits.keys() - {'max_tilt', 'xy_bounds', 'approach_heading'}
    if unknown:
        raise ValueError(f'Unknown navigation motion limits: {sorted(unknown)}')
    if 'max_tilt' in limits:
        tilt = float(limits['max_tilt'])
        if not math.isfinite(tilt) or not 0 < tilt < math.pi/2:
            raise ValueError('max_tilt must be a finite angle in (0, pi/2)')
    bounds = limits.get('xy_bounds')
    if bounds is not None:
        if len(bounds) != 4 or not all(math.isfinite(v) for v in bounds) or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise ValueError('xy_bounds must be finite xmin,ymin,xmax,ymax')
    corridor = limits.get('approach_heading')
    if corridor is not None:
        y_min, heading, tolerance = (float(corridor[k]) for k in ('y_min', 'yaw', 'tolerance'))
        if not all(math.isfinite(v) for v in (y_min, heading, tolerance)) or not 0 < tolerance < math.pi/2:
            raise ValueError('invalid approach_heading corridor')


def check_motion_limits(pose, limits, commands=None):
    """Check measured chassis safety before every command using validated limits."""
    if 'max_tilt' in limits:
        up = 1-2*(pose[:, 3].square()+pose[:, 4].square())
        if bool((up < math.cos(float(limits['max_tilt']))).any()):
            raise RuntimeError('chassis tilt exceeds navigation motion limits')
    bounds = limits.get('xy_bounds')
    if bounds is not None:
        low, high = pose.new_tensor(bounds[:2]), pose.new_tensor(bounds[2:])
        if bool(((pose[:, :2] < low) | (pose[:, :2] > high)).any()):
            raise RuntimeError('chassis pose exceeds navigation motion limits')
    corridor = limits.get('approach_heading')
    if corridor is not None:
        y_min, heading, tolerance = (float(corridor[k]) for k in ('y_min', 'yaw', 'tolerance'))
        near = pose[:, 1] > y_min
        if bool((near & (wrap(yaw(pose)-heading).abs() > tolerance)).any()):
            raise RuntimeError('chassis rotation exceeds approach corridor limit')
        if commands is not None:
            delta = commands[:, :2]-pose[:, :2]
            bearing = wrap(torch.atan2(delta[:, 1], delta[:, 0])-heading).abs()
            bearing = torch.minimum(bearing, math.pi-bearing)
            # Millimetre tracking error near the goal must not request a turn.
            lateral = (delta[:, 0]*math.sin(heading)-delta[:, 1]*math.cos(heading)).abs()
            translating = (delta.norm(dim=-1) > .015) & (lateral > .003)
            turning = wrap(yaw(commands)-heading).abs() > tolerance
            if bool((near & ((translating & (bearing > tolerance)) | turning)).any()):
                raise RuntimeError('retreat before turning or moving sideways near the counter')


class NavigateByDisplacement(BaseTool):
    """Resolve a planar displacement once, then reuse ordinary navigation."""

    def __init__(self, manager):
        super().__init__(ToolSpec('navigation.move_by_displacement', category='skill',
            description='Navigate relative to the measured starting chassis pose; meters and radians.',
            parameters={'x': 'forward meters (robot frame) or env X; scalar for one env, Tensor [N] for batches',
                        'y': 'left meters (robot frame) or env Y; scalar for one env, Tensor [N] for batches',
                        'yaw': 'heading change in radians; scalar for one env, Tensor [N] for batches',
                        'frame': "'robot' (default, starting yaw) or 'world' (env axes)",
                        'robot': 'robot name; default robot',
                        'preserve_heading': 'optional holonomic path heading preservation',
                        'turn_in_place': 'rotate at the measured position with zero commanded translation',
                        'timeout': 'navigation timeout in seconds',
                        'motion_limits': 'same limits as move_to_pose',
                        'options': 'same planner options as move_to_pose'}))
        self.manager = manager

    def __call__(self, observation, args):
        unknown = args.keys() - {'env_ids', 'robot', 'x', 'y', 'yaw', 'frame',
                                 'preserve_heading', 'turn_in_place', 'timeout', 'motion_limits', 'options'}
        if unknown:
            raise TypeError(f'Unexpected displacement arguments: {sorted(unknown)}')
        envs = selected_env_ids(args)
        frame = args.get('frame', 'robot')
        if frame not in ('robot', 'world'):
            raise ValueError("navigation frame must be 'robot' or 'world'")
        robot = args.get('robot', 'robot')
        start = observation.read(f'robot/{robot}/chassis/pose', env_ids=envs)
        if start.shape != (len(envs), 7) or not torch.isfinite(start).all():
            raise ValueError('navigation requires finite chassis poses [N,7]')

        def component(name):
            if name not in args:
                return start.new_zeros(len(envs))
            value = args[name]
            if isinstance(value, bool) or not isinstance(value, (int, float, torch.Tensor)):
                raise TypeError(f'{name} requires a numeric scalar or Tensor [N]')
            value = torch.as_tensor(value, device=start.device)
            if value.dtype == torch.bool or value.is_complex():
                raise TypeError(f'{name} requires real numbers')
            if value.ndim == 0 and len(envs) == 1:
                value = value.reshape(1)
            if value.shape != (len(envs),):
                raise ValueError(f'{name} requires Tensor [selected_env]; scalars are single-env only')
            value = value.to(start)
            if not torch.isfinite(value).all():
                raise ValueError(f'{name} must be finite')
            return value

        dx, dy, angle = (component(name) for name in ('x', 'y', 'yaw'))
        heading = yaw(start)
        if frame == 'robot':
            dx, dy = heading.cos()*dx-heading.sin()*dy, heading.sin()*dx+heading.cos()*dy
        target = start.clone()
        target[:, 0] += dx
        target[:, 1] += dy
        target[:, 3:5] = 0
        half = (heading + angle) / 2
        target[:, 5], target[:, 6] = half.sin(), half.cos()
        forwarded = {key: value for key, value in args.items() if key not in {'x', 'y', 'yaw', 'frame'}}
        return self.manager.invoke('navigation.move_to_pose',
            {**forwarded, 'robot': robot, 'target_pose': target}, observation)


class Navigate(BaseTool):
    def __init__(self, manager):
        super().__init__(ToolSpec('navigation.move_to_pose',category='skill',
                                 positional_parameters=('target_pose',),
                                 parameters={'turn_in_place': 'rotate without translating; target XY must match the start',
                                             'max_turn_drift': 'clearance reserved and enforced during a pivot, in meters'}))
        self.manager = manager

    def __call__(self,observation,args):
        envs = selected_env_ids(args)
        robot = args.get('robot','robot')
        descriptor = observation.metadata['robots'][robot]
        mobile = descriptor.get('mobile_base')
        if mobile is None:
            raise ValueError('navigation requires a mobile robot')
        pose_key,velocity_key = f'robot/{robot}/chassis/pose',f'robot/{robot}/chassis/velocity'
        start = observation.read(pose_key,env_ids=envs).clone()
        target = args['target_pose']
        if not isinstance(target,torch.Tensor) or target.shape != start.shape:
            raise ValueError('navigation target_pose requires Tensor [selected_env,7]')
        limits = args.get('motion_limits', {})
        _validate_motion_limits(limits)
        timeout = float(args.get('timeout',60.))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('navigation timeout must be positive')
        check_motion_limits(start, limits)
        check_motion_limits(target, limits)
        turn_in_place = args.get('turn_in_place', False)
        cfg = mobile['control']
        options = {**mobile['navigation'], **args.get('options', {})}
        if turn_in_place:
            if not torch.allclose(start[:, :2], target[:, :2], atol=1e-5, rtol=0):
                raise ValueError('turn_in_place requires the starting XY as its target')
            # Reserve the full drift disk in the collision map before starting the turn.
            bound = args.get('max_turn_drift')
            max_drift = cfg['position_tolerance'] if bound is None else float(bound)
            if not math.isfinite(max_drift) or max_drift <= 0:
                raise ValueError('max_turn_drift must be finite and positive')
            options['margin'] = options.get('margin', .05) + max_drift
        result = self.manager.invoke('planner.plan',dict(groups=('chassis',),start_pose=start,target_pose=target,
            holonomic=cfg.get('holonomic',False), options=options,env_ids=envs),observation)
        failures = tuple(item for item in result.results if isinstance(item,PlanningFailure))
        if failures:
            return failures[0]
        paths = [item.path for item in result.results]
        if args.get('preserve_heading', False):
            if not mobile.get('holonomic', False):
                raise ValueError('preserve_heading requires a holonomic chassis controller')
            paths = [path.clone() for path in paths]
            for path, goal in zip(paths, target):
                path[:, 3:] = goal[3:]
        for path in paths:
            check_motion_limits(path, limits)
        waypoint = [0]*len(envs)
        settled = torch.zeros(len(envs),dtype=torch.int64,device=start.device)
        dt = float(observation.metadata['control_dt'])
        max_steps = math.ceil(timeout/dt)
        progress = start.clone()
        last_progress = torch.zeros_like(settled)
        for tick in range(max_steps):
            pose = observation.read(pose_key,env_ids=envs)
            velocity = observation.read(velocity_key,env_ids=envs)
            commands = torch.stack([path[index] for path,index in zip(paths,waypoint)])
            if turn_in_place:
                if ((pose[:, :2] - start[:, :2]).norm(dim=-1) > max_drift).any():
                    raise RuntimeError('chassis drift exceeded reserved clearance during in-place turn')
                commands[:, :2] = pose[:, :2]
            check_motion_limits(pose, limits, commands)
            position_ok = torch.linalg.vector_norm(pose[:,:2]-commands[:,:2],dim=1)<=cfg['position_tolerance']
            angle_ok = wrap(yaw(pose)-yaw(commands)).abs()<=cfg['yaw_tolerance']
            stopped = (torch.linalg.vector_norm(velocity[:,:2],dim=1)<.015)&(velocity[:,5].abs()<.03)
            at_goal = position_ok & angle_ok & stopped
            for row in range(len(envs)):
                if at_goal[row] and waypoint[row]<len(paths[row])-1:
                    waypoint[row]+=1
                    at_goal[row]=False
            settled = torch.where(at_goal,settled+1,0)
            if observation.metadata.get('collision'):
                timestamp = observation.read('background/collision/timestamp',env_ids=(envs[0],))
                if result.results[0].collision_key != (observation.metadata['collision']['id'],int(timestamp[0])):
                    raise RuntimeError('background collision changed during navigation; stop and request a new plan')
            if bool((settled>=max(3,math.ceil(.2/dt))).all()):
                return True
            moved = (torch.linalg.vector_norm(pose[:,:2]-progress[:,:2],dim=1)>.01)|(wrap(yaw(pose)-yaw(progress)).abs()>.04)
            progress[moved],last_progress[moved] = pose[moved],tick
            if bool((((tick-last_progress)*dt>8.) & ~at_goal).any()):
                raise RuntimeError('chassis stalled before navigation goal')
            observation = yield ActionCommand(observation.metadata['world_id'],envs,robot,
                {'chassis': ControlGroup(commands.unsqueeze(0), action_type=ActionType.POSE)},
                metadata={'dt': dt, 'single_step_chassis_envs': tuple(envs)})
        raise TimeoutError('chassis did not reach navigation goal within timeout')


def register(manager):
    manager.load_modules(('tool.planner',))
    manager.register(Navigate(manager))
    manager.register(NavigateByDisplacement(manager))
