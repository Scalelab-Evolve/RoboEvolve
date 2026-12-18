"""Shared skill context, signal validation, composition and planner adaptation."""
from dataclasses import dataclass
from inspect import isgenerator, signature
import math
import torch

from roboevolve.interface import ActionCommand, ControlGroup, Interaction
from plugin.common import ExecutionSpec, FunctionTool, ToolSpec
from plugin.common.batch import selected_env_ids, batch_tensor
from plugin.tool.planner.common.results import BatchPlanResult, PlanningFailure, PlanningFrame, PlanningSuspended
from roboevolve.interface.action import compose_actions
from roboevolve.utils.pose import Pose
from plugin.tool.planner.common.frames import ee_to_tcp, tcp_to_ee


@dataclass(frozen=True)
class Definition:
    function: object
    batch_parameters: tuple = ()
    positional_parameters: tuple = ()
    batch_items: tuple = ()
    calculation: bool = False


def skill(*, signals=(), positional=(), items=(), calculation=False):
    def decorate(function):
        return Definition(function, tuple(signals), tuple(positional), tuple(items), calculation)
    return decorate


def register_tools(manager, definitions, *, dependencies=()):
    manager.load_modules(('perception', 'tool.planner', 'skill.debug',
                          'interaction.reset', 'skill.basic', *dependencies))
    for definition in definitions:
        function = definition.function
        spec = ToolSpec('skill.' + function.__name__, function.__doc__ or '',
                        category='calculation' if definition.calculation else 'skill',
                        execution=ExecutionSpec(console_dispatch='batch' if definition.calculation else 'per_env'),
                        positional_parameters=definition.positional_parameters,
                        batch_parameters=definition.batch_parameters, batch_items=definition.batch_items)
        def invoke(observation, args, function=function):
            values = dict(args)
            envs = selected_env_ids(values)
            values.pop('env_ids')
            common = {key: values.pop(key) for key in ('robot', 'arm', 'debug', 'max_attempts', 'frame_size', 'planning_group') if key in values}
            context = Context(manager, observation, envs, common)
            signature(function).bind(context, **values)  # Reject unknown parameters before advancing a generator.
            return function(context, **values)
        manager.register(FunctionTool(spec, invoke))


class Context:
    """Per-invocation state. Only yield responses can replace its Observation."""
    def __init__(self, manager, observation, envs, common):
        self.manager, self.observation, self.envs, self.common = manager, observation, envs, common

    @property
    def args(self):
        return {**self.common, 'env_ids': self.envs}

    @property
    def description(self):
        return self.manager.invoke('perception.describe',
            {'robot': self.common['robot'], 'env_ids': self.envs}, self.observation)

    @property
    def arm(self):
        arms = self.description['arms']
        arm = self.common['arm']
        if arm not in arms:
            raise ValueError(f'Unknown arm: {arm!r}')
        return arms[arm]

    @property
    def dt(self):
        return self.description['dt']

    @property
    def qpos(self):
        return self.read(f"robot/{self.common['robot']}/qpos")

    @property
    def ee(self):
        return self.read(f"robot/{self.common['robot']}/link/{self.arm['ee_link']}/pose")

    @property
    def tcp(self):
        return ee_to_tcp(self.ee, self.arm)[:]

    def read(self, key):
        return self.manager.invoke('perception.read', {'key': key, 'env_ids': self.envs}, self.observation)

    def signal(self, value, width=(), *, name, default=None):
        reference = self.qpos
        shape = (len(self.envs), *width)
        if value is None and default is not None:
            return reference.new_full(shape, default)
        value = value[:] if isinstance(value, Pose) else value
        if len(self.envs) == 1:
            if not isinstance(value, torch.Tensor):
                value = reference.new_tensor(value)
            if value.shape == width:
                value = value.unsqueeze(0)
        return batch_tensor(value, shape, reference, name)

    def compute(self, name, **args):
        return self.manager.invoke('skill.' + name, {**self.args, **args}, self.observation)

    def run(self, name, **args):
        """Run a nested tool while preserving the caller's freshest observation."""
        result = self.compute(name, **args)
        if isgenerator(result):
            try:
                try:
                    command = next(result)
                    while True:
                        self.observation = yield command
                        command = result.send(self.observation)
                except StopIteration as done:
                    result_value = done.value
            finally:
                result.close()
            result = result_value
            if isinstance(result, (ActionCommand, Interaction)):
                raise TypeError('Generator tools must yield commands')
        elif isinstance(result, (ActionCommand, Interaction)):
            draw = self.common.get('debug', False) and isinstance(result, ActionCommand) and 'target_pose' in result.metadata
            if draw:
                self.observation = yield self.manager.invoke('debug.draw_frames', {'action': result, 'env_ids': self.envs}, self.observation)
            self.observation = yield result
            if draw:
                self.observation = yield self.manager.invoke('debug.draw_frames', {'action': result, 'env_ids': self.envs}, self.observation)
            result = True
        if isinstance(result, PlanningFailure):
            raise PlanningSuspended(result)
        return result

    def command(self, command):
        if isinstance(command, PlanningFailure):
            raise PlanningSuspended(command)
        self.observation = yield command
        return True


def value(parameter):
    return parameter() if callable(parameter) else parameter


def displacement(parameter):
    parameter = value(parameter)
    return dict(parameter) if isinstance(parameter, dict) else {'z': parameter}


def seconds_steps(seconds, dt):
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError('duration must be finite nonnegative seconds')
    return max(1, math.ceil(seconds / dt - 1e-12))


def _plan_rows(ctx, frames, envs, *, start_qpos=None, start_frames=None, **options):
    """Plan aligned rows; repeated envs represent alternative candidates."""
    description = ctx.description
    qpos = ctx.qpos
    indices = torch.tensor([ctx.envs.index(env) for env in envs], device=qpos.device)
    selected = ctx.common.get('planning_group')
    if selected is not None:
        if not isinstance(selected, str) or not selected:
            raise ValueError('planning_group must be a nonempty group name')
        bindings = [g for g in description['control_groups'] if g['name'] == selected]
        if len(bindings) != 1:
            raise ValueError('planning_group must match every requested tool frame')
        binding = bindings[0]
        frames = dict(frames)
        tools = binding.get('tool_frames', binding.get('options', {}).get('tool_frames', ()))
        for arm, calibration in description['arms'].items():
            if calibration['ee_link'] in tools and arm not in frames:
                frames[arm] = ee_to_tcp(ctx.read(
                    f"robot/{ctx.common['robot']}/link/{calibration['ee_link']}/pose"), calibration)[:].index_select(0, indices)
        if 'target_path' in options:
            paths = options['target_path']
            if isinstance(paths, torch.Tensor):
                paths = {description['arms'][ctx.common['arm']]['ee_link']: paths}
            count = next(iter(paths.values())).shape[1]
            options['target_path'] = {description['arms'][arm]['ee_link']:
                paths.get(description['arms'][arm]['ee_link'], target[:, None].expand(-1, count, -1))
                for arm, target in frames.items()}
    links = {description['arms'][arm]['ee_link'] for arm in frames}
    requested = ctx.common.get('planning_group')
    if requested is not None:
        if not isinstance(requested, str) or not requested:
            raise ValueError('planning_group must be a nonempty group name')
        groups = [g for g in description['control_groups'] if g['name'] == requested]
        if len(groups) != 1 or set(groups[0].get('tool_frames', groups[0].get('options', {}).get(
                'tool_frames', (groups[0].get('tool_frame'),)))) != links:
            raise ValueError('planning_group must match every requested tool frame')
        group = requested
    elif len(frames) == 1:
        group = next(iter(frames)) + '_arm'
    else:
        groups = [g for g in description['control_groups']
                  if set(g.get('tool_frames', g.get('options', {}).get('tool_frames', ()))) == links]
        # Adding a larger whole-body group must not silently activate torso joints.
        if len(groups) > 1:
            minimal = min(len(g.get('joint_names', ())) for g in groups)
            groups = [g for g in groups if len(g.get('joint_names', ())) == minimal]
        if len(groups) != 1:
            raise ValueError('Specify planning_group for ambiguous or missing tool-frame groups')
        group = groups[0]['name']
    if len(frames) == 1:
        targets = tuple(Pose(row) for row in next(iter(frames.values())))
    else:
        targets = tuple({description['arms'][arm]['ee_link']: Pose(data[i])
                         for arm, data in frames.items()} for i in range(len(envs)))
    initial = qpos.index_select(0, indices) if start_qpos is None else start_qpos
    initial = batch_tensor(initial, (len(envs), qpos.shape[1]), qpos, 'start_qpos')
    starts = {}
    for arm, target in frames.items():
        if (not isinstance(target, torch.Tensor) or target.shape != (len(envs), 7)
                or target.dtype != qpos.dtype or target.device != qpos.device or not torch.isfinite(target).all()):
            raise ValueError('Planner targets must be finite [rows,7] matching observed qpos dtype/device')
        key = f"robot/{ctx.common['robot']}/link/{description['arms'][arm]['ee_link']}/pose"
        start = ctx.read(key).index_select(0, indices) if start_frames is None or arm not in start_frames else tcp_to_ee(
            batch_tensor(start_frames[arm], (len(envs), 7), qpos, 'start_frame'), description['arms'][arm])[:]
        starts[arm] = (key, start)
    result = ctx.manager.invoke('planner.plan', {
        'batch': True, 'qpos': initial, 'target_frame': targets,
        'env_ids': tuple(dict.fromkeys(envs)), 'envs': envs, 'groups': (group,),
        'world': description['world_id'], 'robot_name': ctx.common['robot'],
        'qpos_joint_names': description['joint_names'], 'dt': description['dt'],
        'max_attempts': ctx.common.get('max_attempts', 10), **options,
    }, ctx.observation)
    results = []
    for row, (env, entry) in enumerate(zip(envs, result.results)):
        if isinstance(entry, PlanningFailure):
            entry = PlanningFailure(entry.failures, frames=tuple(
                PlanningFrame(env, ctx.common['robot'], key, start[row:row+1], tcp_to_ee(frames[arm][row:row+1], description["arms"][arm])[:])
                for arm, (key, start) in starts.items()))
        results.append(entry)
    return tuple(results), starts


def plan_candidates(ctx, arm, env, targets, *, start_qpos=None, start_frame=None):
    """Plan alternatives for one env or explicitly aligned candidate env rows."""
    envs = (env,) * len(targets) if isinstance(env, int) else tuple(env)
    return _plan_rows(ctx, {arm: targets}, envs, start_qpos=start_qpos,
                      start_frames=None if start_frame is None else {arm: start_frame})[0]


def plan_targets(ctx, targets, *, path=None, max_velocity=None, max_acceleration=None, hold=0., **path_options):
    """Plan one complete execution phase; no partial action on batch failure."""
    options = {} if path is None else dict(target_path=path, max_velocity=max_velocity,
                                           max_acceleration=max_acceleration, hold=hold, **path_options)
    results, starts = _plan_rows(ctx, targets, ctx.envs, **options)
    failures = [entry for entry in results if isinstance(entry, PlanningFailure)]
    if failures:
        return PlanningFailure(tuple(f for entry in failures for f in entry.failures),
                               frames=tuple(f for entry in failures for f in entry.frames))
    combined = compose_actions(results)
    groups = {}
    for name in combined.control_groups:
        group = combined.group(name)
        indices = torch.tensor([combined.envs.index(env) for env in ctx.envs], device=group.values.device)
        groups[name] = ControlGroup(group.values.index_select(1, indices),
            None if group.mask is None else group.mask.index_select(1, indices), group.action_type)
    metadata = dict(combined.metadata)
    if path is not None:
        samples = path if isinstance(path, torch.Tensor) else next(iter(path.values()))
        metadata.update(planning_mode='native_pose_waypoints', path_waypoints=samples.shape[1],
            path_skipped_waypoints={str(env): entry.metadata['path_skipped_waypoints'][str(env)]
                                    for env, entry in zip(ctx.envs, results)})
    if len(targets) == 1:
        arm = next(iter(targets))
        key, start = starts[arm]
        metadata.update(start_pose=start, target_pose=tcp_to_ee(targets[arm], ctx.description["arms"][arm])[:],
                        tcp_target_pose=targets[arm], ee_key=key)
    return ActionCommand(combined.world, ctx.envs, combined.robot_name, groups=groups, metadata=metadata)
