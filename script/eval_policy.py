"""Evaluate an XPolicyLab policy in the task worlds used for collection."""
import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from urllib.parse import urlsplit

from roboevolve.configs import CONFIG_ROOT, read_config
from script.collect_data import check_step_callback, configs_from_yaml, parse_collection_args
from script.collection_worlds import scene_args
from task.registry import ALOHA_TASKS

DEFAULT_EVAL_CONFIG = CONFIG_ROOT / 'script/eval/aloha-10tasks-v1.yml'


def _report(path, outcomes):
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(outcomes, ensure_ascii=False, indent=2))


def run(args, profile, *, episodes=1):
    from plugin.perception.perception_manager import PerceptionManager
    from roboevolve.runtime import RuntimeManager

    cfg, _ = configs_from_yaml(args.resolved_config, instance_id='evaluation')
    owner = RuntimeManager(cfg=cfg, perception_manager=PerceptionManager())
    results = []
    try:
        for child in scene_args(args):
            _, world_cfg = configs_from_yaml(child.resolved_config, instance_id='evaluation')
            if world_cfg.task == 'pour_drink':
                world_cfg.task_options.setdefault('stop_on_topple', True)
            manager = owner.launch_world(world_cfg, reuse_runtime=True)
            outcomes = _evaluate_world(manager, child, profile, episodes)
            results.extend(outcomes)
            if child.report != args.report:
                _report(child.report, outcomes)
            _report(args.report, results)
            owner.unload_world('evaluation')
        print(json.dumps(results, ensure_ascii=False))
        return results
    finally:
        owner.close()


def _evaluate_world(manager, args, profile, episodes):
    from plugin.eval.common.video import EpisodeVideo

    session = manager.application
    task = session.task
    world = manager.runtimes['evaluation'].world
    dt = float(world.cfg.sim.dt) * world.cfg.decimation
    keys = tuple(manager.observation_manager.available_keys(world_ids=(world.world_id,)))
    session.observation_keys = keys
    session.observation_patterns = ('*',)
    options = deepcopy(profile['tool'])
    options.setdefault('check', task.check.name)
    if args.task == 'fold_cloth':
        from plugin.eval.common.attachment import EvalParticleAttachment
        world.particle_grasp = EvalParticleAttachment(profile['attachment'], robot=options['robot'])
    if ALOHA_TASKS.get(args.task) == 'mobile':
        base = world.robot_manager.get(options['robot']).chassis_controller
        options['actions']['chassis_velocity'] = {'type': 'twist', 'limits': [base.max_linear, base.max_angular]}
    manager.load_plugins('eval', cfg={'eval': options})
    manager.load_plugins(('interaction.reset', 'skill.debug'))
    video = profile.get('save_video', True)
    save = profile.get('save_rollout', False)
    if save:
        config = deepcopy(args.resolved_config)
        config['data']['enabled'] = True
        config['effective'] = {'control_dt': dt}
        frames = config['data']['datasets']['frames']
        if frames['type'] == 'hdf5':
            frames['options']['video'] = video
            video = False
        manager.load_plugins('datasets', cfg={'datasets': {'config': config, 'available_keys': keys}})

    third_view = 'sensor/third_view_camera/rgb' in keys
    pipeline = (world.cfg.render.get('backend') == 'ovrtx' and world.cfg.render.get('pipeline', True)
                and hasattr(world.sensor_manager, 'stream_rgb'))
    if pipeline:
        selected = set(task.resolve_policy_keys(keys))
        if video:
            selected.update(EpisodeVideo.keys)
        if save:
            recorder = manager.plugin_manager.get('datasets.save').collection
            recorder.camera_source = world.sensor_manager
            selected.update(recorder.keys)
        world.sensor_manager.stream_rgb(
            key.split('/')[1] for key in keys
            if key in selected and key.startswith('sensor/') and key.endswith('/rgb')
        )

    call = dict(profile['run'], save=save)
    if task.check.final_check is not None:
        call.setdefault('finish_steps', round(1 / dt))
    template = call.pop('instruction', None)
    # The ten-task benchmark always uses the first reviewed template.
    describe = task.instruction_for_env if args.task in ALOHA_TASKS else task.instruction
    settle = profile.get('settle_steps', 0)
    outcomes = []

    def program(env):
        for index in range(episodes):
            if index:
                task.execute_reset_session(session, shuffle=hasattr(task, 'episode_randomizer'))
            if settle and getattr(task, 'prepare_episode_scene', None) is None:
                env.scene.wait(steps=settle)
            instruction = template
            if instruction is None:
                instruction = {i: describe(i) for i in env.env_ids}
            recorder = EpisodeVideo(args.data, dt, index, env.env_ids, third_view=third_view) if video else None
            try:
                result = env.tools('eval').run(instruction=instruction, video=recorder, **call)
            finally:
                if recorder:
                    recorder.close()
            result.update(scene_id=(task.scene_selection or {}).get('scene_id'), physics=args.physics,
                          physics_dt=float(world.cfg.sim.dt), decimation=int(world.cfg.decimation))
            outcomes.append(result)

    manager.execute(program=program, batch=True, scheduled=False, lazy_observations=pipeline,
                    on_state=check_step_callback(manager, 'evaluation'))
    if save:
        manager.plugin_manager.invoke('datasets.finish')
    return outcomes


def parse_evaluation_args(argv=None):
    """Accept both Evolve flags and XPolicyLab's benchmark launcher contract."""
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog='Use --task TASK and the same scene, seed and device flags as script.collect_data.',
    )
    parser.add_argument('--eval-config', type=Path, default=DEFAULT_EVAL_CONFIG)
    parser.add_argument('--eval-video', action=argparse.BooleanOptionalAction, default=None,
                        help='Save a multi-camera MP4 per evaluation episode (default: enabled).')
    parser.add_argument('--binary-gripper', action=argparse.BooleanOptionalAction, default=None,
                        help='Send fully open or closed finger targets using a normalized threshold of 0.5.')
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--checkout', type=Path)
    parser.add_argument('--report', type=Path, help='Also save the evaluation summary as JSON.')
    parser.add_argument('--bench_name', choices=('Evolve', 'evolve'))
    parser.add_argument('--task_name')
    parser.add_argument('--env_cfg_type', choices=('aloha_agilex',))
    parser.add_argument('--policy_name')
    parser.add_argument('--host')
    parser.add_argument('--port', type=int)
    parser.add_argument('--protocol', choices=('ws',), default='ws')
    parser.add_argument('--eval_batch', choices=('true', 'false', 'True', 'False'), default='false')
    parser.add_argument('--root_dir', type=Path)
    parser.add_argument('--device_id')
    parser.add_argument('--additional_info', default='')
    evaluation, remaining = parser.parse_known_args(argv)
    if evaluation.episodes < 1:
        raise ValueError('episodes must be positive')
    if evaluation.task_name:
        remaining += ['--task', evaluation.task_name]
    if evaluation.device_id:
        device = evaluation.device_id
        remaining += ['--device', f'cuda:{device}' if device.isdigit() else device]
    return evaluation, remaining


def main(runner=run):
    evaluation, remaining = parse_evaluation_args()
    profile = read_config(evaluation.eval_config)
    run_id = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    defaults = ['--set', 'data.path=RoboEvolve_data/eval/${task}/' + run_id]
    if 'collect_config' in profile:
        defaults += ['--config', str(CONFIG_ROOT / 'script/collect' / profile['collect_config'])]
    elif 'task' in profile and not any(arg.split('=')[0] == '--config' for arg in remaining):
        defaults += ['--task', profile['task']]
    if 'task_options' in profile:
        defaults += ['--task-options', json.dumps(profile['task_options'])]
    args = parse_collection_args([*defaults, *remaining])
    if 'tasks' in profile and args.task not in profile['tasks']:
        raise ValueError(f'{args.task} is not part of {evaluation.eval_config.stem}. Select a matching --eval-config.')
    args.report = evaluation.report
    args.resolved_config['report'] = str(args.report) if args.report else None
    tool = profile['tool']
    if evaluation.max_steps is not None:
        profile['run']['max_steps'] = evaluation.max_steps
    elif 'max_steps' in profile:
        from roboevolve.engine.physics import physics_backends
        backend = physics_backends.resolve(args.physics)
        limits = getattr(backend, 'eval_max_steps_overrides', {})
        profile['run']['max_steps'] = limits.get(args.task, profile['max_steps'][args.task])
    if ALOHA_TASKS.get(args.task) == 'mobile':
        tool['policy_observation'].update({
            'state/chassis_pose': 'robot/robot/chassis/pose',
            'state/chassis_velocity': 'robot/robot/chassis/velocity',
        })
    if evaluation.eval_video is not None:
        profile['save_video'] = evaluation.eval_video
    if evaluation.binary_gripper is not None:
        tool['binary_gripper'] = evaluation.binary_gripper
    connection = tool['connection']
    if evaluation.checkout:
        connection['checkout'] = str(evaluation.checkout)
    if evaluation.host or evaluation.port:
        previous = urlsplit(connection['url'])
        host = evaluation.host or previous.hostname
        port = evaluation.port or previous.port
        connection['url'] = f'ws://{host}:{port}'
    if args.num_envs > 1 or evaluation.eval_batch.lower() == 'true':
        if evaluation.policy_name == 'ACT':
            raise ValueError('ACT supports single-environment evaluation only')
        tool['batched'] = True
    runner(args, profile, episodes=evaluation.episodes)


if __name__ == '__main__':
    main()
