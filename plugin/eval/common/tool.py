"""Run a batch of policy episodes in a Session, one control step at a time."""
from threading import Lock
from time import perf_counter
from uuid import uuid4
from collections.abc import Sequence

import torch

from roboevolve.interface import Wait

from plugin.common import BaseTool, ToolSpec
from plugin.common.batch import selected_env_ids
from plugin.eval.common.policy import PolicyObservation
from plugin.eval.common.actions import ActionDecoder


class EvalTool(BaseTool):
    def __init__(self, manager, *, client=None, connection=None, policy_observation,
                 actions, robot, check, batched=False, binary_gripper=False):
        super().__init__(ToolSpec('eval.run', category='skill',
            description='Evaluate a Session cohort using one control step per Action.'))
        if (client is None) == (connection is None):
            raise ValueError('Supply one policy client or connection config')
        self.manager, self.client, self.connection = manager, client, connection
        self.policy = PolicyObservation(policy_observation)
        self.decoder = ActionDecoder(manager, robot, actions, binary_gripper=binary_gripper)
        self.check, self.batched = check, batched
        self.lock = Lock()
        self.owns_client = client is None

    def _client(self):
        if self.client is None:
            from plugin.eval.xpolicylab import connect
            self.client = connect(**self.connection)
        return self.client

    def __call__(self, observation, args):
        allowed = {'env_ids', 'instruction', 'max_steps', 'execution_horizon', 'finish_steps',
                   'save', 'episode_id', 'video', 'targets_per_second'}
        if set(args) - allowed:
            raise TypeError(f'Unknown eval arguments: {set(args) - allowed}')
        envs = selected_env_ids(args)
        if not self.batched and len(envs) != 1:
            raise ValueError('Multi-env evaluation requires a batch-capable policy')
        max_steps, horizon = args.get('max_steps', 500), args.get('execution_horizon', 1)
        if any(type(v) is not int or v < 1 for v in (max_steps, horizon)):
            raise ValueError('max_steps and execution_horizon must be positive integers')
        finish_steps = args.get('finish_steps', 0)
        if type(finish_steps) is not int or finish_steps < 0:
            raise ValueError('finish_steps must be a nonnegative integer')
        rate = args.get('targets_per_second')
        instruction = args['instruction']
        save = args.get('save', False)
        video = args.get('video')
        if type(save) is not bool:
            raise TypeError('save must be bool; configure datasets through the existing tools')
        if save:
            self.manager.get('datasets.save')  # Fail before inference/stepping.
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('Policy model already owns an evaluation cohort; use batch Session or independent server')
        result = {'episode_id': args.get('episode_id', uuid4().hex), 'steps': 0, 'inference_calls': 0,
                  'inference_seconds': 0., 'status': 'running', 'envs': {
                      str(env): {'status': 'running', 'steps': 0, 'transitions': [],
                                 'instruction': instruction if isinstance(instruction, str) else instruction[env]}
                      for env in envs}}
        qpos_key = f'robot/{self.decoder.robot}/qpos'
        state_specs = [spec for path, spec in self.policy.fields.items()
                       if path.startswith('state/') and spec['key'] != qpos_key]
        state_keys = (qpos_key, *(spec['key'] for spec in state_specs))

        def update():
            check = self.manager.invoke('check.result', {'name': self.check, 'env_ids': envs}, observation)
            check_envs = tuple(check.metadata['env_ids'])
            scores = check.metadata.get('scores')
            invalid = observation.metadata.get('invalid_camera_poses', {})
            states = observation.read_many(tuple(dict.fromkeys(state_keys)), env_ids=envs)
            fields = [states[qpos_key]]
            for spec in state_specs:
                value = states[spec['key']]
                fields.append(value[..., spec['indices']] if 'indices' in spec else value)
            finite = torch.stack([torch.isfinite(v).reshape(len(envs), -1).all(1) for v in fields], dim=1)
            for env, valid in zip(envs, finite.tolist()):
                record = result['envs'][str(env)]
                if record['status'] != 'running':
                    continue
                if env in invalid:
                    record.update(status='error', reason='invalid_camera_pose', camera=invalid[env], steps=result['steps'])
                    continue
                if not all(valid):
                    record.update(status='error', reason='nonfinite_state',
                                  field=state_keys[valid.index(False)], steps=result['steps'])
                    continue
                index = check_envs.index(env)
                state = check.task_state[index]
                if scores is not None and scores[index] is not None:
                    record['score'] = scores[index]
                if not record['transitions'] or record['transitions'][-1]['state'] != state:
                    record['transitions'].append({'step': result['steps'], 'state': state})
                if check.terminated[index]:
                    record['status'] = 'success' if check.success[index] else 'failure'
                    record['steps'] = result['steps']
            return tuple(env for env in envs if result['envs'][str(env)]['status'] == 'running')

        def persist(*, force=False):
            if video is not None:
                video.capture(observation, envs, result['steps'], final=force)
            if save:
                from plugin.perception.read import robot_description
                world_id = robot_description(observation, self.decoder.robot)['world_id']
                episodes = observation.metadata.get('episode_ids')
                metadata = {
                    'evaluation': result,
                    'rows': [{'world_id': world_id, 'env_id': env,
                              'episode_id': 0 if episodes is None else episodes[env]} for env in envs],
                    'worlds': [{'world_id': world_id, 'metadata': observation.metadata,
                                'physics_step_count': observation.metadata.get('physics_step', 0)}],
                }
                self.manager.invoke('datasets.save', {'env_ids': envs, 'metadata': metadata, 'force': force}, observation)

        try:
            active = update()
            if not active:
                result['status'] = 'completed'
                return result
            rows = self.policy.encode(observation, active, instruction)
            client = self._client()
            client.trial_id = result['episode_id']
            client.call('reset')
            while active and result['steps'] < max_steps:
                if result['steps']:
                    rows = self.policy.encode(observation, active, instruction)
                start = perf_counter()
                if self.batched:
                    client.call('update_obs_batch', obs=rows)
                    chunks = client.call('get_action_batch', obs=list(active))
                else:
                    client.call('update_obs', obs=rows[0])
                    chunks = [client.call('get_action')]
                result['inference_seconds'] += perf_counter() - start
                result['inference_calls'] += 1
                if (not isinstance(chunks, Sequence) or len(chunks) != len(active)
                        or any(not isinstance(c, Sequence) or not c for c in chunks)):
                    raise ValueError('Policy must return a nonempty action sequence per active env')
                count = min(horizon, *(len(chunk) for chunk in chunks))
                if rate:
                    from .interpolation import control_ticks
                    ticks = round(count / (rate * observation.metadata['control_dt']))
                    if ticks < count:
                        raise ValueError('Target rate exceeds the simulation control rate')
                    targets = observation.read(f'robot/{self.decoder.robot}/target_qpos', env_ids=active)
                    fingers = targets[:, [6, 7, 14, 15]].cpu().numpy()
                    chunks = [control_ticks(row['state'], grip, chunk[:count], ticks)
                              for row, grip, chunk in zip(rows, fingers, chunks)]
                    count = ticks
                by_env = {env: iter(chunk) for env, chunk in zip(active, chunks)}
                for _ in range(min(count, max_steps - result['steps'])):
                    actions = [next(by_env[env]) if env in active else None for env in envs]
                    action_command = self.decoder.decode(observation, envs, actions)
                    invalid = action_command.metadata.get('nonfinite_actions', {})
                    for env, field in invalid.items():
                        result['envs'][str(env)].update(status='error', reason='nonfinite_action',
                                                       field=field, steps=result['steps'])
                    if invalid:
                        active = tuple(env for env in active if env not in invalid)
                        if not active:
                            break
                    observation = yield action_command
                    result['steps'] += 1
                    active = update()
                    persist()
                    if not active:
                        break
            for record in result['envs'].values():
                if record['status'] == 'running':
                    record.update(status='truncated', steps=result['steps'])
            successful = tuple(env for env in envs if result['envs'][str(env)]['status'] == 'success')
            if successful and finish_steps:
                observation = yield Wait(finish_steps, final=True)
                checked = self.manager.invoke('check.result', {'name': self.check, 'env_ids': successful}, observation)
                for env, score in zip(checked.metadata['env_ids'], checked.metadata['scores'], strict=True):
                    if score is not None:
                        result['envs'][str(env)]['score'] = score
            result['status'] = 'completed'
            client.call('trial_end', obs=result)
            return result
        except Exception as exc:
            result.update(status='error', error=f'{type(exc).__name__}: {exc}')
            for record in result['envs'].values():
                if record['status'] == 'running':
                    record.update(status='error', steps=result['steps'])
            raise
        finally:
            try:
                if result['status'] == 'running':
                    result['status'] = 'cancelled'
                    for record in result['envs'].values():
                        if record['status'] == 'running':
                            record.update(status='cancelled', steps=result['steps'])
                persist(force=True)
            finally:
                self.lock.release()

    def close(self):
        if self.owns_client and self.client is not None:
            self.client.close()
