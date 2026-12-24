"""Policy actions and control-clock interpolation without launching a simulator."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from plugin.eval.common.actions import ActionDecoder
from plugin.eval.common.interpolation import control_ticks
from plugin.eval.xpolicylab import connect
from roboevolve.interface import ActionType
from roboevolve.observation import Observation
from script import eval_policy


class XPolicyLabClient(unittest.TestCase):
    def test_checkout_and_installed_client(self):
        with TemporaryDirectory() as tmp, patch.dict(sys.modules):
            for key in list(sys.modules):
                if key.split(".")[0] == "XPolicyLab":
                    del sys.modules[key]
            root = Path(tmp)
            ws = root / "XPolicyLab/client_server/ws"
            ws.mkdir(parents=True)
            for package in (ws, ws.parent, ws.parent.parent):
                (package / "__init__.py").touch()
            module = ws / "model_client.py"
            paths = sys.path.copy()
            module.write_text("raise ImportError('client dependency missing')\n")
            with self.assertRaisesRegex(ImportError, "client dependency missing"):
                connect(checkout=root)
            self.assertEqual(sys.path, paths)

            module.write_text("WsModelClient = dict\n")
            self.assertEqual(connect(checkout=root, port=9000), {"port": 9000})
            self.assertEqual(sys.path, paths)
            self.assertEqual(connect(port=9001), {"port": 9001})
            with self.assertRaisesRegex(ImportError, "Expected XPolicyLab"):
                connect(checkout=root / "other")
            self.assertEqual(sys.path, paths)


class EvalProfiles(unittest.TestCase):
    def resolve(self, *flags):
        runner = Mock()
        with patch('sys.argv', ['eval_policy.py', *flags]):
            eval_policy.main(runner=runner)
        runner.assert_called_once()
        return runner.call_args.args

    def test_evaluation_preserves_collection_flags(self):
        flags = ['--task', 'turn_switch', '--seed', '1234', '--num-scenes', '1', '--headless']
        args, remaining = eval_policy.parse_evaluation_args([*flags, '--max-steps', '14', '--no-eval-video'])
        self.assertEqual(remaining, flags)
        self.assertEqual(args.max_steps, 14)
        self.assertFalse(args.eval_video)

    def test_aloha_profiles(self):
        for suffix, horizon, fingers in [('', 1, [6]), ('-base', 8, [6, 7]), ('-15hz', 15, [6, 7])]:
            with self.subTest(suffix=suffix):
                path = eval_policy.DEFAULT_EVAL_CONFIG.with_name(f'aloha-10tasks-v1{suffix}.yml')
                args, profile = self.resolve('--eval-config', str(path), '--task_name', 'put_bottles_dustbin_mobile')
                self.assertEqual(args.task, 'put_bottles_dustbin_mobile')
                self.assertEqual(profile['run']['execution_horizon'], horizon)
                self.assertEqual(profile['run'].get('targets_per_second'), 15 if suffix == '-15hz' else None)
                keys = profile['tool']['policy_observation']
                self.assertEqual(keys['state/left_ee_joint_state']['indices'], fingers)
                self.assertIn('state/chassis_pose', keys)

    def test_backend_overrides(self):
        from script.collect_data import configs_from_yaml

        for task, physics in [('turn_switch', 'physx'), ('autobio_transfer_tube', 'lambdasim')]:
            with self.subTest(task=task):
                args, _ = self.resolve('--task', task, '--physics', physics)
                _, world = configs_from_yaml(args.resolved_config, instance_id='eval')
                self.assertEqual(world.launch['physics'], physics)
                self.assertFalse(world.launch.get('physics_options'))
                self.assertEqual(world.render['backend'], 'isaac_rtx')

        for task, key, solver in [('fold_cloth', 'cloth_solver', 'newton_vbd'),
                                  ('pour_drink', 'fluid_solver', 'newton_implicit_mpm')]:
            with self.subTest(task=task):
                args, _ = self.resolve('--task', task, '--physics', 'newton_mjwarp')
                self.assertEqual(args.task_options[key], solver)
                self.assertEqual(args.render['backend'], 'isaac_rtx')

        args, _ = self.resolve('--task', 'turn_switch', '--set', 'render=null', '--set', 'renderer=ovrtx')
        _, world = configs_from_yaml(args.resolved_config, instance_id='eval')
        self.assertEqual(world.render, {'backend': 'ovrtx'})
        self.assertEqual(world.launch['physics'], 'newton_mjwarp')

    def test_supermarket_xpolicylab_flags(self):
        path = eval_policy.DEFAULT_EVAL_CONFIG.with_name('supermarket.yml')
        args, profile = self.resolve('--eval-config', str(path), '--bench_name', 'Evolve',
                                     '--task_name', 'supermarket.A_get_drink', '--device_id', '2',
                                     '--host', '127.0.0.1', '--port', '9999', '--max-steps', '30')
        self.assertEqual((args.task, args.physics, args.device), ('supermarket.A_get_drink', 'physx', 'cuda:2'))
        self.assertTrue(args.task_options['include_sensors'])
        self.assertEqual(profile['run']['max_steps'], 30)
        self.assertEqual(profile['tool']['connection']['url'], 'ws://127.0.0.1:9999')

    def test_task_requires_matching_profile(self):
        path = eval_policy.DEFAULT_EVAL_CONFIG.with_name('supermarket.yml')
        with self.assertRaisesRegex(ValueError, 'matching --eval-config'):
            self.resolve('--task', 'supermarket.A_get_drink')
        with self.assertRaisesRegex(ValueError, 'matching --eval-config'):
            self.resolve('--eval-config', str(path), '--task', 'turn_switch')


class AlohaEval(unittest.TestCase):
    def test_mobile_action_keeps_environment_order_and_stops_inactive_rows(self):
        obs = Observation({'robot/robot/qpos': torch.zeros(3, 1)}, batch_size=3, metadata={
            'world_id': 'eval', 'control_dt': 1 / 60,
            'robots': {'robot': {'joint_names': ['joint1'], 'control_groups': [], 'arms': {}}},
        })
        decoder = ActionDecoder(None, 'robot', {
            'arm': {'type': 'qpos', 'joints': ['joint1']},
            'chassis_velocity': {'type': 'twist', 'limits': [.22, .7]},
        })
        command = decoder.decode(obs, (2, 0, 1), [
            {'arm': [.2], 'chassis_velocity': [.5, -.9]},
            None,
            {'arm': [.1], 'chassis_velocity': [-.1, .2]},
        ])
        self.assertEqual(command.envs, (2, 0, 1))
        self.assertEqual(command.group('chassis').action_type, ActionType.TWIST)
        torch.testing.assert_close(command.group('chassis').values,
                                   torch.tensor([[[.22, -.7], [0., 0.], [-.1, .2]]]))
        self.assertEqual(command.group('joint').mask.flatten().tolist(), [True, False, True])

    def test_low_rate_targets(self):
        # At 20 Hz, three 15 Hz targets span four control steps.
        state = {'left_arm_joint_state': np.zeros(6, dtype=np.float32)}
        targets = [{'left_arm_joint_state': [angle] * 6,
                    'left_ee_joint_state': [angle * .045] * 2,
                    'right_ee_joint_state': [.045] * 2,
                    'chassis_velocity': [angle / 10, 0.]}
                   for angle in (.1, .5, .9)]
        steps = list(control_ticks(state, np.zeros(4, dtype=np.float32), targets, 4))
        np.testing.assert_allclose([x['left_arm_joint_state'][0] for x in steps], [.1, .3, .5, .9])
        np.testing.assert_allclose([x['left_ee_joint_state'][0] for x in steps], [0., .01125, .0225, .045])
        np.testing.assert_allclose([x['chassis_velocity'][0] for x in steps], [.01, .05, .05, .09])

    def test_gripper_interpolates_from_previous_command(self):
        state = {'left_ee_joint_state': np.zeros(2)}
        target = {'left_ee_joint_state': [0., 0.], 'right_ee_joint_state': [.045, .045]}
        first, last = control_ticks(state, np.full(4, .045, dtype=np.float32), [target], 2)
        np.testing.assert_allclose(first['left_ee_joint_state'], [.0225, .0225])
        np.testing.assert_array_equal(last['left_ee_joint_state'], [0., 0.])
