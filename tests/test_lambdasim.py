"""LambdaSim integration with the public backend registry and optional CPU SDK."""
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from roboevolve.engine.physics.lambdasim.ektro_utils import ektro_to_torch, solver_device, torch_device
from roboevolve.engine.physics import physics_backends
from roboevolve.engine.physics.lambdasim import LambdaSimPhysics
from roboevolve.engine.renderer import renderer_backends
from roboevolve.engine.renderer.lambdasim import LambdaSimRenderer


class LambdaSimCache(unittest.TestCase):
    def test_table_variants(self):
        from roboevolve.engine.physics.lambdasim import ProceduralTableSpec, ensure_procedural_table_asset

        with TemporaryDirectory() as root, patch.dict(os.environ, XDG_CACHE_HOME=root):
            first = ensure_procedural_table_asset()
            second = ensure_procedural_table_asset(ProceduralTableSpec(height=.9))
            self.assertTrue(first.is_relative_to(Path(root) / "roboevolve/lambdasim"))
            self.assertNotEqual(first, second)
            for path, height in ((first, .74), (second, .9)):
                metadata = json.loads(path.with_name("metadata.json").read_text())
                self.assertEqual(metadata["surface"]["pose"][2], height)
                self.assertIn(f"(0.6, 0.4, {height})", path.read_text())

    def test_concurrent_planner_cache(self):
        import yaml
        from roboevolve.engine.physics.lambdasim.robot_loader import _cache_curobo_config

        def publish(joint):
            doc = {"joint": joint}
            path = Path(_cache_curobo_config("both", doc))
            self.assertEqual(yaml.safe_load(path.read_text()), doc)
            return path

        with TemporaryDirectory() as root, patch.dict(os.environ, XDG_CACHE_HOME=root):
            with ThreadPoolExecutor(max_workers=4) as pool:
                paths = set(pool.map(publish, [1, 2] * 8))
            self.assertEqual(len(paths), 2)
            path = publish(1)
            path.write_text("partial")
            self.assertEqual(publish(1), path)
            self.assertEqual(set(path.parent.iterdir()), paths)

    @unittest.skipUnless(find_spec("pxr"), "requires USD")
    def test_usd_cache_directory(self):
        from roboevolve.engine.physics.lambdasim import ensure_zup_meter_usd

        with TemporaryDirectory() as root, patch.dict(os.environ, XDG_CACHE_HOME=root):
            source = Path(root) / "asset.usda"
            source.write_text('#usda 1.0\n(defaultPrim = "Body")\ndef Xform "Body" {}\n')
            default = ensure_zup_meter_usd(source)
            explicit = ensure_zup_meter_usd(source, Path(root) / "custom")
            self.assertEqual(default.parent, Path(root) / "roboevolve/lambdasim/usd_wrappers")
            self.assertEqual(explicit.parent, Path(root) / "custom")
            self.assertEqual(default.read_bytes(), explicit.read_bytes())

    @unittest.skipUnless(find_spec("pxr"), "requires USD")
    def test_failed_asset_configuration_is_not_cached(self):
        from roboevolve.engine.physics.lambdasim import ensure_zup_meter_usd

        def configure(prim, stage):
            self.assertEqual(prim.GetCustomDataByKey("roboevolve:env_index"), 2)
            prim.SetCustomDataByKey("partial", True)
            raise ValueError("bad collider")

        with TemporaryDirectory() as root:
            source = Path(root) / "asset.usda"
            source.write_text('#usda 1.0\n(defaultPrim = "Body")\ndef Xform "Body" {}\n')
            cache = Path(root) / "cache"
            with self.assertRaisesRegex(ValueError, "bad collider"):
                ensure_zup_meter_usd(source, cache, configure_prim=configure, env_index=2)
            self.assertFalse(list(cache.glob("content_*.usda")))


class LambdaSimBackend(unittest.TestCase):
    def test_registry(self):
        self.assertIs(physics_backends.resolve("lambdasim"), LambdaSimPhysics)
        self.assertEqual(physics_backends.resolve("alphacore").backend_id, "alphacore")
        self.assertIs(renderer_backends.resolve("lambdasim"), LambdaSimRenderer)
        self.assertEqual(LambdaSimPhysics.scene_module, "roboevolve.engine.physics.lambdasim.world")
        self.assertEqual(LambdaSimPhysics.eval_max_steps_overrides["autobio_screw_loose"], 9500)

    def test_invalid_planner_yaml(self):
        import yaml
        from roboevolve.engine.physics.lambdasim import load_robot_cfg_from_yaml

        with TemporaryDirectory() as root:
            cfg = {"usd_path": "robot.usd", "arm_joints_name": [["joint1"]], "planner_yml_path": "planner.yml"}
            (Path(root) / "config.yml").write_text(yaml.safe_dump(cfg))
            (Path(root) / "planner.yml").write_text("kinematics: [")
            with self.assertRaises(yaml.YAMLError):
                load_robot_cfg_from_yaml(root)

    def test_aloha_camera_defaults_and_overrides(self):
        import yaml
        from roboevolve.engine.physics.lambdasim import load_robot_cfg_from_yaml

        cfg = {
            "usd_path": "robot.usd",
            "arm_joints_name": [["joint1"]],
            "camera_optics": {"near": .01, "far": 10.},
            "static_camera_list": [{"name": "head_camera", "position": [0, 0, 1], "forward": [0, 1, 0]}],
        }
        with TemporaryDirectory() as root:
            (Path(root) / "config.yml").write_text(yaml.safe_dump(cfg))
            default = load_robot_cfg_from_yaml(root)
            camera = default.metadata["cameras"]["head_camera"]
            self.assertEqual((camera.width, camera.height, camera.vfov_deg), (320, 240, 40))
            custom = load_robot_cfg_from_yaml(root, camera_settings={"width": 640, "height": 480})
            camera = custom.metadata["cameras"]["head_camera"]
            self.assertEqual((camera.width, camera.height), (640, 480))

    def test_collection_wraps_lambdasim_cameras(self):
        from roboevolve.engine.physics.lambdasim import LambdaSimEnvBuilder, NeutralCameraSpec
        from roboevolve.scene.sensor import CameraMix3DGSCfg, SensorCfg
        from script.collect_data import parse_collection_args
        from script.collection_scene import configure_collection_scene

        for name in ("fold_cloth", "pour_drink"):
            with self.subTest(task=name):
                args = parse_collection_args(["--task", name])
                builder = LambdaSimEnvBuilder()
                camera = NeutralCameraSpec("head_camera", "static", width=640, height=480)
                sensor = SensorCfg(camera.name, requires_render=True, native_cfg=camera)
                task = SimpleNamespace(env_builder=builder, cfg=SimpleNamespace(robot={}),
                                       declare_architecture=lambda: builder.create_sensor(sensor))
                cfg = SimpleNamespace(background={"3dgs": {"enabled": True}},
                                      scene=SimpleNamespace(num_envs=1), seed=0)
                configure_collection_scene(task, cfg, sensor_config=args.sensor)
                _, _, (wrapped,) = builder.build(SimpleNamespace(cfg=cfg, layout_manager=object()))
                self.assertEqual((camera.width, camera.height, camera.vfov_deg), (320, 240, 40))
                self.assertIsInstance(wrapped.wrapper, CameraMix3DGSCfg)
                self.assertEqual(wrapped.wrapper.transparent_foreground, name == "pour_drink")

    @unittest.skipUnless(find_spec("pxr"), "requires USD")
    def test_ovrtx_camera_batch(self):
        from pxr import Usd, UsdGeom
        import torch
        from roboevolve.engine.physics.lambdasim.isaac_rtx_bridge import IsaacRTXCameraAdapter
        from roboevolve.engine.renderer.lambdasim import make_camera_declaration

        stage = Usd.Stage.CreateInMemory()
        paths = ("/env_0/head", "/env_1/head")
        cfg = make_camera_declaration(2, 320, 240)
        renderer = SimpleNamespace(backend_id="ovrtx", create_render_data=Mock(), update_camera=Mock())
        camera = IsaacRTXCameraAdapter(cfg, renderer, name="head", camera_paths=paths, stage=stage)
        self.assertTrue(all(UsdGeom.Camera.Get(stage, path) for path in paths))
        frame = SimpleNamespace(ready=Mock(), layout=SimpleNamespace(transform_ids=()))
        camera.prepare_capture(torch.tensor([True, False]), frame)
        # OVRTX snapshots all cameras, including rows outside the current update mask.
        _, position, orientation, intrinsics = renderer.update_camera.call_args.args
        self.assertEqual(position.shape, (2, 3))
        self.assertEqual(orientation.shape, (2, 4))
        torch.testing.assert_close(intrinsics, cfg.intrinsic_matrices)

    def test_solver_prefers_cuda_then_matching_vulkan_device(self):
        sdk = SimpleNamespace(get_devices=lambda: ("cpu", "cuda:0", "vulkan:0", "vulkan:1"))
        with patch.dict("sys.modules", ektro=sdk):
            self.assertEqual(solver_device("cuda"), "cuda:0")
            self.assertEqual(solver_device("cuda:1"), "vulkan:1")
            self.assertEqual(torch_device("vulkan:1"), "cuda:1")
            self.assertEqual(solver_device("cpu"), "cpu")

    @unittest.skipUnless(find_spec("lambdasim"), "requires the optional LambdaSim SDK")
    def test_mobile_velocity_is_consumed_once(self):
        import torch
        from roboevolve.engine.physics.lambdasim.world import _LambdaSimChassisController, _LambdaSimRobot
        from roboevolve.interface import ActionCommand, ActionType, ControlGroup

        pose = torch.zeros(2, 7)
        pose[:, -1] = 1
        velocity = torch.zeros(2, 6)
        robot = SimpleNamespace(get_root_pose=lambda frame: pose, get_root_velocity=lambda: velocity,
                                set_root_velocity=velocity.copy_)
        base = robot.chassis_controller = _LambdaSimChassisController(robot)
        rates = torch.tensor([[[.2, -.4], [.1, .3]]])
        mask = torch.tensor([[[True, True], [False, False]]])
        group = ControlGroup(rates, mask, action_type=ActionType.TWIST)
        command = ActionCommand("eval", (1, 0), "robot", groups={"chassis": group})
        _LambdaSimRobot.apply_action(robot, command)
        base.step(1 / 60)
        torch.testing.assert_close(velocity[:, [0, 5]], torch.tensor([[0., 0.], [.2, -.4]]))
        base.step(1 / 60)
        self.assertFalse(velocity.any())

    @unittest.skipUnless(find_spec("lambdasim"), "requires the optional LambdaSim SDK")
    def test_fluid_single_step_and_partial_reset(self):
        import lambdasim as sdk
        import torch

        scene = sdk.Scene(num_envs=2, gravity=(0., 0., -9.81))
        config = sdk.DFSPHConfig(particle_radius=.002, world_min=(-.1, -.1, 0.),
                                world_max=(.1, .1, .2), open_bottom=True, substeps=4)
        solver = scene.add_solver(sdk.DFSPHSolver(config=config))
        source = sdk.FluidParticleSource(positions=[[0., 0., .1], [.02, 0., .1]])
        water = scene.add_particles(name="water", source=source, solver=solver)
        physics = LambdaSimPhysics(scene=scene, physics_dt=1/240, decimation=2, device="cpu", own_scene=True)
        self.addCleanup(physics.close)
        physics.initialize()

        def positions():
            return ektro_to_torch(physics.particle_positions_array(water.path)).reshape(2, 2, 3).clone()

        initial = positions()
        self.assertAlmostEqual(physics.step(single=True).simulated_dt, 1/240)
        self.assertAlmostEqual(physics.step().simulated_dt, 2/240)
        moved = positions()
        self.assertTrue(torch.all(moved[..., 2] < initial[..., 2]))
        physics.reset([0])
        torch.testing.assert_close(positions(), torch.stack([initial[0], moved[1]]))
