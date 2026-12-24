"""Collection profiles must be usable before Kit and the optional physics SDK start."""
import unittest
from types import SimpleNamespace

from plugin.randomizer.scene_catalog import load_scene_catalog
from roboevolve.configs import DEFAULT_COLLECT_CONFIG, compose_config, read_config
from script.collect_data import configs_from_yaml, parse_collection_args
from script.collection_worlds import scene_args, scene_worlds
from script.eval_policy import DEFAULT_EVAL_CONFIG
from task.registry import ALOHA_TASKS, _task_class, task_category


SUITE = DEFAULT_COLLECT_CONFIG.with_name("aloha-10tasks-v1.yml")


class AlohaCollection(unittest.TestCase):
    def test_registered_profiles(self):
        tasks = read_config(SUITE)["tasks"]
        self.assertEqual(len(tasks), 10)
        self.assertCountEqual(tasks, ALOHA_TASKS)
        catalog = load_scene_catalog()["tasks"]
        for name, package in ALOHA_TASKS.items():
            with self.subTest(task=name):
                category = "laboratory" if package == "autobio" else package
                self.assertEqual(task_category(name), category)
                self.assertEqual(catalog[name]["category"], category)
        for suffix in ("", "-base", "-15hz"):
            with self.subTest(profile=suffix):
                profile = read_config(DEFAULT_EVAL_CONFIG.with_name(f"{SUITE.stem}{suffix}.yml"))
                self.assertEqual(profile["tasks"], tasks)
                self.assertCountEqual(profile["max_steps"], tasks)
                self.assertTrue(all(limit > 0 for limit in profile["max_steps"].values()))

    def test_expert_profiles(self):
        for task, category in ALOHA_TASKS.items():
            with self.subTest(task=task):
                args = parse_collection_args(["--task", task, "--num-envs", "16"])
                _, cfg = configs_from_yaml(args.resolved_config, instance_id="collector")
                self.assertEqual(args.program, "script.collect_data:run_expert")
                mobile = task in ("put_bottles_dustbin_mobile", "place_pizza_oven_mobile")
                robot = "aloha-agilex-mobile" if mobile else "aloha-agilex"
                self.assertEqual(cfg.task_options["robot_name"], robot)
                physics = "mujoco-autobio" if category == "autobio" else "newton_mjwarp"
                if task in ("pour_drink", "fold_cloth"):
                    physics = "lambdasim"
                self.assertEqual(args.physics, physics)
                self.assertEqual(cfg.render["backend"], "isaac_rtx")
                self.assertFalse(cfg.render["keep_render_products_enabled"])
                self.assertEqual(cfg.render["antialiasing_mode"], "DLAA")
                camera = args.sensor["camera"]
                self.assertEqual((camera["width"], camera["height"], camera["vertical_fov"]), (320, 240, 40))
                self.assertFalse(camera["third_view"]["enabled"])
                frames = args.data["datasets"]["frames"]
                self.assertEqual(frames["type"], "hdf5")
                self.assertFalse(frames["options"]["video"])
                self.assertTrue(args.record_through_completion)
                lerobot = parse_collection_args(["--task", task, "--dataset", "lerobo"])
                frames = lerobot.data["datasets"]["frames"]
                self.assertEqual(frames["type"], "lerobot")
                self.assertEqual(lerobot.data["every_n_steps"], args.data["every_n_steps"])
                self.assertEqual(frames["options"]["robot_type"], args.task_options["robot_name"])
                self.assertEqual("robot/robot/chassis/command" in frames["keys"], mobile)
                worlds = scene_worlds(args.resolved_config)
                self.assertEqual(sum(w["num_envs"] for w in worlds), 16)
                self.assertEqual(len({w["scene_id"] for w in worlds}), len(worlds))

    def test_policy_observations_exclude_review_camera(self):
        keys = ("robot/robot/qpos", "sensor/head_camera/rgb", "sensor/left_camera/rgb", "sensor/right_camera/rgb")
        available = (*keys, "sensor/third_view_camera/rgb", "actor/object/pose")
        for name in ALOHA_TASKS:
            with self.subTest(task=name):
                task = object.__new__(_task_class(name))
                self.assertEqual(task.resolve_policy_keys(available), keys)

    def test_legacy_expert_program(self):
        args = parse_collection_args(["--task", "turn_switch", "--program", "task.workbench:expert"])
        self.assertEqual(args.program, "script.collect_data:run_expert")

    def test_task_instructions(self):
        from roboevolve.scene.layout.asset_info import AssetInfoBatch

        def vessel(name):
            model = {"provenance": {"source_usd": f"vessels/{name}.usd"}}
            return AssetInfoBatch((SimpleNamespace(model={}), SimpleNamespace(model=model)))

        # Use the per-scene fields without starting Kit or constructing the world.
        def scene(name, **fields):
            task = object.__new__(_task_class(name))
            vars(task).update(fields, task_name=name)
            return task

        cabinet = scene("put_object_cabinet", object_category="073_rubikscube", companion_category="112_tea-box")
        cloth = scene("fold_cloth", asset_category="123_dress_shirt")
        drink = scene("pour_drink", assets={"cup": vessel("cup_nescafe"), "bottle": vessel("bottle_oolong")})
        tube = scene("autobio_transfer_tube", agilex=False)
        self.assertEqual(cabinet.instruction_for_env(1),
                         "Put the puzzle cube and the tea box in the lower drawer, then close it.")
        self.assertEqual(cloth.instruction_for_env(1),
                         "Fold the left sleeve of the dress shirt inward, then fold the right sleeve inward, "
                         "and finally fold the hem upward toward the collar.")
        self.assertEqual(drink.instruction_for_env(1),
                         "Pour the drink into the coffee mug and return the oolong tea bottle to the table.")
        self.assertEqual(drink.instruction_for_env(0),
                         "Pour the drink into the cup and return the bottle to the table.")
        self.assertEqual(tube.instruction_for_env(1),
                         "Move the tube from the source rack to an open hole in the target rack.")

        tube = scene("autobio_transfer_tube", agilex=True, left_source=(True, False))
        self.assertEqual(tube.episode_descriptions(seed=123, env_id=1, episode_id=2), (
            "With the right arm, pick the tube up at the right rack. Set it into the center rack in an open hole.",
            "Pick up the tube from the right rack with the right arm and insert it in an open hole in the center rack.",
            "With the right arm, leave the tube from the right rack in an open hole in the center rack.",
            "With the right arm, retrieve the tube from the right rack and seat it in an open slot in the center rack.",
        ))
        self.assertIn("with the left arm", tube.episode_descriptions(123, 0, 2)[0])

    def test_seeded_scene_assignment(self):
        args = parse_collection_args(["--task", "turn_switch", "--seed", "123",
                                      "--num-envs", "5", "--num-scenes", "2"])
        # Scene order and per-world seeds must survive catalog reorganization.
        worlds = scene_args(args)
        self.assertEqual([(w.scene_id, w.num_envs, w.seed) for w in worlds], [
            ("0910_841638", 3, 374463918),
            ("0676_841500", 2, 1749090055),
        ])
        self.assertEqual((args.scene_id, args.num_envs, args.seed), (None, 5, 123))
        self.assertNotEqual(worlds[0].data["path"], worlds[1].data["path"])

    def test_scene_limits(self):
        config = parse_collection_args(["--task", "turn_switch", "--num-envs", "2"]).resolved_config
        for count in (0, -1):
            with self.assertRaisesRegex(ValueError, "num_scenes must be positive"):
                scene_worlds(dict(config, num_scenes=count))
        worlds = scene_worlds(dict(config, num_scenes=100))
        self.assertEqual([w["num_envs"] for w in worlds], [1, 1])
        pinned = dict(config, scene_id="0910_841638")
        self.assertEqual(scene_worlds(pinned), [pinned])

    def test_explicit_profile(self):
        args = parse_collection_args(["--config", str(SUITE), "--dataset", "hdf5",
                                      "--program", "example:play", "--set", "sensor.camera.width=640"])
        self.assertEqual(args.program, "example:play")
        self.assertEqual(args.sensor["camera"]["width"], 640)
        self.assertEqual(args.data["datasets"]["frames"]["type"], "hdf5")
        self.assertEqual(args.render["backend"], "isaac_rtx")

    def test_suite_matches_task_selection(self):
        for task in ALOHA_TASKS:
            with self.subTest(task=task):
                direct = parse_collection_args(["--task", task])
                suite = parse_collection_args(["--config", str(SUITE), "--task", task, "--dataset", "hdf5"])
                self.assertEqual(suite.resolved_config, direct.resolved_config)
                child = parse_collection_args(["--config", str(SUITE.with_suffix("") / f"{task}.yml")])
                self.assertEqual(child.resolved_config, direct.resolved_config)

    def test_base_dataset_keeps_its_own_options(self):
        dataset = compose_config(DEFAULT_COLLECT_CONFIG.parent / "dataset/base.yml")
        for task in ("fold_cloth", "put_bottles_dustbin_mobile"):
            with self.subTest(task=task):
                args = parse_collection_args(["--task", task, "--dataset", "base"])
                self.assertEqual(args.data["datasets"], dataset["datasets"])

    def test_solver_override_replaces_backend_options(self):
        for task in ALOHA_TASKS:
            with self.subTest(task=task):
                args = parse_collection_args(["--task", task, "--physics", "lambdasim",
                                              "--set", "physics_options.solver_cfg.iterations=17"])
                _, cfg = configs_from_yaml(args.resolved_config, instance_id="collector")
                self.assertEqual(args.physics_options, {"solver_cfg": {"iterations": 17}})
                self.assertEqual(cfg.sim["solver_cfg"]["iterations"], 17)

    def test_particle_solver_selection(self):
        for physics in ("newton_mjwarp", "physx"):
            with self.subTest(physics=physics):
                cloth = parse_collection_args(["--task", "fold_cloth", "--physics", physics])
                self.assertEqual(cloth.task_options["cloth_solver"], "newton_vbd")
                self.assertNotIn("solver_options", cloth.task_options)
                self.assertEqual((cloth.capture["physics_dt"], cloth.capture["decimation"]), (1 / 240, 4))
                if physics == "newton_mjwarp":
                    self.assertFalse(cloth.physics_options["load_visual_shapes"])
                    self.assertEqual(cloth.physics_options["solver_cfg"]["nconmax"], 1024)
                drink = parse_collection_args(["--task", "pour_drink", "--set", f"physics={physics}"])
                self.assertEqual(drink.task_options["fluid_solver"], "newton_implicit_mpm")

        cloth = parse_collection_args(["--task", "fold_cloth"])
        self.assertEqual(cloth.task_options["cloth_solver"], "verafiber_xpbd")
        self.assertEqual((cloth.capture["physics_dt"], cloth.capture["decimation"]), (1 / 60, 1))
        drink = parse_collection_args(["--task", "pour_drink"])
        self.assertEqual(drink.task_options["fluid_solver"], "lambdasim_df_sph")

    def test_native_profiles(self):
        for task in ("lab.A_close_thermal_cycler", "supermarket.A_transfer_crate", "kitchen.A_carry_pot"):
            with self.subTest(task=task):
                args = parse_collection_args(["--task", task])
                self.assertIsNone(args.program)
                self.assertEqual(scene_worlds(args.resolved_config), [args.resolved_config])
