"""Open a microwave door, using normalized asset joint semantics."""
from functools import cached_property
from plugin.check import Check, CheckNode, FINISH
import math
import torch
from dataclasses import replace

from task.workbench import IDENTITY
from task.tabletop import TabletopTask
from plugin.perception import joint_state
from task.registry import task
from task.base_task import validate_model_ids


@task("open_microwave", category="tabletop")
class OpenMicrowaveTask(TabletopTask):
    """Open the door using the model's calibrated hinge travel."""
    use_tabletop_collider = True
    source_task = "open_microwave"
    aloha_expert = True

    def __init__(self, **options):
        model_id = options.pop('model_id', None)
        validate_model_ids(model_id)
        if options.get("robot_name", "aloha-agilex") == "aloha-agilex" and options.get("robot_pose") is None:
            options.setdefault("arm_profile", "microwave_handle")
        super().__init__(**options)
        self.model_id = model_id
        self.align_base = self.robot_name == 'aloha-agilex' and options.get('robot_pose') is None

    def architecture(self):
        self.model_id = self.sample_models(self.model_id, "044_microwave", kind="articulation")
        self.setup_table()
        if self.robot_name == "lookie_neo_gripper":
            x, y, dx, dy = -.27, -.015, .04, .015
        else:
            x, y = (-.21, .030) if self.align_base else (-.20, -.020)
            dx, dy = (.06, .025) if self.align_base else (.055, .025)
        support_height = .042
        self.microwave = self.add_asset("microwave", "044_microwave", self.model_id,
            kind="articulation", x=(x-dx, x+dx), y=(y-dy, y+dy), clearance=support_height,
            fix_root_link=True, mass=.01, joint_positions={".*": 0.}, joint_drives={
                "door": {"joint_names_expr": ["j00_door_hinge"], "stiffness": 0., "damping": .05, "effort_limit_sim": 1.},
                "controls": {"joint_names_expr": ["j0[12]_.*"], "stiffness": 10., "damping": 1., "effort_limit_sim": 1.}})
        batch = self.assets["microwave"]
        info = batch.for_env(0)
        self.hinge = info.joint("door_hinge")["native_joint_name"]
        if len(info.metadata["articulation"]["semantic_joints"]) == 1:
            from copy import deepcopy
            drives = deepcopy(self.env_builder.scene_layout.actor("microwave").options["joint_drives"])
            del drives["controls"]
            self.env_builder.configure_actor("microwave", joint_drives=drives)
        entries = batch.entries
        boxes = torch.stack([item.bbox for item in entries])
        # The support spans the shared footprint and the allowed XY variation.
        bounds = torch.stack((boxes[:, 0].amin(0), boxes[:, 1].amax(0)))
        center = bounds.mean(0)
        size = bounds[1]-bounds[0]
        # The fixed support covers the entire XY randomization interval.
        self.add_wood_support("microwave_support", (float(size[0])+2*dx+.064, float(size[1])+2*dy+.034, support_height),
                     (x+float(center[0]), y+float(center[1])+.015, support_height/2, *IDENTITY))

        # At reset, use the live top of this environment's support block.
        self.placements[self.microwave] = replace(self.placements[self.microwave],
                                                   riser="microwave_support", z_offset=0.)

        if self.align_base:
            from plugin.randomizer.scene import resolve_place
            from roboevolve.utils.pose import Pose
            layout = self.env_builder.scene_layout
            view = layout.observation()
            stance = view.read('layout/robot/robot/pose').clone()
            # Center the stance on the sampled work area so a reset can move the handle either way.
            surface = view.read('layout/actor/table/surface_pose')
            stance[:, 0] = surface[:, 0] + x + .045
            stance[:, 1] = surface[:, 1] - .805
            half_yaw = math.radians(48.)
            stance[:, 3:] = stance.new_tensor((0., 0., math.sin(half_yaw), math.cos(half_yaw)))
            layout.execute(resolve_place(view, self.asset_resources, (('robot', 'robot', Pose(stance)),), env_ids=tuple(range(len(stance)))))

    def reset_session(self, session, *, shuffle=False):
        with self.custom_reset(session, shuffle=shuffle) as should_setup:
            if should_setup:
                for farther in (False, True):
                    ids = tuple(env for env in session.env_ids
                                if (not self.align_base and self.assets["microwave"].for_env(env).metadata["model_id"] == 0) == farther)
                    if not ids:
                        continue
                    actors = {obj.name: pose for obj, pose in self.placements.items()}
                    if farther:
                        actors["microwave"] = replace(actors["microwave"], y=tuple(value + .015 for value in actors["microwave"].y))
                    result = session.for_envs(ids).tools("interaction").place_objects(actors=actors)
                    if not result:
                        raise RuntimeError(f"{self.source_task} initial layout rejected: {result.reason}")
        return session

    def run_session(self, session):
        model = self.assets["microwave"].for_env(session.env_id).model
        handle = model["handle_grasp"]
        contacts = model["legacy"]["contact_points"]
        grasp_ids = [contacts.index(point_id) for point_id in handle["grasp"]]
        operate_id = contacts.index(handle["operate"])
        grasp = dict(pre_grasp_dis=.08, contact_point_id=grasp_ids, grasp_mode=handle["mode"])
        lookie = self.robot_name == "lookie_neo_gripper"
        if lookie:
            # Center the joint between the pads with 3 mm of clearance to the closed door panel.
            grasp.update(grasp_dis=.010, verify_approach=True, continuation={"lift": {"y": -.06}})
        settle_steps = 12 if self.aloha_expert else 90
        skill, perception, scene = self.start(session, settle_steps=settle_steps, max_attempts=3,
                                             planning_group="both_arms" if lookie else None)
        index = perception.describe_actor("microwave")["joint_names"].index(self.hinge)
        limits = perception.read("actor/microwave/qlimits")[0, index]
        lower_closed, upper_closed = abs(float(limits[0])) < 1e-7, abs(float(limits[1])) < 1e-7
        if lower_closed == upper_closed:
            raise ValueError("Microwave closed pose must be exactly one zero endpoint")
        skill.open_gripper(arm="left")
        skill.operate_joint(actor="microwave", arm="left", joint_name=self.hinge,
            grasp=grasp,
            contact_point_id=operate_id, fraction=.58,
            reference="lower" if lower_closed else "upper", settle=.25,
            max_joint_step=math.radians(2), max_position_step=.005, local_motion=True, continuous=True,
            fraction_step=.1, min_progress=.01, max_regrasps=2, joint_limit_tolerance=.001)
        # 3. Wait for the door to settle.
        scene.wait(steps=30)

    def _door_opened(self, observation):
        if observation is None:
            return False
        exists = observation.read("actor/microwave/exists")
        if not exists.any():
            return exists
        names = observation.metadata["actors"]["microwave"]["joint_names"]
        name = "j00_door_hinge" if "j00_door_hinge" in names else "joint_0"
        position, limits = joint_state(observation, "microwave", name)
        lower_closed, upper_closed = limits[:, 0].abs() < 1e-7, limits[:, 1].abs() < 1e-7
        if not (lower_closed ^ upper_closed).all():
            raise ValueError("Microwave closed pose must be exactly one zero endpoint")
        return exists & (position.abs() >= .47*(limits[:, 1]-limits[:, 0]))

    @cached_property
    def check(self):
        return Check(name=self.source_task, initial_state="closed", process_nodes=(
            CheckNode(name="closed", targets=(FINISH,),
                      transitions={FINISH: self._door_opened}),))
