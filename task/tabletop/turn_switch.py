"""Choose the arm from the rocker direction and press its calibrated side."""
from roboevolve.observation.utils.values import index_points
from functools import cached_property, partial
from plugin.check import Check, CheckNode, FINISH
import math
import torch
from roboevolve.utils.pose import Pose
from task.tabletop import TabletopTask
from plugin.perception import joint_state
from task.registry import task
from task.base_task import validate_model_ids

from roboevolve.scene.actor import configure_body


@task("tabletop.turn_switch", category="tabletop")
class TurnSwitchTask(TabletopTask):
    """Rocker reaches at least 80% of its real joint range."""
    use_tabletop_collider = True
    source_task = "turn_switch"
    aloha_expert = True

    def __init__(self, **options):
        model_id = options.pop('model_id', None)
        validate_model_ids(model_id)
        super().__init__(**options)
        self.model_id = model_id

    def architecture(self):
        self.model_id = self.sample_models(self.model_id, "056_switch", kind="articulation")
        self.setup_table()
        height = .082
        block = self.asset_resources.describe_actor("rigid", "086_woodenblock/0")
        self.switch = self.add_asset("switch", "056_switch", self.model_id, kind="articulation",
            x=(-.085, .085), y=(-.14, -.02), yaw=(-math.pi/4, math.pi/4), clearance=height,
            configure_prim=self._switch_mount(block, height),
            fix_root_link=True, mass=.01, joint_positions={".*": 0.}, initial_qpos=(0.,),
            joint_drives={"rocker": {"joint_names_expr": [".*"], "stiffness": 0., "damping": .05, "effort_limit_sim": 1.}})
        self.joint_name = self.assets["switch"].for_env(0).joint("switch_toggle")["native_joint_name"]

    def run_episode(self, session):
        # 1. Settle the scene and select the arm from the switch orientation.
        press_fraction = 0.98
        press_overtravel = 0.0
        info = self.assets["switch"].for_env(session.env_id)
        index = info.single_joint_index()
        joint = info.joint("switch_toggle")
        parent_link = joint["parent_link"].rsplit("/", 1)[-1]
        quick_start = self.robot_name in ("aloha-agilex", "lookie_neo_gripper")
        group = "both_arms" if self.robot_name == "lookie_neo_gripper" else None
        skill, perception, scene = self.start(session, settle_steps=2 if quick_start else 90, max_attempts=3, planning_group=group)
        contact = Pose(index_points(perception.read("actor/switch/point/contact/env"), (slice(None, None, None), 0,))).to_transformation_matrix()
        # These assets still bind press/contact 0 to the fixed parent. The old
        # task rebinds it to the rocker in memory. Compute the same endpoint
        # around the normalized physical hinge here, without editing metadata
        # or treating the fixed reference as an already moving point.
        parent = Pose(perception.read(f"actor/switch/link/{parent_link}/pose")).to_transformation_matrix()
        hinge = parent @ contact.new_tensor(joint["reference_frame"]["matrix"])
        # The fixed switch body's local +Z is its outward face normal.
        # Select by heading, independent of position and rocker contact offset.
        arm = "right" if parent[0, 0, 2] > 0 else "left"
        point_base = info.metadata["points"]["contact"][0]["base"]
        reference_q = (perception.read("actor/switch/qpos")[:, index]
                       if point_base == joint["child_link"].rsplit("/", 1)[-1] else joint["default_q"])
        limits = perception.read("actor/switch/qlimits")[:, index]
        measured = perception.read("actor/switch/qpos")[:, index]
        goal = limits[:, 0]+press_fraction*(limits[:, 1]-limits[:, 0])
        # 2. Compute the hinge arc and fingertip candidates from the measured opening.
        def rocker_rotation(qpos):
            half = (qpos-reference_q)[:, None]/2
            quat = torch.cat((hinge[:, :3, 2]*half.sin(), half.cos()), dim=-1)
            return Pose(torch.cat((torch.zeros_like(quat[:, :3]), quat), dim=-1)).R

        def contact_position(qpos):
            radius = contact[:, :3, 3]-hinge[:, :3, 3]
            return (rocker_rotation(qpos) @ radius[..., None]).squeeze(-1)+hinge[:, :3, 3]

        initial_position, final_position = contact_position(measured), contact_position(goal)
        grasp = Pose(skill.get_grasp_pose(actor="switch", arm=arm, contact_point_id=0, plan=False)).R
        grasp = rocker_rotation(measured) @ grasp
        # Align the robot asset's calibrated fingertip with the contact point.
        tip_offset = skill.get_forward_offset(arm=arm, frame="fingertip", reference="tcp")
        candidates = []
        for pitch in (0., -math.pi/12, math.pi/12, -math.pi/6, math.pi/6):
            c, s = math.cos(pitch), math.sin(pitch)
            frame = contact.clone()
            frame[:, :3, :3] = grasp @ contact.new_tensor(((c, 0., s), (0., 1., 0.), (-s, 0., c)))
            approach = frame[:, :3, 0]
            pre, touch, final, retreat = (frame.clone() for _ in range(4))
            pre[:, :3, 3] = initial_position-(tip_offset+.03)*approach
            touch[:, :3, 3] = initial_position-tip_offset*approach
            final[:, :3, 3] = final_position-(tip_offset-press_overtravel)*approach
            retreat[:, :3, 3] = final[:, :3, 3]-.03*approach
            path = torch.stack((pre, touch, final, retreat), dim=1)
            candidates.append(Pose.from_matrix(path)[:])
            path[..., :3, 1:3] *= -1
            candidates.append(Pose.from_matrix(path)[:])
        # 3. Close the gripper and move to the approach pose.
        if quick_start:
            skill.command_gripper(arm=arm, command=0., hold=.10)
        else:
            skill.close_gripper(arm=arm)
        chosen = skill.select_path(arm=arm, candidates=torch.stack(candidates, dim=1), grasp_mode="side")
        skill.move_to_pose(arm=arm, target_pose=chosen[:, 0])
        if group:
            # Keep the waist and the opposite arm still during the short rocker press.
            skill = session.tools("skill", robot="robot", arm=arm, max_attempts=3, debug=session.debug)
        def contact_motion(target):
            if group:
                skill.follow_path(arm=arm, target_pose=target, steps=4, max_velocity=.35, max_acceleration=.8)
            else:
                skill.move_to_pose_local(arm=arm, target_pose=target, max_joint_excursion=.25, max_joint_travel=.45)

        # 4. Approach the rocker before tracking the short hinge arc.
        approach = Pose(chosen[:, 1]).R[:, :, 0]
        contact_motion(chosen[:, 1])
        start = perception.read("actor/switch/qpos")[:, index].clone()
        threshold = limits[:, 0]+.8*(limits[:, 1]-limits[:, 0])
        for fraction in (.25, .5, .75, 1.):
            if (perception.read("actor/switch/qpos")[:, index] >= threshold).all():
                break
            target = chosen[:, 2].clone()
            target[:, :3] = contact_position(torch.lerp(start, goal, fraction))-tip_offset*approach
            contact_motion(target)
        # 5. Add small presses based on the measured opening.
        for extra in (.00025, .0005, .00075, .001):
            measured = perception.read("actor/switch/qpos")[:, index]
            if (measured >= threshold).all():
                break
            target = chosen[:, 2].clone()
            target[:, :3] += extra*approach
            skill.follow_path(arm=arm, poses=target[:, None],
                              max_velocity=.1, max_acceleration=.2, hold=.2)
        # 6. Retract and let the switch settle.
        retreat = skill.get_tcp_pose(arm=arm).clone()
        retreat[:, :3] -= .03*approach
        contact_motion(retreat)
        scene.wait(steps=30)

    def _switch_turned(self, observation):
        qpos, limits = joint_state(observation, "switch", self.joint_name)
        return qpos >= limits[:, 0]+.8*(limits[:, 1]-limits[:, 0])

    @cached_property
    def check(self):
        return Check(name=self.source_task, initial_state="turning", process_nodes=(
            CheckNode(name="turning", targets=(FINISH,),
                      transitions={FINISH: self._switch_turned}),))

    @staticmethod
    def _switch_mount(block, height):
        return partial(TurnSwitchTask._mount, wood=str(block.path / "object.usd"), wood_box=block.bbox.tolist(), height=height)

    @staticmethod
    def _mount(prim, stage, *, wood, wood_box, height):
        import numpy as np
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        configure_body(prim, stage, drives=True)
        transform = UsdGeom.XformCache()
        root_inverse = transform.GetLocalToWorldTransform(prim).GetInverse()
        points = []
        for mesh in (p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh)):
            local = np.asarray(transform.GetLocalToWorldTransform(mesh) * root_inverse)
            points.append(np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get()) @ local[:3, :3] + local[3, :3])
        vertices = np.concatenate(points)
        box = Gf.Range3d(Gf.Vec3d(*vertices.min(0)), Gf.Vec3d(*vertices.max(0)))
        size, center = box.GetSize(), box.GetMidpoint()
        rim = size[0] * .06
        footprint = (size[0] + 2 * rim, max(size[1], size[0] / 2) + 2 * rim)
        target = Gf.Vec3d(*footprint, height)
        low, high = (Gf.Vec3d(*end) for end in wood_box)
        scale = Gf.Matrix4d().SetScale(Gf.CompDiv(target, high - low))
        floor_center = Gf.Vec3d(center[0], center[1], box.GetMin()[2] - height / 2)
        offset = Gf.Matrix4d().SetTranslate(-(low + high) / 2) * scale * Gf.Matrix4d().SetTranslate(floor_center)
        base = next(p for p in Usd.PrimRange(prim) if p.GetName() == "base" and p.HasAPI(UsdPhysics.RigidBodyAPI))
        root_in_base = transform.GetLocalToWorldTransform(prim) * transform.GetLocalToWorldTransform(base).GetInverse()
        support = UsdGeom.Xform.Define(stage, base.GetPath().AppendChild("SwitchPedestal"))
        support.GetPrim().GetReferences().AddReference(wood)
        support.MakeMatrixXform().Set(offset * root_in_base)
        TurnSwitchTask._configure_fixed_support(support.GetPrim(), stage)
