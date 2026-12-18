"""USD compilation for the Alphacore/LambdaSim rigid path.

Prepared assets and backend-specific import options stay inside this package.
Source files, the renderer and the common fabric are never mutated here.
"""
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class RigidUSDAsset:
    name: str
    path: Path
    pose: tuple = (0., 0., 0., 0., 0., 0., 1.)
    floating: bool = False
    configure: object = None
    options: dict = field(default_factory=dict)


@dataclass
class CompiledRigidScene:
    model: object
    sim_data: object
    assets: dict
    storage: object

    def close(self):
        self.model = self.sim_data = None
        self.storage.cleanup()


def compile_rigid_scene(assets, *, device, num_envs, configure_builder=None):
    from pxr import Usd, UsdGeom
    from lambdasim.scene.builder import Builder
    from .mjwarp import compatible_solver_type
    from lambdasim.scene.model import Model
    import ektro as ek

    storage = TemporaryDirectory(prefix='roboevolve-alphacore-assets-')
    prepared = {}
    try:
        class USDBuilder(Builder):
            # add_ektro's USD reader returns CustomAttribute.name, whereas its
            # builder/solver store CustomAttribute.key (including namespace).
            # Resolve only unambiguous declared attributes on this instance.
            def _qualified(self, attributes):
                result = {}
                for key, value in attributes.items():
                    if key not in self.custom_attributes:
                        matches = [a.key for a in self.custom_attributes.values() if a.name == key]
                        if len(matches) != 1:
                            raise ValueError(f'Ambiguous or unknown USD attribute: {key}')
                        key = matches[0]
                    result[key] = value
                return result

            def _process_custom_attributes(self, entity_index, custom_attrs, expected_frequency):
                return super()._process_custom_attributes(entity_index, self._qualified(custom_attrs), expected_frequency)

            def _process_joint_custom_attributes(self, joint_index, custom_attrs):
                return super()._process_joint_custom_attributes(joint_index, self._qualified(custom_attrs))

        builder = USDBuilder()
        compatible_solver_type().register_custom_attributes(builder)
        builder.add_custom_attribute(builder.CustomAttribute(name='geom_priority', namespace='alphacore',
            frequency=Model.AttributeFrequency.SHAPE, dtype=ek.int32, default=0))
        for asset in assets:
            if not asset.name.isidentifier() or asset.name in prepared:
                raise ValueError('Asset names must be unique identifiers')
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageMetersPerUnit(stage, 1.)
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            root = UsdGeom.Xform.Define(stage, '/'+asset.name).GetPrim()
            root.GetReferences().AddReference(str(Path(asset.path).resolve()))
            stage.SetDefaultPrim(root)
            if asset.configure is not None:
                asset.configure(root, stage)
            output = Path(storage.name)/(asset.name+'.usd')
            stage.Flatten().Export(str(output))
            prepared[asset.name] = output
            shape_start = len(builder.shape_label)
            builder.add_rigid_usd(str(output), root_path='/'+asset.name,
                pos=asset.pose[:3], quat=asset.pose[3:], floating=asset.floating,
                collapse_fixed_joints=False, enable_self_collisions=False,
                load_visual_shapes=False, load_visual_materials=False,
                load_sites=False, skip_mesh_approximation=True,
                **asset.options)
            # The vendor USD reader currently omits these authored MuJoCo
            # contact parameters. Preserve them before native model conversion.
            for index in range(shape_start, len(builder.shape_label)):
                prim = stage.GetPrimAtPath(builder.shape_label[index])
                if not prim:
                    continue
                for usd_name, field in (('condim', 'shape_material_condim'),
                    ('torsionalfriction', 'shape_material_mu_torsional'),
                    ('rollingfriction', 'shape_material_mu_rolling')):
                    attr = prim.GetAttribute('mjc:'+usd_name)
                    if attr and attr.HasAuthoredValueOpinion():
                        getattr(builder, field)[index] = attr.Get()
                solref = prim.GetAttribute('mjc:solref')
                if solref and solref.HasAuthoredValueOpinion():
                    builder.shape_material_solref[index] = tuple(solref.Get())
                    builder.shape_material_solref_authored[index] = 1
                priority = prim.GetAttribute('mjc:priority')
                if priority and priority.HasAuthoredValueOpinion():
                    builder.custom_attributes['alphacore:geom_priority'].values[index] = priority.Get()
        if configure_builder is not None:
            configure_builder(builder)
        model, sim_data = builder.finalize(device=device, env_num=num_envs, primvar_map={})
        return CompiledRigidScene(model, sim_data, prepared, storage)
    except BaseException:
        storage.cleanup()
        raise
