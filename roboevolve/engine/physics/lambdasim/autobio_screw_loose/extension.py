"""Bind the authored AutoBio geoms before the first Ektro forward pass."""
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import json
import sys
from types import SimpleNamespace

import ektro as ek
import numpy as np
from pxr import Usd

from roboevolve.engine.physics.mujoco_autobio.mechanisms import MuJoCoExtensions
from ..ektro_utils import ektro_to_torch
from . import kernels

# The authored MuJoCo-Warp backend owns a separate round profile. Only change
# the LambdaSim loosening model; set this to False to restore its round teeth.
USE_FLAT_V_FOR_LOOSENING = True


@lru_cache(maxsize=1)
def _thread_module():
    # Isolate Ektro JIT globals; the stock solver and its SDF hooks remain untouched.
    from mujoco_ektro._src import collision_sdf

    name = __package__ + "._thread_dispatch"
    spec = spec_from_file_location(name, collision_sdf.__file__)
    module = module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        module.user_sdf = kernels.user_sdf
        module.user_sdf_grad = kernels.user_sdf_grad
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _thread_dispatch():
    return _thread_module().sdf_narrowphase


def _screw_narrowphase(host, model, device, *, flat_v=False):
    """Compact NXN candidates on-device without reducing contact pool capacity."""
    import mujoco
    from mujoco_ektro._src.collision_core import create_collision_context
    from mujoco_ektro._src.types import BroadphaseType

    dispatch = _thread_dispatch()
    if model.opt.broadphase != BroadphaseType.NXN:
        return dispatch
    sdf_type = int(mujoco.mjtGeom.mjGEOM_SDF)
    pairs = model.nxn_geom_pair_filtered.numpy()
    # NXN emits each filtered pair at most once per world. Count from the
    # compiled model, not from a hard-coded number of thread contacts.
    per_world = int((host.geom_type[pairs] == sdf_type).any(axis=1).sum())
    if not per_world:
        raise ValueError("No SDF collision candidates in compiled screw assembly")
    from .fallback import ensure_contact
    nut, bolt = host.geom("/cap:nut").id, host.geom("/tube:bolt").id
    if not any({g1, g2} == {nut, bolt} for g1, g2 in zip(host.pair_geom1, host.pair_geom2)):
        raise ValueError("Missing explicit nut/bolt contact pair")
    count = ek.zeros(1, dtype=ek.int32, device=device)
    buffers = {}
    recovery = {}

    def narrowphase(m, d, ctx):
        # First forward runs outside graph capture. Keep the buffers alive for
        # subsequent replays, including those after an in-place reset.
        bound = per_world * d.nworld
        if bound >= d.naconmax:
            return dispatch(m, d, ctx)
        if bound not in buffers:
            buffers[bound] = create_collision_context(bound, device=device)
        output = buffers[bound]
        ek.fill(count, 0)
        ek.launch(
            kernels.collect_sdf_pairs, dim=d.naconmax, device=device,
            args=[d.ncollision, m.geom_type, sdf_type, ctx.collision_pair,
                  ctx.collision_pairid, ctx.collision_worldid, count,
                  output.collision_pair, output.collision_pairid, output.collision_worldid],
        )
        _launch_thread_search(m, d, output, count, bound)
        # The centerline recovery test assumes a circular cross section.
        # The validated V profile uses the native SDF search alone.
        if not flat_v:
            ensure_contact(m, d, output, count, nut, bolt, recovery.setdefault(bound, []))

    return narrowphase


def _launch_thread_search(m, d, ctx, count, bound):
    # MuJoCo-Ektro 3.10 uses the output capacity for both the input work
    # grid and the output pool. Only the former is smaller in this adapter.
    kernel = _thread_module()._sdf_narrowphase
    ek.launch(
        kernel,
        args=[
            m.nmeshface, m.oct_child, m.oct_aabb, m.oct_coeff, m.geom_type,
            m.geom_condim, m.geom_dataid, m.geom_priority, m.geom_solmix,
            m.geom_solref, m.geom_solimp, m.geom_size, m.geom_aabb, m.geom_friction,
            m.geom_margin, m.geom_gap, m.mesh_vertadr, m.mesh_vertnum, m.mesh_faceadr,
            m.mesh_octadr, m.mesh_graphadr, m.mesh_vert, m.mesh_face, m.mesh_graph,
            m.mesh_polynum, m.mesh_polyadr, m.mesh_polynormal, m.mesh_polyvertadr,
            m.mesh_polyvertnum, m.mesh_polyvert, m.mesh_polymapadr, m.mesh_polymapnum,
            m.mesh_polymap, m.pair_dim, m.pair_solref, m.pair_solreffriction,
            m.pair_solimp, m.pair_margin, m.pair_gap, m.pair_friction, m.plugin,
            m.plugin_attr, m.geom_plugin_index, d.geom_xpos, d.geom_xmat,
            int(d.naconmax), count, ctx.collision_pair, ctx.collision_pairid,
            ctx.collision_worldid, int(m.opt.sdf_initpoints), int(m.opt.sdf_iterations),
            d.contact.dist, d.contact.pos, d.contact.frame, d.contact.includemargin,
            d.contact.friction, d.contact.solref, d.contact.solreffriction,
            d.contact.solimp, d.contact.dim, d.contact.geom, d.contact.efc_address,
            d.contact.worldid, d.contact.type, d.contact.geomcollisionid, d.nacon,
        ],
        device=d.qpos.device, dim=(m.opt.sdf_initpoints, bound),
    )


class ScrewExtension(MuJoCoExtensions):
    def __init__(self, specs, pairs, *, task_name=None):
        super().__init__(specs, pairs)
        self.flat_v = USE_FLAT_V_FOR_LOOSENING and task_name == "autobio_screw_loose"

    @classmethod
    def from_actors(cls, records, *, task_name=None):
        specs, groups = {}, {}
        for record in records:
            name = record["cfg"].name
            if name not in ("tube", "cap"):
                continue
            declaration = None
            for path in dict.fromkeys(record["wrapped_paths"]):
                stage = Usd.Stage.Open(str(path))
                raw = stage.GetDefaultPrim().GetAttribute("roboevolve:autobio").Get()
                if not raw or (declaration is not None and raw != declaration):
                    raise ValueError(f"Missing or inconsistent AutoBio mechanism for {name}")
                declaration = raw
            data = json.loads(declaration)
            specs[name] = dict(data["mechanisms"], prim_path="/" + name)
            groups.update(data["contact_pairs"])
        if set(specs) != {"cap", "tube"} or "screw" not in groups:
            raise ValueError("Incomplete screw assembly")
        extension = cls(specs, groups, task_name=task_name)
        for name, geom in (("cap", "nut"), ("tube", "bolt")):
            if [th["name"] for th in specs[name].get("threads", ())] != [geom]:
                raise ValueError(f"Expected one {geom} thread on {name}")
        return extension

    @staticmethod
    def _body_name(model, spec):
        return spec["prim_path"]

    def _pair_geom_name(self, model, reference):
        if "actor" in reference:
            return "/" + reference["actor"] + ":" + reference["geom"]
        path = reference["path"].partition("/")[2]
        candidates = [value for key, value in model.items() if key.endswith("/" + path)]
        if len(candidates) != 1:
            raise ValueError(f"Cannot resolve finger collider {path}: {candidates}, example {next((k for k in model if 'fr_link7' in k), None)}")
        return candidates[0]

    def edit_spec(self, spec, aliases):
        import mujoco
        # Reuse the authored pitch, gauge, finite-bound and integrator checks.
        self.validate(SimpleNamespace(world_count=1), {"integrator": int(spec.option.integrator)})
        self._add_threads_and_pairs(mujoco, spec, aliases)

    def bind(self, host, model, device):
        slots = model.geom_plugin_index.numpy()
        attributes = model.plugin_attr.numpy().copy()
        bounds = model.geom_aabb.numpy().copy()
        radii = model.geom_rbound.numpy().copy()
        threads = [(owner, th) for owner in self.specs.values() for th in owner["threads"]]
        if len(threads) != 2 or (slots >= 0).sum() != len(threads):
            raise ValueError("The screw solver requires exactly two helical SDFs")
        for owner, th in threads:
            gid = host.geom(self._geom_name(owner, th)).id
            slot = slots[gid]
            if slot < 0 or slot >= len(attributes) or np.count_nonzero(slots == slot) != 1:
                raise ValueError("SDF plugin missing after compilation")
            pitch, radius, lo, hi, gauge = [float(th[k]) for k in ("pitch","radius","low","high","gauge")]
            attributes[slot] = 0.
            attributes[slot,:5] = pitch, radius, lo, hi, gauge
            center = np.array([0., 0., pitch * (lo + hi) / 2])
            half = np.array([radius + 2*gauge, radius + 2*gauge, pitch*(hi-lo)/2 + 2*gauge])
            if self.flat_v:
                # Negative inside the cap, positive on the tube. Use the same
                # search envelope as the two-arm V replay (half-sizes in m).
                attributes[slot, 5] = -1.0 if th["name"] == "nut" else 1.0
                half = np.array([radius + 0.0023, radius + 0.0023, pitch * (hi - lo) / 2 + 0.0009])
            bounds[:,gid,0] = center
            bounds[:,gid,1] = half
            radii[:,gid] = np.linalg.norm(np.abs(center) + half)
        model.plugin_attr.assign(attributes)
        model.geom_aabb.assign(bounds)
        model.geom_rbound.assign(radii)
        model.callback.sdf_narrowphase = _screw_narrowphase(host, model, device, flat_v=self.flat_v)
        self.ids = [(host.geom(first).id, host.geom(second).id) for first, second in self.pair_geoms["screw"]]
        lookup = np.full((host.ngeom, host.ngeom), -1, dtype=np.int32)
        for column, (a, b) in enumerate(self.ids):
            if lookup[a,b] >= 0:
                raise ValueError("Duplicate contact sensor pair")
            lookup[a,b] = lookup[b,a] = column
        self.columns = ek.array(lookup, dtype=ek.int32, device=device)


class ScrewSensor:
    fields = ("contacts",)

    def __init__(self, world, name, pairs):
        self.world = world
        self.name = name
        ext = world._screw_extension
        if list(pairs) != list(ext.pairs["screw"]):
            raise ValueError("Screw observation order differs from compiled declarations")
        self.out = ek.zeros((world.num_envs, len(ext.ids)), dtype=ek.int32, device=world.physics._rigid_solver.runtime.device)

    def read_field(self, field, env_ids=None):
        if field not in self.fields:
            raise KeyError(field)
        data = self.world.physics._rigid_solver.runtime.ektro_data
        ek.fill(self.out, 0)
        ek.launch(kernels.count_pairs, dim=data.naconmax, device=self.out.device,
                  args=[data.nacon, data.contact.worldid, data.contact.geom, self.world._screw_extension.columns, self.out])
        values = ektro_to_torch(self.out, device=self.world.device).float()
        return values if env_ids is None else values[list(env_ids)]
