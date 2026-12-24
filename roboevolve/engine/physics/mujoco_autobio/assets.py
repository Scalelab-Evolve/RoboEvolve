"""Asset-authored mechanism declarations; only the spawned stage is modified."""
import json
import math
from bisect import bisect_left
from copy import deepcopy
from functools import cache


def configure_asset(prim, stage, *, mechanisms, fixed=False, contact_pairs=None, initial_qpos=None):
    from pxr import Sdf, UsdPhysics
    from roboevolve.utils.usd_structure import schema_prims
    from roboevolve.scene.actor import configure_body

    configure_body(prim, stage, fixed=fixed)
    pending = dict(initial_qpos or {})
    for joint in schema_prims(prim, UsdPhysics.Joint) if pending else ():
        if joint.GetName() not in pending:
            continue
        value = float(pending.pop(joint.GetName()))
        angular = joint.IsA(UsdPhysics.RevoluteJoint)
        if not math.isfinite(value) or not (angular or joint.IsA(UsdPhysics.PrismaticJoint)):
            raise ValueError('Initial joint positions require finite revolute/prismatic coordinates')
        # Author before Newton warmup; otherwise a closed-only latch can
        # engage before Actor.initialize writes the intended open pose.
        joint.CreateAttribute('newton:'+('angular' if angular else 'linear')+':position',
                              Sdf.ValueTypeNames.Float).Set(math.degrees(value) if angular else value)
    if pending:
        raise ValueError(f'Unknown initial mechanism joints: {sorted(pending)}')
    declaration = {'mechanisms': mechanisms, 'contact_pairs': contact_pairs or {}}
    prim.CreateAttribute('roboevolve:autobio', Sdf.ValueTypeNames.String).Set(json.dumps(declaration))


def stage_declarations(stage, model=None):
    """Validate cloned declarations and return the native template world's schema.

    Newton compiles world 0 once, then tiles its topology. Declaration values
    must agree across clones; poses and simulation state may differ by world.
    """
    count = max(1, model.world_count) if model is not None else 1
    labels = {} if count == 1 else {
        str(label): int(world) for kind in ('body', 'joint', 'shape')
        for label, world in zip(getattr(model, kind+'_label'), getattr(model, kind+'_world').numpy())}

    ordered = sorted(labels)

    @cache
    def world_of(path):
        # The exact owner and all its descendants must agree, even if the
        # owner itself has a body label. Ignore similarly named siblings.
        worlds = {labels[path]} if path in labels else set()
        prefix = path + '/'
        for i in range(bisect_left(ordered, prefix), len(ordered)):
            if not ordered[i].startswith(prefix):
                break
            worlds.add(labels[ordered[i]])
        if len(worlds) != 1:
            raise ValueError(f'Mechanism path must belong to one native world: {path}: {sorted(worlds)}')
        return worlds.pop()

    worlds = [({}, {}) for _ in range(count)]
    records = [dict() for _ in range(count)]
    from roboevolve.utils.usd_structure import Attribute, schema_prims
    for prim in schema_prims(stage.GetPseudoRoot(), Attribute("roboevolve:autobio")):
        attribute = prim.GetAttribute('roboevolve:autobio')
        if not attribute or not attribute.HasAuthoredValueOpinion():
            continue
        record = json.loads(attribute.Get())
        name, path = prim.GetName(), str(prim.GetPath())
        world = world_of(path) if count > 1 else 0
        if world < 0:
            raise ValueError('Batched mechanisms must belong to local worlds, not global entities')
        owners, pairs = worlds[world]
        if name in owners:
            raise ValueError(f'Duplicate mechanism owner in world {world}: {name}')
        owners[name] = {**record['mechanisms'], 'prim_path': path}
        records[world][name] = deepcopy(record)
        parent = str(prim.GetParent().GetPath())
        for key, group in record.get('contact_pairs', {}).items():
            if key in pairs:
                raise ValueError(f'Duplicate explicit contact group: {key}')
            pairs[key] = deepcopy(group)
            for pair in pairs[key]:
                for endpoint in ('first', 'second'):
                    reference = pair[endpoint]
                    field = 'actor' if 'actor' in reference else 'path'
                    if not reference[field].startswith('/'):
                        reference[field] = parent+'/'+reference[field]
                    if count > 1 and world_of(reference[field]) not in (world, -1):
                        raise ValueError(f'Contact pair {key!r} crosses native worlds')
            # Compare paths relative to the env, so absolute clone paths are also valid.
            canonical = records[world][name]['contact_pairs'][key] = deepcopy(pairs[key])
            for pair in canonical:
                for reference in (pair['first'], pair['second']):
                    field = 'actor' if 'actor' in reference else 'path'
                    reference[field] = reference[field].replace(parent+'/', '{ENV}/', 1)
    if any(record != records[0] for record in records[1:]):
        raise ValueError('Batched MuJoCo worlds require matching mechanism/contact declarations in every env')
    owners, pairs = worlds[0]
    for name, owner in owners.items():
        owner['world_paths'] = [world[0][name]['prim_path'] for world in worlds]
    return owners, pairs
