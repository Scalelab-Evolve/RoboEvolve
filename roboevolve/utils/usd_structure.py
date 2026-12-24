"""Ordered, stage-local USD schema lookups. Keep paths, never live prim handles."""
from __future__ import annotations

from dataclasses import dataclass
from weakref import ref


def _reference_key(prim, layers):
    """Share descendants only for a direct, unmodified external reference.

    A local child, variant, inherit, relocation or an additional contributing
    opinion invalidates the shortcut. Root properties (e.g. pose) stay local.
    """
    if not prim.HasAuthoredReferences() or prim.IsInstance() or prim.IsInstanceProxy():
        return None
    stack = prim.GetPrimStack()
    if len(stack) != 2:
        return None
    local, source = stack
    if (local.layer not in layers or local.path != prim.GetPath() or source.layer in layers
            or local.nameChildren or set(local.ListInfoKeys()) - {"specifier", "typeName", "references"}):
        return None
    refs = local.referenceList.GetAppliedItems()
    if len(refs) == 1 and refs[0].assetPath:
        return source.layer, source.path
    return None


@dataclass(frozen=True)
class Attribute:
    name: str


def _predicate(schema):
    from pxr import Usd

    if isinstance(schema, tuple):
        checks = tuple(map(_predicate, schema))
        return lambda prim: any(check(prim) for check in checks)
    if isinstance(schema, Attribute):
        return lambda prim: prim.HasAttribute(schema.name)
    if isinstance(schema, str):
        return lambda prim: prim.GetName() == schema
    if issubclass(schema, Usd.APISchemaBase):
        return lambda prim: prim.HasAPI(schema)
    return lambda prim: prim.IsA(schema)


def _scan(root, schema, proxies, exclude):
    from pxr import Usd

    stage = root.GetStage()
    matches = _predicate(schema)
    predicate = Usd.TraverseInstanceProxies() if proxies else Usd.PrimDefaultPredicate
    tree = iter(Usd.PrimRange(root, predicate))
    layers = set(stage.GetLayerStack())
    reuse = (not exclude and stage.GetPopulationMask().IncludesSubtree("/") and not stage.GetLoadRules().GetRules()
             and not any(layer.relocates for layer in layers))
    result, references = [], {}
    pending = None
    for prim in tree:
        if exclude and str(prim.GetPath()) in exclude:
            tree.PruneChildren()
            continue
        if pending is not None and not prim.GetPath().HasPrefix(pending[0]):
            path, key, start = pending
            references[key] = tuple(p[len(str(path)):] for p in result[start:])
            pending = None
        if matches(prim):
            result.append(str(prim.GetPath()))
        if reuse and pending is None:
            key = _reference_key(prim, layers)
            if key is not None:
                if key in references:
                    tree.PruneChildren()
                    prefix = str(prim.GetPath())
                    result.extend(prefix + suffix for suffix in references[key])
                else:
                    pending = prim.GetPath(), key, len(result)
    return tuple(result)


class StageStructure:
    """Owned by ResourceManager. USD change notices invalidate only structural data."""

    def __init__(self, stage):
        self.cache = {}
        self.attributes = set()
        stage._roboevolve_structure = ref(self)

    def paths(self, root, schema, proxies=False, exclude=frozenset()):
        path = str(root.GetPath())
        key = schema, proxies, path, exclude
        if key not in self.cache:
            for item in schema if isinstance(schema, tuple) else (schema,):
                if isinstance(item, Attribute):
                    self.attributes.add(item.name)
            parent = path
            while parent != "/":
                parent = parent.rpartition("/")[0] or "/"
                ancestor = self.cache.get((schema, proxies, parent, exclude))
                if ancestor is not None:
                    prefix = path + "/"
                    self.cache[key] = tuple(p for p in ancestor if p == path or p.startswith(prefix))
                    break
            else:
                self.cache[key] = _scan(root, schema, proxies, exclude)
        return self.cache[key]


def schema_paths(root, schema, *, proxies=False, exclude=()):
    """Match an API, type, Attribute, literal name or tuple of alternatives in USD order."""
    exclude = frozenset(exclude)
    index = getattr(root.GetStage(), "_roboevolve_structure", None)
    structure = index() if index else None
    if structure is None:
        return _scan(root, schema, proxies, exclude)
    return structure.paths(root, schema, proxies, exclude)


def schema_prims(root, schema, *, proxies=False, exclude=()):
    stage = root.GetStage()
    return map(stage.GetPrimAtPath, schema_paths(root, schema, proxies=proxies, exclude=exclude))
