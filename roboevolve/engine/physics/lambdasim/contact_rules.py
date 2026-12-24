"""Apply local rigid parameters after LambdaSim's global contact defaults."""
from __future__ import annotations

from dataclasses import replace
from math import isfinite

from .task_parameters import _check_keys


def _vector(value, size, path):
    if not isinstance(value, (list, tuple)) or len(value) != size or not all(
        type(v) in (float, int) and isfinite(v) for v in value
    ):
        raise ValueError(f"{path} requires {size} finite numbers")
    return tuple(value)


def _properties(name, rule):
    sizes = {"friction": 3, "solref": 2, "solimp": 5}
    _check_keys(rule, {"actors", "robot", "links", "condim", "gap", "margin", "priority", *sizes}, name)
    props = {k: v for k, v in rule.items() if k not in {"actors", "robot", "links", "priority"}}
    if not props and "priority" not in rule:
        raise ValueError(f"{name}: missing contact properties")
    for key in sizes.keys() & props.keys():
        props[key] = _vector(props[key], sizes[key], f"{name}.{key}")
    if "condim" in props and (type(props["condim"]) is not int or props["condim"] not in (1, 3, 4, 6)):
        raise ValueError(f"{name}.condim must be 1, 3, 4 or 6")
    for key in ("gap", "margin"):
        if key in props and (type(props[key]) not in (int, float) or not isfinite(props[key])):
            raise ValueError(f"{name}.{key} must be finite")
    if "priority" in rule and (type(rule["priority"]) is not int or rule["priority"] < 0):
        raise ValueError(f"{name}.priority must be a nonnegative integer")
    return props


def _paths(entity, field, names):
    """Resolve names inside the owning robot, before fixed links are collapsed."""
    from lambdasim.assets.rigid.reader import read_geo_domain_records

    records = read_geo_domain_records(entity.name, entity.asset_for(0).geo_domain)
    paths = [record["path"] for record in getattr(records, field)]
    result = {}
    for name in names:
        matches = [p for p in paths if p == name or p.rsplit("/", 1)[-1] == name]
        if len(matches) != 1:
            raise ValueError(f"{entity.name}: expected one {field} match for {name!r}, got {len(matches)}")
        result[name] = matches[0]
    return result


class ContactRules:
    """Per-world callback. Resolve all rules for every unique compiled composition."""

    def __init__(self, rules, stops, robots):
        self.rules = {}
        self.stops = {}
        self.priorities = {}
        self.counts = []
        for owner, values in stops.items():
            paths = _paths(robots[owner], "joints", values)
            for name, value in values.items():
                self.stops[paths[name]] = _vector(value, 2, name)
        for name, rule in rules.items():
            props = _properties(name, rule)
            owner = rule.get("robot")
            if owner is None:
                if "links" in rule or "priority" in rule:
                    raise ValueError(f"{name}: links and priority require a robot")
                names = rule.get("actors")
            else:
                if owner not in robots or "actors" in rule:
                    raise ValueError(f"{name}: expected one declared robot and no actors")
                names = rule.get("links")
            if not isinstance(names, (list, tuple)) or not names or not all(isinstance(n, str) and n for n in names):
                raise ValueError(f"{name}: expected a nonempty list of actors or links")
            if owner is None:
                # The USD adapter namespaces every actor below /<instance>/.
                roots = tuple("/" + actor for actor in names)
            else:
                roots = tuple(_paths(robots[owner], "bodies", names).values())
                if "priority" in rule:
                    for path in roots:
                        if self.priorities.setdefault(path, rule["priority"]) != rule["priority"]:
                            raise ValueError(f"{name}: conflicting priority for {path}")
            self.rules[name] = roots, props

    def apply(self, desc):
        missing = self.stops.keys() - {j.path for j in desc.joints}
        if missing:
            raise ValueError(f"Joint stop calibration: missing compiled joints {sorted(missing)}")
        joints = tuple(replace(j, limit_solref=self.stops[j.path]) if j.path in self.stops else j
                       for j in desc.joints)
        hits = {name: dict.fromkeys(roots, 0) for name, (roots, _) in self.rules.items()}
        geoms = []
        for geom in desc.geoms:
            changes = {}
            for name, (roots, props) in self.rules.items():
                for root in roots:
                    # A world-folded collider can lose its body but retains its source path.
                    if not (geom.body_path == root or geom.path.startswith(root + "/")):
                        continue
                    hits[name][root] += 1
                    for key, value in props.items():
                        if changes.setdefault(key, value) != value:
                            raise ValueError(f"{name}: conflicting {key} for {geom.path}")
            geoms.append(replace(geom, **changes) if changes else geom)
        for name, counts in hits.items():
            for path, count in counts.items():
                if not count:
                    raise ValueError(f"contact_rules.{name}: no colliders for {path}")
        self.counts.append({name: sum(row.values()) for name, row in hits.items()})
        return replace(desc, joints=joints, geoms=tuple(geoms))

    def edit_spec(self, spec, aliases):
        # Priority is shared across packed variants. Do not change only the carrier.
        pass

    def bind(self, host, model, device):
        """Apply whole-link priority after binding variants, before the first forward."""
        for path, priority in self.priorities.items():
            body = host.body(path)
            start, count = int(body.geomadr[0]), int(body.geomnum[0])
            if not count:
                raise ValueError(f"Missing compiled collision geometry: {path}")
            host.geom_priority[start:start + count] = priority
        model.geom_priority.assign(host.geom_priority.copy())
