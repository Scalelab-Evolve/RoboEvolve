"""Bounded one-tick differential IK for revolute chains using observed joint angles."""

import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation


@lru_cache(maxsize=32)
def chain(urdf, names, ee_link):
    root = ET.parse(urdf).getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    spec = []
    previous = None
    for name in names:
        j = joints[name]
        if j.get("type") not in ("revolute", "continuous") or (
            previous and j.find("parent").get("link") != previous
        ):
            raise ValueError("Differential IK requires an ordered contiguous revolute chain")
        previous = j.find("child").get("link")
        origin = j.find("origin")
        attrs = {} if origin is None else origin.attrib
        xyz = np.fromstring(attrs.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(attrs.get("rpy", "0 0 0"), sep=" ")
        a = np.fromstring(j.find("axis").get("xyz"), sep=" ")
        limit = j.find("limit")
        limits = {} if limit is None or j.get("type") == "continuous" else limit.attrib
        spec.append(
            (
                xyz,
                Rotation.from_euler("xyz", rpy),
                a / np.linalg.norm(a),
                float(limits.get("lower", "-inf")),
                float(limits.get("upper", "inf")),
            )
        )
    if previous != ee_link:
        raise ValueError("Differential IK chain must end at the commanded wrist")
    return spec


def increment(q, current, target, spec):
    # Anchor reverse FK at the measured EE, in the same frame as the target.
    xyz = np.array(current[:3], dtype=float)
    wrist = xyz.copy()
    rotation = Rotation.from_quat(current[3:])
    angle = (Rotation.from_quat(target[3:]) * rotation.inv()).as_rotvec()
    axes, linear = [], []
    for qi, (offset, origin, axis, _, _) in reversed(list(zip(q, spec, strict=True))):
        world_axis = rotation.apply(axis)
        axes.append(world_axis)
        linear.append(np.cross(world_axis, wrist - xyz))
        rotation = rotation * (origin * Rotation.from_rotvec(axis * qi)).inv()
        xyz = xyz - rotation.apply(offset)
    angular = np.stack(axes[::-1], axis=1)
    jac = np.stack(linear[::-1], axis=1)
    angle *= min(1.0, 0.035 / max(np.linalg.norm(angle), 1e-12))
    shift = target[:3] - wrist
    shift *= min(1.0, 0.012 / max(np.linalg.norm(shift), 1e-12))
    u, s, vt = np.linalg.svd(angular, full_matrices=True)
    rank = np.count_nonzero(s > 1e-8)
    sv = s[:rank]
    orient = vt[:rank].T @ ((sv / (sv**2 + 0.02**2)) * (u[:, :rank].T @ angle))
    null = vt[rank:].T
    jn = jac @ null
    dq = orient + null @ jn.T @ np.linalg.solve(jn @ jn.T + 0.025**2 * np.eye(3), shift - jac @ orient)
    dq *= min(1.0, 0.055 / max(np.max(np.abs(dq)), 1e-12))
    return np.clip(q + dq, [x[3] for x in spec], [x[4] for x in spec])
