"""MuJoCo model extensions: locks, detents, buttons, threads and explicit contact pairs."""
from __future__ import annotations

from pathlib import Path
from copy import deepcopy
import math

import numpy as np

from .kernels import _get_mechanism_kernels


class MuJoCoExtensions:
    """What instruments need from MuJoCo beyond Newton's model conversion.

    Before the MuJoCo spec is compiled, ``edit_spec`` adds elements the Newton
    model cannot carry: a lid lock is a joint equality that pins one joint.
    ``apply`` then runs before every solver step on the model's device:

    - A detent adds ``stiffness * nearest notch`` to its joint force. The
      joint's own spring (reference zero) supplies ``-stiffness * q``, so
      together they pull to the nearest notch, the force law of AutoBio's
      detent plugin.
    - A lock switches its equality from the lid position and release detent.

    A button is a touch sensor on a spherical site of an owner or an explicit
    articulation link, which ``edit_spec`` adds at the given local pose. ``observe`` runs after every
    solver step: a button whose force stays above its threshold fires once per
    repeat period, and every firing is appended to an ordered event log.

    A thread is a helical ridge on a free body, AutoBio's ``mjlab.sdf.thread``
    signed distance field. ``edit_spec`` adds it as an SDF geom carried by a
    plugin MuJoCo ships, and ``attach`` replaces the carrier's parameters and
    bounds with the thread's; MuJoCo-Warp evaluates the distance through its
    user SDF hook. Contact geoms are primitives that collide only through
    explicit pairs, and ``pairs`` are those pairs: between such geoms, threads
    and imported collision shapes, each with its own friction and softness.

    State stays in device arrays, so a captured step graph replays it unchanged.
    """

    EVENT_CAPACITY = 4096
    THREAD_CARRIER = "mujoco.sdf.torus"

    def __init__(self, specs, pairs=None):
        self.specs = deepcopy(specs)
        self.pairs = deepcopy(pairs or {})
        self.detent_keys, self.lock_keys, self.button_keys = [], [], []
        self.pair_geoms = {}

    def validate(self, model, options):
        if (self.specs or self.pairs) and model.world_count > 1 and options.get("separate_worlds") is False:
            raise ValueError("Batched mechanisms require separate_worlds=True")
        if any(spec.get("buttons") for spec in self.specs.values()) and options.get("disable_sensors", False):
            raise ValueError("Buttons require MuJoCo sensors")
        if any(spec.get("threads") for spec in self.specs.values()):
            if options.get("integrator") not in ("euler", "implicitfast", 0, 3):
                raise ValueError("Thread collisions require the Euler or implicitfast integrator")
        for spec in self.specs.values():
            for button in spec.get("buttons", []):
                repeat = float(button["repeat_s"])
                if not math.isfinite(repeat) or repeat < 0:
                    raise ValueError("Button repeat_s must be finite and nonnegative")
            for thread in spec.get("threads", []):
                if any(not math.isfinite(float(thread[key])) or float(thread[key]) <= 0
                       for key in ("pitch", "radius", "gauge")):
                    raise ValueError("Thread pitch, radius and gauge must be finite and positive")
                if not all(math.isfinite(float(thread[key])) for key in ("low", "high")) or thread["high"] <= thread["low"]:
                    raise ValueError("Thread bounds must be finite with high > low")

    @staticmethod
    def _joint(model, spec, name):
        prefix = spec["prim_path"].rstrip("/") + "/"
        matches = [i for i, label in enumerate(model.joint_label)
                   if str(label).startswith(prefix) and str(label).rsplit("/", 1)[-1] == name]
        if len(matches) != 1:
            raise ValueError(f"Mechanism joint {name!r} resolves to {len(matches)} joints under {spec['prim_path']}")
        return matches[0]

    @staticmethod
    def _equality_name(spec, lock):
        return f"{spec['prim_path']}:{lock['equality']}"

    @staticmethod
    def _button_name(spec, button):
        return f"{spec['prim_path']}:{button['name']}"

    _geom_name = _button_name

    @staticmethod
    def _body_name(model, spec):
        """MuJoCo name of the one rigid body an owner was imported as."""
        root = spec["prim_path"].rstrip("/")
        matches = [str(label) for label in model.body_label if str(label) == root or str(label).startswith(root + "/")]
        if len(matches) != 1:
            raise ValueError(f"Threads and contact geoms need one rigid body under {root}, found {len(matches)}")
        # Newton names a MuJoCo body after its label with "/" replaced.
        return matches[0].replace("/", "_")

    def _pair_geom_name(self, model, reference):
        """MuJoCo geom name of a pair member: a geom this class added, or an imported collision shape."""
        if "actor" in reference:
            owners = [spec for spec in self.specs.values() if spec["prim_path"] == reference["actor"]]
            names = {record["name"] for owner in owners for kind in ("threads", "contact_geoms")
                     for record in owner.get(kind, [])}
            if reference["geom"] not in names:
                raise ValueError(f"Actor {reference['actor']!r} has no thread or contact geom {reference['geom']!r}")
            return f"{reference['actor']}:{reference['geom']}"
        labels = [str(label) for label in model.shape_label]
        if labels.count(reference["path"]) != 1:
            raise ValueError(f"Contact pair shape is not one imported collision shape: {reference['path']}")
        # Newton names a MuJoCo geom after its shape label and index.
        return f"{reference['path']}_{labels.index(reference['path'])}"

    def edit_spec(self, mujoco, spec, model):
        """Add locks as inactive single-joint equalities, buttons as touch-sensed sites, threads and pairs."""
        self._add_threads_and_pairs(mujoco, spec, model)
        for articulation in self.specs.values():
            for button in articulation.get("buttons", []):
                # RoboEvolve keeps fixed rigid actors as kinematic bodies. A touch
                # site must belong to the body owning the contacted colliders.
                root = articulation['prim_path'].rstrip('/')
                bodies = [str(label) for label in model.body_label
                          if str(label) == root or str(label).startswith(root+'/')]
                if link := button.get("link"):
                    bodies = [path for path in bodies if path.rsplit("/", 1)[-1] == link]
                    if len(bodies) != 1:
                        raise ValueError(f"Button link {link!r} resolves to {len(bodies)} bodies under {root}")
                owner = spec.body(bodies[0].replace('/', '_')) if len(bodies) == 1 else None
                if link and owner is None:
                    raise ValueError(f"Button link {link!r} is missing from the MuJoCo model")
                pose = np.asarray(button["matrix"], dtype=float)
                if owner is None:
                    owner = spec.worldbody
                    pose = np.asarray(articulation["world_matrix"], dtype=float) @ pose
                quaternion = np.zeros(4)
                mujoco.mju_mat2Quat(quaternion, np.ascontiguousarray(pose[:3, :3]).ravel())
                name = self._button_name(articulation, button)
                owner.add_site(name=name, pos=pose[:3, 3], quat=quaternion,
                                        type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[float(button["radius"])] * 3)
                sensor = spec.add_sensor()
                sensor.name, sensor.type = name, mujoco.mjtSensor.mjSENS_TOUCH
                sensor.objtype, sensor.objname = mujoco.mjtObj.mjOBJ_SITE, name
            for lock in articulation.get("locks", []):
                # Newton names a MuJoCo joint after its label with "/" replaced.
                joint = str(model.joint_label[self._joint(model, articulation, lock["joint"])]).replace("/", "_")
                if spec.joint(joint) is None:
                    raise ValueError(f"Lock joint {joint!r} is missing from the MuJoCo model")
                equality = spec.add_equality()
                equality.name = self._equality_name(articulation, lock)
                equality.type = mujoco.mjtEq.mjEQ_JOINT
                equality.objtype = mujoco.mjtObj.mjOBJ_JOINT
                equality.name1 = joint
                equality.active = False
                equality.data[0:5] = lock["polycoef"]
                equality.solref = lock["solref"]
                equality.solimp = lock["solimp"]

    def _add_threads_and_pairs(self, mujoco, spec, model):
        carrier_active = False
        for articulation in self.specs.values():
            threads, contact_geoms = articulation.get("threads", []), articulation.get("contact_geoms", [])
            if not (threads or contact_geoms):
                continue
            body = spec.body(self._body_name(model, articulation))
            if body is None:
                raise ValueError(f"The rigid body of {articulation['prim_path']} is missing from the MuJoCo model")
            for thread in threads:
                if not carrier_active:
                    # Any SDF plugin of the SDK's MuJoCo can carry the geom; its own shape is never evaluated
                    # on the device, where the user SDF hook computes the thread instead.
                    folder = Path(mujoco.__file__).resolve().parent / "plugin"
                    mujoco.mj_loadPluginLibrary(str(folder / "libsdf_plugin.so"))
                    spec.activate_plugin(self.THREAD_CARRIER)
                    carrier_active = True
                name = self._geom_name(articulation, thread)
                plugin = spec.add_plugin(name=name, plugin_name=self.THREAD_CARRIER, active=True)
                plugin.config = {"radius1": repr(float(thread["radius"])), "radius2": repr(float(thread["gauge"]))}
                mesh = spec.add_mesh(name=name)
                # The thread's mass is part of the owner's authored inertia.
                geom = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_SDF, meshname=name, density=0.0,
                                     pos=thread["position"], quat=thread["quaternion"], contype=0, conaffinity=0)
                for element in (mesh, geom):
                    element.plugin.name, element.plugin.plugin_name = name, self.THREAD_CARRIER
                    element.plugin.active = True
            for record in contact_geoms:
                kinds = {"cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "box": mujoco.mjtGeom.mjGEOM_BOX,
                         "sphere": mujoco.mjtGeom.mjGEOM_SPHERE, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}
                size = [*map(float, record["size"]), 0.0, 0.0, 0.0][:3]
                # Its mass, if any, is part of the owner's authored inertia as well.
                body.add_geom(name=self._geom_name(articulation, record), type=kinds[record["type"]], size=size,
                              pos=record["position"], quat=record["quaternion"], density=0.0, contype=0, conaffinity=0)
        self.pair_geoms = {}
        for key, pairs in self.pairs.items():
            self.pair_geoms[key] = []
            for pair in pairs:
                names = [self._pair_geom_name(model, pair[side]) for side in ("first", "second")]
                if any(spec.geom(name) is None for name in names):
                    raise ValueError(f"Contact pair geoms are missing from the MuJoCo model: {names}")
                spec.add_pair(geomname1=names[0], geomname2=names[1], condim=int(pair.get("condim", 3)),
                              friction=[float(value) for value in pair["friction"]],
                              solref=[float(value) for value in pair["solref"]],
                              solimp=[float(value) for value in pair["solimp"]],
                              margin=float(pair.get("margin", 0.0)), gap=float(pair.get("gap", 0.0)))
                self.pair_geoms[key].append(names)

    def _attach_threads_and_pairs(self, solver, mujoco, compiled):
        """Give each carrier geom the thread's parameters and bounds; resolve the pairs' geom ids."""
        import warp as wp

        m = solver.mjw_model
        threads = [(articulation, thread) for articulation in self.specs.values() for thread in articulation.get("threads", [])]
        if threads:
            names = {self._geom_name(owner, thread) for owner, thread in threads}
            for geom in range(compiled.ngeom):
                if compiled.geom_plugin[geom] >= 0 and compiled.geom(geom).name not in names:
                    raise ValueError("Thread collisions cannot be mixed with other custom SDF plugins")
            from .sdf import thread_runtime

            # Use an isolated collision module. Never replace the SDK's process-wide
            # hooks: ordinary MuJoCo and other SDF consumers keep their own functions.
            solver._mujoco_warp = thread_runtime(solver._mujoco_warp)
            attributes, slots = m.plugin_attr.numpy(), m.geom_plugin_index.numpy()
            bounds, radii = m.geom_aabb.numpy(), m.geom_rbound.numpy()
            for articulation, thread in threads:
                geom = mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_GEOM, self._geom_name(articulation, thread))
                if geom < 0 or compiled.geom_type[geom] != mujoco.mjtGeom.mjGEOM_SDF or slots[geom] < 0:
                    raise ValueError(f"Thread {thread['name']!r} was not compiled as a plugin SDF geom")
                pitch, radius, low, high, gauge = (float(thread[key]) for key in ("pitch", "radius", "low", "high", "gauge"))
                attributes[slots[geom]] = 0.0
                attributes[slots[geom], :5] = pitch, radius, low, high, gauge
                # The plugin's bounding box: the helix between its two ends, padded by twice the ridge radius.
                center = np.array([0.0, 0.0, pitch * (low + high) / 2.0])
                half = np.array([radius + 2.0 * gauge, radius + 2.0 * gauge, (high - low) * pitch / 2.0 + 2.0 * gauge])
                bounds[:, geom, 0], bounds[:, geom, 1] = center, half
                radii[:, geom] = np.linalg.norm(np.abs(center) + half)
            m.plugin_attr.assign(attributes)
            m.geom_aabb.assign(bounds)
            m.geom_rbound.assign(radii)
        self.thread_guide = None
        self.terminal_guard = None
        for owner in self.specs.values():
            rule = owner.get('terminal_separation')
            if rule is not None:
                from .terminal import ThreadSeparationGuard
                other = self.specs[rule['other']]
                if self.terminal_guard is not None or not math.isfinite(rule['distance']) or rule['distance'] <= 0:
                    raise ValueError('Expected a single positive finite terminal separation distance')
                bolt, nut = other['threads'][0], owner['threads'][0]
                tube, cap = self._geom_name(other, bolt), self._geom_name(owner, nut)
                self.terminal_guard = ThreadSeparationGuard(solver, cap, tube, rule['distance'])
                if 'sleeve_travel' in rule:
                    from .thread import ThreadGuide
                    self.thread_guide = ThreadGuide(solver, tube, cap, bolt, nut, rule['sleeve_travel'])
        self.pair_ids = {
            key: np.array([[mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_GEOM, name) for name in names]
                           for names in pairs], dtype=np.int64).reshape(-1, 2)
            for key, pairs in self.pair_geoms.items()}
        if any((ids < 0).any() for ids in self.pair_ids.values()):
            raise ValueError("A contact pair geom was not compiled")
        self.contact = solver.mjw_data.contact
        self.contact_count, self.contact_capacity = solver.mjw_data.nacon, int(solver.mjw_data.naconmax)

    def attach(self, solver, model):
        """Map the compiled template's joints onto every independent Newton world."""
        import warp as wp
        self.nworld = solver.mjw_data.nworld
        if (self.specs or self.pairs) and model.world_count > 1 and self.nworld != model.world_count:
            raise ValueError("Mechanisms require one MuJoCo world per Newton world")
        mujoco, _ = type(solver).import_mujoco()
        compiled = solver.mj_model
        self._attach_threads_and_pairs(solver, mujoco, compiled)
        q_start, qd_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        to_newton = solver.mjc_jnt_to_newton_jnt.numpy()

        def column(spec, joint):
            index = self._joint(model, spec, joint)
            matches = np.flatnonzero(to_newton[0] == index)
            if len(matches) != 1 or (to_newton[:, matches[0]] < 0).any():
                raise ValueError(f"Mechanism joint must map from the template to every world: {joint}")
            return int(matches[0])

        detents, locks, buttons = [], [], []
        detent_q, detent_dof, lid_q, release_q = [], [], [], []
        self.detent_keys, self.lock_keys, self.button_keys = [], [], []
        site_positions = solver.mjw_model.site_pos.numpy()
        site_positions = np.broadcast_to(site_positions, (self.nworld, *site_positions.shape[1:])).copy()
        site_changed = False
        for name, spec in self.specs.items():
            for button in spec.get("buttons", []):
                row = mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_SENSOR, self._button_name(spec, button))
                if row < 0 or compiled.sensor_type[row] != mujoco.mjtSensor.mjSENS_TOUCH:
                    raise ValueError(f"Button {button['name']!r} was not compiled as a touch sensor")
                site = compiled.sensor_objid[row]
                if self.nworld > 1 and compiled.site_bodyid[site] == 0:
                    matrices = spec.get('world_matrices', [])
                    if len(matrices) != self.nworld:
                        raise ValueError('World-body buttons require one world_matrix per native world')
                    for world, matrix in enumerate(matrices):
                        site_positions[world, site] = (np.asarray(matrix) @ np.asarray(button['matrix']))[:3, 3]
                    site_changed = True
                # Preserve the source plugin's strict elapsed > repeat period rule.
                elapsed, steps = 0.0, 0
                while not elapsed > float(button["repeat_s"]):
                    elapsed += float(compiled.opt.timestep)
                    steps += 1
                buttons.append((int(compiled.sensor_adr[row]), float(button["threshold"]), steps,
                                int(site) if button.get("link") else -1,
                                int(compiled.site_bodyid[site]), float(button["radius"])))
                self.button_keys.append((name, button["name"]))
            notches = {}
            for detent in spec.get("detents", []):
                col = column(spec, detent['joint'])
                low, high, steps = float(detent["lower"]), float(detent["upper"]), int(detent["steps"])
                stiffness = float(detent["stiffness"])
                if steps < 2 or high <= low or not math.isclose(compiled.jnt_stiffness[col], stiffness, rel_tol=1e-5):
                    raise ValueError(f"Detent {detent['joint']!r} does not match the simulated joint spring/range")
                address = compiled.jnt_qposadr[col]
                spring_reference = float(compiled.qpos_spring[address]-compiled.qpos0[address])
                coordinates = q_start[to_newton[:, col]]
                notches[detent["joint"]] = (coordinates, low, (high-low)/(steps-1), steps-1)
                detent_q.append(coordinates)
                detent_dof.append(qd_start[to_newton[:, col]])
                detents.append((low, (high-low)/(steps-1), steps-1, stiffness, spring_reference))
                self.detent_keys.append((name, detent["joint"]))
            for lock in spec.get("locks", []):
                row = mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_EQUALITY, self._equality_name(spec, lock))
                col = column(spec, lock['joint'])
                closed = float(lock["closed_position"])
                if (row < 0 or compiled.eq_type[row] != mujoco.mjtEq.mjEQ_JOINT or compiled.eq_obj1id[row] != col
                        or compiled.eq_obj2id[row] != -1 or not math.isclose(compiled.eq_data[row, 0], closed, abs_tol=1e-6)):
                    raise ValueError(f"Lock {lock['equality']!r} was not compiled as a single-joint equality")
                lid_q.append(q_start[to_newton[:, col]])
                release = lock.get("release")
                if release is None:
                    coordinates, low, stride, last, target = np.full(self.nworld, -1), 0., 1., 0., -1.
                else:
                    coordinates, low, stride, last = notches[release['detent']]
                    target = float(release['position'])
                release_q.append(coordinates)
                locks.append((closed, 1. if lock['closed'] == 'lower' else -1., float(lock['tolerance']),
                              low, stride, last, target, row))
                self.lock_keys.append((name, lock["equality"]))

        device = self.device = model.device
        def columns(rows, types):
            return [wp.array([row[i] for row in rows], dtype=dtype, device=device) for i, dtype in enumerate(types)]
        def indices(rows):
            return wp.array(np.asarray(rows, dtype=np.int32).reshape(-1, self.nworld).T.copy(), dtype=int, device=device)
        def zeros(width, dtype=int):
            return wp.zeros((self.nworld, width), dtype=dtype, device=device)

        self.detents = [indices(detent_q), indices(detent_dof), *columns(detents, (float,)*5)]
        self.detent_position = zeros(len(detents))
        params = columns(locks, (float,)*7+(int,))
        self.locks = [indices(lid_q), *params[:3], indices(release_q), *params[3:]]
        self.lock_blocked, self.lock_engaged = zeros(len(locks)), zeros(len(locks))
        self.equality_active = solver.mjw_data.eq_active
        self.buttons = columns(buttons, (int, float, int, int, int, float))
        self.button_held, self.button_force = zeros(len(buttons)), zeros(len(buttons), float)
        self.button_events = zeros(self.EVENT_CAPACITY if buttons else 0)
        self.button_totals = zeros(len(buttons))
        self.button_event_count = wp.zeros(self.nworld, dtype=int, device=device)
        self.reset_revision = wp.zeros(self.nworld, dtype=int, device=device)
        self.contact_valid = wp.zeros(self.nworld, dtype=wp.bool, device=device)
        data = solver.mjw_data
        self.sensor_data = data.sensordata
        self.button_inputs = (
            self.sensor_data, data.site_xpos, self.contact_count, self.contact.worldid,
            self.contact.geom, self.contact.pos, self.contact.efc_address, self.contact.dim,
            solver.mjw_model.geom_bodyid, data.efc.force,
            compiled.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL,
        )
        self._pair_arrays = {key: wp.array(ids.astype(np.int32), dtype=wp.vec2i, device=device)
                             for key, ids in self.pair_ids.items()}
        self._pair_counts = {key: zeros(len(ids)) for key, ids in self.pair_ids.items()}
        if site_changed:
            solver.mjw_model.site_pos = wp.array(site_positions, dtype=wp.vec3, device=device)

    def reset(self, world_mask=None):
        """Reset selected rows in place; unselected histories and graph addresses stay intact."""
        import warp as wp
        from .kernels import _get_reset_kernel

        wp.launch(_get_reset_kernel(), dim=self.nworld, device=self.device, inputs=[world_mask, self.locks[-1]],
                  outputs=[self.detent_position, self.lock_blocked, self.lock_engaged, self.equality_active,
                           self.button_held, self.button_force, self.button_events, self.button_event_count,
                           self.button_totals, self.reset_revision, self.contact_valid])

    def observe(self):
        """Read all worlds' sensors after a step, also when replayed in a CUDA graph."""
        import warp as wp
        self.contact_valid.fill_(True)
        if self.button_keys:
            wp.launch(_get_mechanism_kernels()[2], dim=self.nworld, device=self.device,
                      inputs=[*self.buttons, *self.button_inputs],
                      outputs=[self.button_held, self.button_force, self.button_events, self.button_event_count,
                               self.button_totals])

    def apply(self, state, control):
        if not (self.detent_keys or self.lock_keys):
            return
        import warp as wp
        detent_forces, lid_locks, _ = _get_mechanism_kernels()
        if self.detent_keys:
            wp.launch(detent_forces, dim=(self.nworld, len(self.detent_keys)), device=self.device,
                      inputs=[*self.detents, state.joint_q], outputs=[control.joint_f, self.detent_position])
        if self.lock_keys:
            wp.launch(lid_locks, dim=(self.nworld, len(self.lock_keys)), device=self.device,
                      inputs=[*self.locks, state.joint_q],
                      outputs=[self.lock_blocked, self.lock_engaged, self.equality_active])

    def contact_counts(self, key):
        """Device tensor [world, pair], with world IDs included in contact matching."""
        import torch
        import warp as wp
        from .kernels import _get_contact_count_kernel

        torch._assert_async((wp.to_torch(self.contact_count) <= self.contact_capacity).all(),
                            'MuJoCo contact capacity overflow')
        output = self._pair_counts[key]
        output.zero_()
        wp.launch(_get_contact_count_kernel(), dim=self.contact_capacity, device=self.device,
                  inputs=[self.contact_count, self.contact.worldid, self.contact.geom,
                          self._pair_arrays[key], self.contact_valid], outputs=[output])
        return wp.to_torch(output)

    def tensors(self, name):
        """Borrow env-first device arrays for the common sensor output contract."""
        import torch
        import warp as wp
        if name not in self.specs:
            raise KeyError(f'No initialized mechanisms for actor {name!r}')
        torch._assert_async((wp.to_torch(self.button_event_count) <= self.EVENT_CAPACITY).all(),
                            'Button event log overflow')
        detents = [i for i, (owner, _) in enumerate(self.detent_keys) if owner == name]
        locks = [i for i, (owner, _) in enumerate(self.lock_keys) if owner == name]
        buttons = [i for i, (owner, _) in enumerate(self.button_keys) if owner == name]
        return {'detents': wp.to_torch(self.detent_position)[:, detents],
                'locks': torch.stack((wp.to_torch(self.lock_engaged)[:, locks],
                                      wp.to_torch(self.lock_blocked)[:, locks]), dim=-1).flatten(1),
                'button_force': wp.to_torch(self.button_force)[:, buttons],
                'button_events': wp.to_torch(self.button_totals)[:, buttons]}

    def pair_contacts(self, key, *, env_id=0):
        """Host diagnostic for one env; observations use contact_counts()."""
        from roboevolve.utils.indexing import select_env_ids
        env_id, = select_env_ids((env_id,), self.nworld)
        return self.contact_counts(key)[env_id].tolist()

    def state(self, name, *, env_id=0):
        """Host diagnostic of one world, preserving the original single-env API."""
        import warp as wp
        from roboevolve.utils.indexing import select_env_ids
        env_id, = select_env_ids((env_id,), self.nworld)
        values = {key: value[env_id].tolist() for key, value in self.tensors(name).items()}
        count = int(wp.to_torch(self.button_event_count)[env_id])
        events = wp.to_torch(self.button_events)[env_id, :count].tolist()
        return {
            'detents': dict(zip((joint for owner, joint in self.detent_keys if owner == name), values['detents'])),
            'locks': {joint: {'engaged': bool(values['locks'][2*i]), 'blocked': bool(values['locks'][2*i+1])}
                      for i, joint in enumerate(joint for owner, joint in self.lock_keys if owner == name)},
            'buttons': {
                'force': dict(zip((button for owner, button in self.button_keys if owner == name), values['button_force'])),
                'events': [self.button_keys[i][1] for i in events if self.button_keys[i][0] == name],
            },
        }
