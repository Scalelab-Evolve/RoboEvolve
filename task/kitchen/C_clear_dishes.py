"""Clear a random set of dishes from the sink and nearby countertop."""

import math
from dataclasses import dataclass
from functools import cached_property, partial

import numpy as np
import torch

from plugin.check import FINISH, CheckNode
from plugin.randomizer import Layout
from roboevolve.engine.physics.particles.mpm import WATER_PARTICLE_ML, WATER_SPACING
from roboevolve.scene.actor import configure_body
from roboevolve.utils.pose import Pose
from task.registry import task

from .base_kitchen_task import BaseKitchenTask
from .common import ASSETS, DEFAULT_LIQUID_SOLVER, KitchenCheck, hold_steps, optional_field

VESSEL_RIM = {"plate": (0., .025, .095), "ceramic_bowl": (0., .049, .059), "mug": (.01568, .077, .036)}


WATER_REMAINING_ML = 0.1715
WATER_REMAINING_LIMIT = math.floor(WATER_REMAINING_ML / WATER_PARTICLE_ML)
WATER_SPILL_TOLERANCE_ML = 5.0
FINISH_WITH_SPILL = "finish_with_spill"
WATER_KEY = "actor/dish_water/particles/env"
VESSEL_SHELLS = ASSETS / "rigid/kitchen/dishes/liquid_shells.usda"
# Include the room floor so droplets missing the counter cannot free-fall out of the scene.
SINK_COLLIDERS = ("P_70787df846a009f6", "P_b64a1bcadcefedf3", "P_62f4450dde957457", "P_1348d5f4ec7c89f7")
VESSEL_CAPACITY = {
    kind: math.floor(volume / WATER_PARTICLE_ML)
    for kind, volume in {"plate": 5.0, "ceramic_bowl": 12.0, "mug": 12.0}.items()
}


def water_fill(kind, source, device):
    from roboevolve.engine.physics.particles.mpm import sample_particle_fill

    return sample_particle_fill(
        source,
        VESSEL_CAPACITY[kind],
        device,
        VESSEL_RIM[kind][1],
        horizontal_radius=0.04 if kind == "plate" else None,
    )


@dataclass(frozen=True)
class WaterCounts:
    vessel: int
    basin: int
    outside: int
    nonfinite: int
    other_sources_in_vessel: int = 0

    def poured(self):
        return self.nonfinite == 0 and self.vessel + self.other_sources_in_vessel <= WATER_REMAINING_LIMIT


@dataclass
class DishHistory:
    phase: str = "pick"
    rest_since: int | None = None
    rest_pose: torch.Tensor | None = None
    last_step: int | None = None


@task("kitchen.C_clear_dishes", category="kitchen")
class ClearKitchenDishes(BaseKitchenTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    review_view = ((-0.99, 2.54, 2.07), (-1.44, 3.65, 0.74))
    instruction_text = (
        "Drain each dish from the sink or nearby countertop over the sink until no more than "
        "about 0.17 mL remains in each. Spill no more than 5 mL in total outside the sink. "
        "Release all dishes on the built-in draining area beside the sink and leave them steady "
        "for half a second or 20 observation updates, whichever comes first."
    )
    room_asset = ASSETS / "articulation/kitchen/sink_room/object.usda"
    base_jitter = (0.14, 0.08)
    robot_pose = (-1.13, 3.025, 0.015, 0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
    counter_top = 0.79705
    sink_floor = 0.637
    sink_footprint = ((-1.608, 3.592), (-1.016, 4.025))
    cabinet_floor = 0.101
    reserve_slots = ((-2.02, 3.78), (-1.52, 3.78), (-1.08, 3.78))
    counter_bounds = ((-2.275, 3.440), (-0.025, 3.980))
    basin_bounds = ((-1.570, 3.610), (-1.290, 3.950))
    counter_obstacles = {
        "sink_cutout": ((-1.612, 3.588), (-1.010, 3.980)),
        "plate_rack": ((-0.681, 3.678), (-0.223, 4.079)),
    }
    plate_pick_y = 3.75
    placement_clearance = 0.012
    # Colliders of the built-in drain area, underneath the right side of the sink rim.
    drain_surfaces = (
        "E_Circle001_151/P_ad9dbed95a89ff6",
        "E_Pooldrainrack_152/P_71252bf5f151c9ff",
        "E_Pooldrainrack_152/P_577ae98967d9c7ff",
    )
    prototypes = {
        "plate": "003_plate/0",
        "ceramic_bowl": "002_bowl/0",
        "mug": str(ASSETS / "rigid/kitchen/mug_side_070/object.usda"),
    }
    kinds = {name + suffix: name for name in prototypes for suffix in ("", "_2")}
    dishes = tuple(kinds)
    pad_paths = tuple(
        f"robot/Embodies/aloha_agilex/Links/{arm}_link{i}" for arm in ("fl", "fr") for i in (7, 8)
    )

    def __init__(self, *, include_water=True, liquid_solver=DEFAULT_LIQUID_SOLVER, **options):
        super().__init__(**options)
        self.include_water = include_water
        self.liquid_solver = liquid_solver
        self.liquid = None
        if include_water:
            self.cfg.observation_keys += (WATER_KEY,)
        self.assets = {name: self.prototypes[kind] for name, kind in self.kinds.items()}
        self.episodes = {}
        self.starts = {}
        self.history = {}
        self.spilled_particles = {}
        self._reshuffling = set()

    def configure_world(self, cfg):
        super().configure_world(cfg)
        if self.include_water and cfg.render.get("backend", "isaac_rtx") == "isaac_rtx":
            cfg.render["enable_translucency"] = True

    def bind_observations(self, session, world):
        self.physics_dt = float(world.cfg.sim.dt)
        self.control_dt = self.physics_dt * world.cfg.decimation
        if self.include_water:
            from pxr import Usd

            from roboevolve.engine.physics.particles.mpm import MeshSource
            from roboevolve.scene.actor.actors.mpm_fluid import attach_mpm_liquid

            shell_stage = Usd.Stage.Open(str(VESSEL_SHELLS))
            self.cavity_profiles = {
                kind: tuple(
                    map(
                        tuple,
                        shell_stage.GetPrimAtPath(f"/Shells/{kind}").GetCustomDataByKey(
                            "innerProfileZRadiusM"
                        ),
                    )
                )
                for kind in self.prototypes
            }
            shells = {kind: MeshSource(VESSEL_SHELLS, (kind,)) for kind in self.prototypes}
            samples = {kind: water_fill(kind, source, str(world.device)) for kind, source in shells.items()}
            self.liquid = attach_mpm_liquid(
                world,
                name="dish_water",
                solver=self.liquid_solver,
                vessel_meshes={name: shells[kind] for name, kind in self.kinds.items()},
                fills={name: samples[kind] for name, kind in self.kinds.items()},
                fill_counts=self.fill_counts(range(world.cfg.scene.num_envs)),
                fixed_meshes=(MeshSource(self.room_asset, SINK_COLLIDERS),),
                particle_color=(0.40, 0.68, 0.80),
                isolate_fills=True,
                # MPM needs additional shell projection and a linear grid basis on shallow plates.
                project_contacts=self.liquid_solver == "newton_implicit_mpm",
                linear_contact_fills=tuple(
                    name for name, kind in self.kinds.items()
                    if self.liquid_solver == "newton_implicit_mpm" and kind == "plate"
                ),
            )
            self.configure_loaded_motion(world.robot_manager.get("robot").chassis_controller)
        super().bind_observations(session, world)

    def configure_loaded_motion(self, chassis):
        # The wheel contact resists very low yaw commands. Slow the
        # acceleration under load without scaling the steering rate by
        # the arm's time stretch (which would stall a differential turn).
        self.loaded_linear = 0.85 * chassis.max_linear
        self.loaded_angular = 0.75 * chassis.max_angular
        self.loaded_min_angular = min(self.loaded_angular, 2 * chassis.min_angular)
        self.loaded_acceleration = 0.5 * np.array([chassis.linear_acceleration, chassis.angular_acceleration])

    def layout(self, env, episode):
        return self.episode_at(env, episode)[0]

    def resample_episode(self, rng, layout):
        self.sample_base(rng, layout)
        selected = rng.sample(self.dishes, rng.choice((3, 4)))
        reserves = (name for name in self.dishes if name not in selected)
        poses = {}
        for name, (x, y) in zip(reserves, self.reserve_slots):
            z = self.cabinet_floor + 0.002 - float(self.info[name].bbox[0, 2])
            poses[name] = [x, y, z, 0.0, 0.0, 0.0, 1.0]
        for surface, names, z, bounds in (
            ("basin", selected[:1], self.sink_floor, self.basin_bounds),
            ("counter", selected[1:], self.counter_top, self.counter_bounds),
        ):
            plane = Layout(
                plane_poses=(0.0, 0.0, z, 0.0, 0.0, 0.0, 1.0),
                bounds=bounds,
                seed=rng.getrandbits(63),
                device="cpu",
            )
            if surface == "counter":
                for obstacle, ((x0, y0), (x1, y1)) in self.counter_obstacles.items():
                    plane.add_prohibit_area(obstacle, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
            for name in sorted(names, key=lambda name: self.kinds[name] != "plate"):
                yaw = 0.14 if self.kinds[name] == "plate" else (0.32 if surface == "basin" else 0.45)
                box = self.info[name].bbox
                extent = box[:, :2].abs().amax(0) + self.placement_clearance
                # Bound the center's proposal on both sides for the full yaw range.
                extent = extent + math.sin(yaw) * extent.flip(0)
                low, high = torch.as_tensor(bounds, dtype=box.dtype)
                low, high = low + extent, high - extent
                if surface == "counter" and self.kinds[name] == "plate":
                    # Keep a flat plate's near rim accessible from the aisle.
                    high[1].clamp_(max=self.plate_pick_y)
                plane.add_asset(
                    name,
                    box,
                    clearance=self.placement_clearance,
                    yaw_range=(-yaw, yaw),
                    z_offset=0.002,
                    position_range=torch.stack((low, high)),
                )
            poses.update(
                {name: pose[0].tolist() for name, pose in plane.randomize(max_attempts=256).poses.items()}
            )
        counts = {
            name: math.ceil(rng.uniform(0.18, 1.0) * VESSEL_CAPACITY[kind])
            if self.include_water and name in selected
            else 0
            for name, kind in self.kinds.items()
        }
        return poses, counts

    def active_dishes(self, env, layouts=None):
        layouts = self.starts if layouts is None else layouts
        return tuple(name for name in self.dishes if layouts[env][name][2] >= self.sink_floor)

    def fill_counts(self, envs):
        rows = [
            self.episode_at(env, 0 if hasattr(self, "episode_randomizer") else self.episodes.get(env, 0))[1]
            for env in envs
        ]
        return {name: [row[name] for row in rows] for name in self.dishes}

    def architecture(self):
        super().architecture()
        self.info = {
            name: self.asset_resources.describe_actor("rigid", path) for name, path in self.assets.items()
        }

    def build_station(self):
        for env in range(self.cfg.scene.num_envs):
            self.starts[env] = self.layout(env, 0)
        for name, path in self.assets.items():
            info = self.info[name]
            self.create_actor(
                name=name,
                type="rigid",
                res_path=path,
                configure_prim=configure_body,
                pose=[row[name] for row in self.starts.values()],
            )
            body = name + info.body_path()
            self.contact_sensor(f"{name}_pads", body, self.pad_paths)
            self.drain_sensor(name, body)

    def drain_sensor(self, dish, body):
        from isaaclab.sensors import ContactSensorCfg

        from roboevolve.scene.sensor import SensorCfg

        name = f"{dish}_support"
        fields = ("contact_pos_w", "normal_force_matrix_w")
        self.cfg.observation_keys += tuple(f"sensor/{name}/{field}" for field in fields)
        root = "{ENV_REGEX_NS}/room/Scene/model_LargeCabinet/body/E_body_146/"
        targets = [root + path for path in self.drain_surfaces]
        targets.extend(
            "{ENV_REGEX_NS}/" + other + self.info[other].body_path() for other in self.dishes if other != dish
        )
        self.create_sensor(
            SensorCfg(
                name=name,
                prim_path=body,
                native_cfg=ContactSensorCfg(
                    prim_path=body,
                    track_contact_points=True,
                    filter_prim_paths_expr=targets,
                    max_contact_data_count_per_prim=1024,
                ),
                metadata={"observation_fields": fields},
            )
        )

    def clear_history(self, session):
        for env in session.env_ids:
            self.spilled_particles.pop((session.world_id, env), None)
            for dish in self.dishes:
                self.history.pop((session.world_id, env, dish), None)

    def place_station(self, session, rows):
        self._reshuffling.update(rows)
        try:
            self.place_rows(session, (row[0] for row in rows.values()))
            if self.include_water:
                self.liquid.reset_fills(
                    session.env_ids, {name: [row[1][name] for row in rows.values()] for name in self.dishes}
                )
            self.starts.update({env: row[0] for env, row in rows.items()})
        finally:
            self._reshuffling.difference_update(rows)

    @staticmethod
    def contacts(obs, name, group):
        if group == "pads":
            values = optional_field(obs, f"sensor/{name}_{group}/contact_pos_w")
            if values is None:
                return obs.read(f"actor/{name}/pose").new_zeros((len(obs.env_ids), 4), dtype=torch.bool)
        else:
            values = obs.read(f"sensor/{name}_{group}/contact_pos_w")
        return values.isfinite().all(-1).any(dim=1)

    def drain_storage(self, obs):
        """Follow upward support through resting dishes to the sink's built-in colliders."""
        states, neighbors = {}, {}
        native = len(self.drain_surfaces)
        for name in self.dishes:
            x, y, z = obs.read(f"actor/{name}/pose")[:, :3].unbind(dim=-1)
            inside = (
                (x > -1.241)
                & (x < -1.042)
                & (y > 3.590)
                & (y < 3.974)
                & (z > 0.695)
                & (z < 0.94)
                & ~self.contacts(obs, name, "pads").any(dim=1)
            )
            contact = self.contacts(obs, name, "support")
            forces = obs.read(f"sensor/{name}_support/normal_force_matrix_w").sum(dim=1)
            # First column is the total native reaction, followed by the reactions from other dishes.
            forces = torch.cat((forces[:, :native].sum(dim=1, keepdim=True), forces[:, native:]), dim=1)
            touching = torch.cat((contact[:, :native].any(dim=1, keepdim=True), contact[:, native:]), dim=1)
            loaded = (forces[..., 2] > 0.10) & (forces[..., 2] > 0.5 * forces.norm(dim=-1))
            support = torch.stack((touching, touching & loaded), dim=-1) & inside[:, None, None]
            states[name], neighbors[name] = support[:, 0], support[:, 1:]
        for _ in range(3):
            states = {
                name: states[name]
                | (
                    neighbors[name]
                    & torch.stack([states[other] for other in self.dishes if other != name], dim=1)
                ).any(dim=1)
                for name in self.dishes
            }
        return states

    def inside_vessel(self, name, particles, pose):
        local = (particles - pose.p[:, None]) @ pose.R
        kind = self.kinds[name]
        local[..., 1] -= VESSEL_RIM[kind][0]
        profile = local.new_tensor(self.cavity_profiles[kind])
        heights, radii = profile[:, 0].contiguous(), profile[:, 1]
        z = local[..., 2].contiguous()
        hi = torch.searchsorted(heights, z).clamp(1, len(profile) - 1)
        lo = hi - 1
        fraction = ((z - heights[lo]) / (heights[hi] - heights[lo])).clamp(0.0, 1.0)
        radius = torch.lerp(radii[lo], radii[hi], fraction)
        margin = WATER_SPACING / 2
        return (
            (z >= heights[0] - margin)
            & (z <= heights[-1] + margin)
            & (local[..., :2].square().sum(-1) <= (radius + margin).square())
        )

    def water_counts(self, obs, poses=None, *, track_spill=False):
        particles = obs.read(WATER_KEY)
        capacities = [VESSEL_CAPACITY[kind] for kind in self.kinds.values()]
        if particles.shape[-2:] != (sum(capacities), 3):
            raise RuntimeError(f"C2 received an invalid water shape: {particles.shape}")
        system = self.liquid.system
        active = torch.cat(
            [
                torch.arange(capacity, device=particles.device)
                < system.initial_fill_counts(name, obs.env_ids)[:, None]
                for name, capacity in zip(self.dishes, capacities, strict=True)
            ],
            dim=1,
        )
        inside = {
            name: self.inside_vessel(
                name, particles, Pose(obs.read(f"actor/{name}/pose") if poses is None else poses[name])
            )
            & active
            for name in self.dishes
        }
        x, y, z = particles.unbind(dim=-1)
        (x0, y0), (x1, y1) = self.sink_footprint
        free = active & ~torch.stack(tuple(inside.values())).any(dim=0)
        basin = (
            free
            & (x >= x0)
            & (x <= x1)
            & (y >= y0)
            & (y <= y1)
            & (z >= self.sink_floor - 0.026)
            & (z <= self.counter_top)
        )
        finite = particles.isfinite().all(dim=-1)
        if track_spill:
            margin = 0.008
            beyond_rim = (x < x0 - margin) | (x > x1 + margin) | (y < y0 - margin) | (y > y1 + margin)
            # Start counting below the work surface, after any airborne travel above it.
            spilled = (
                free & finite & (z < self.counter_top + margin) & (beyond_rim | (z < self.sink_floor - 0.03))
            )
        rows = []
        start = 0
        for name, capacity in zip(self.dishes, capacities, strict=True):
            part = slice(start, start + capacity)
            start += capacity
            vessel = inside[name][:, part]
            received = basin[:, part] & active[:, part]
            valid = finite[:, part]
            if track_spill:
                # Water transferred to a different dish outside the sink is also a spill.
                received_by_other = active[:, part] & ~vessel & ~free[:, part]
                spilled[:, part] |= received_by_other & valid & beyond_rim[:, part]
            columns = torch.stack(
                (vessel, received, free[:, part] & valid & ~received, active[:, part] & ~valid), dim=-1
            )
            source_counts = columns.sum(dim=1)
            other_sources = inside[name].sum(dim=1, keepdim=True) - source_counts[:, :1]
            rows.append(torch.cat((source_counts, other_sources), dim=1))
        if track_spill:
            for row, env in enumerate(obs.env_ids):
                if env in self._reshuffling:
                    continue
                key = obs.metadata["world_id"], env
                if key in self.spilled_particles:
                    self.spilled_particles[key].logical_or_(spilled[row])
                else:
                    self.spilled_particles[key] = spilled[row].clone()
        values = torch.stack(rows).tolist()
        return {
            name: tuple(WaterCounts(*counts) for counts in dish_rows)
            for name, dish_rows in zip(self.dishes, values, strict=True)
        }

    def track_rest(self, record, step, stride, pose, supported):
        if not supported or record.last_step not in (None, step, step - stride):
            record.rest_since = None
            record.phase = "pick"
        record.last_step = step
        if not supported:
            return False
        anchor = record.rest_pose
        if (
            record.rest_since is None
            or (pose[:3] - anchor[:3]).norm() > 0.003
            or (pose[3:] * anchor[3:]).sum().abs() < 0.999
        ):
            record.rest_since = step
            record.rest_pose = pose.clone()
            record.phase = "pick"
        elif step - record.rest_since >= hold_steps(0.50, self.physics_dt, stride):
            record.phase = "done"
        return record.phase == "done"

    def dropped(self, obs):
        poses = {name: obs.read(f"actor/{name}/pose") for name in self.dishes}
        failures = self.liquid.system.failures if self.liquid is not None else {}
        return [
            env not in self._reshuffling
            and (
                env in failures or any(float(poses[name][row, 2]) < 0.53 for name in self.active_dishes(env))
            )
            for row, env in enumerate(obs.env_ids)
        ]

    def route(self, obs, *, minimum=-1):
        if all(env in self._reshuffling for env in obs.env_ids):
            return [
                f"stowed_0_of_{len(self.active_dishes(env))}" if minimum < 0 else None for env in obs.env_ids
            ]
        drain = self.drain_storage(obs)
        poses = {name: obs.read(f"actor/{name}/pose") for name in self.dishes}
        water = self.water_counts(obs, poses, track_spill=True) if self.include_water else {}
        results = []
        step, world = int(obs.metadata["physics_step"]), obs.metadata["world_id"]
        stride = max(1, round(obs.metadata["control_dt"] / self.physics_dt))
        for row, env in enumerate(obs.env_ids):
            dishes = self.active_dishes(env)
            if env in self._reshuffling:
                results.append(f"stowed_0_of_{len(dishes)}" if minimum < 0 else None)
                continue
            count = 0
            for name in dishes:
                pose = poses[name][row]
                counts = water[name][row] if name in water else None
                if (
                    not bool(pose.isfinite().all())
                    or pose[2] < 0.53
                    or (counts is not None and counts.nonfinite)
                ):
                    results.append(None)
                    break
                record = self.history.setdefault((world, env, name), DishHistory())
                stowed = bool(drain[name][row, 1]) and (counts is None or counts.poured())
                count += self.track_rest(record, step, stride, pose, stowed)
            else:
                if count == len(dishes):
                    spill = self.spilled_particles.get((world, env))
                    leaked = (
                        spill is not None and int(spill.sum()) * WATER_PARTICLE_ML > WATER_SPILL_TOLERANCE_ML
                    )
                    results.append(FINISH_WITH_SPILL if leaked else FINISH)
                else:
                    results.append(f"stowed_{count}_of_{len(dishes)}" if count > minimum else None)
        return results

    @cached_property
    def check(self):
        counts = (3, 4)
        stage_names = tuple(f"stowed_{i}_of_{total}" for total in counts for i in range(total))
        terminals = (FINISH, FINISH_WITH_SPILL)
        targets = (*stage_names, *terminals)
        process_nodes = [
            CheckNode(name="start", progress=0.0, score=0.0, transition=self.route, targets=targets)
        ]
        for total in counts:
            for i in range(total):
                higher = tuple(f"stowed_{n}_of_{total}" for n in range(i + 1, total))
                process_nodes.append(
                    CheckNode(
                        name=f"stowed_{i}_of_{total}",
                        progress=0.8 * i / total,
                        score=80.0 * i / total,
                        transition=partial(self.route, minimum=i),
                        targets=(*higher, *terminals),
                    )
                )
        return KitchenCheck(
            task=self,
            name=self.task_name,
            initial_state="start",
            dropped=self.dropped,
            process_nodes=(
                *process_nodes,
                CheckNode(name=FINISH, progress=1.0, score=100.0, success=True),
                CheckNode(name=FINISH_WITH_SPILL, progress=0.8, score=80.0, success=True),
            ),
        )
