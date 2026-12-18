"""Embodiment routing; all child processes belong to ServiceManager."""
from collections.abc import Mapping
from threading import RLock
from roboevolve.plugin.plugin_manager import BaseTool, ToolSpec
from plugin.common.batch import selected_env_ids
from plugin.tool.planner.curobo_planner.tool import CuroboPlannerTool


class PlannerManager(BaseTool):
    def __init__(self, services, *, cfg=None, invoke=None, options=None):
        super().__init__(ToolSpec("planner.plan", "Route planning by world and embodiment."))
        from plugin.tool.planner.common.collision import CollisionReader
        from plugin.tool.planner.navigation_planner import NavigationPlanner
        self.collision_reader = CollisionReader()
        self.navigation_planner = NavigationPlanner(collision_reader=self.collision_reader)
        self.services = services
        self._bindings = {}
        self._invoke_tool = invoke
        from roboevolve.utils.config import plugin_config, config_values
        self.cfg = plugin_config(cfg, options)
        self.options = config_values(self.cfg)
        self._lock = RLock()
        self._closed = False
        self._pool = None

    def start_pool(self, gpus, *, affinity='per_gpu', shared_gpu=None):
        """Expose driver-owned services to Runtime workers with explicit affinity."""
        from .pool import PlannerPool
        with self._lock:
            if self._closed or self._pool is not None:
                raise RuntimeError('Planner pool is closed or already started')
            self._pool = PlannerPool(self.services, gpus, affinity=affinity, shared_gpu=shared_gpu)
            return self._pool

    @classmethod
    def load(cls, plugins):
        plugins.load_modules("tool.planner")
        backend = plugins.get("planner.plan")
        if not isinstance(backend, cls):
            raise TypeError("planner.plan must be backed by PlannerManager")
        return backend

    def bind(self, world_id, robot_cfg, **kwargs):
        if not isinstance(robot_cfg, Mapping) and callable(getattr(robot_cfg, 'describe', None)):
            robot_cfg = robot_cfg.describe()
        name = robot_cfg["name"] if isinstance(robot_cfg, Mapping) else robot_cfg.name
        key = (world_id, name)
        with self._lock:
            if self._closed:
                raise RuntimeError("PlannerManager is closed")
            if key in self._bindings:
                raise ValueError(f"Planner already bound: {key}")
            kwargs = {**self.options, **kwargs}
            tool = CuroboPlannerTool
            if isinstance(robot_cfg, Mapping):
                groups = tuple(g for g in robot_cfg["control_groups"]
                               if g.get("planner") in ("curobo_planner", "pink_planner"))
                robot_cfg = {**robot_cfg, "control_groups": groups}
                if groups and all(g["planner"] == "pink_planner" for g in groups):
                    kwargs.setdefault("backend", "pink")
            if kwargs.get("backend") == "pink":
                from plugin.tool.planner.pink_planner.tool import PinkPlannerTool
                tool = PinkPlannerTool
                kwargs.pop("backend")
            self._bindings[key] = tool(robot_cfg, service_manager=self.services,
                                       collision_reader=self.collision_reader, **kwargs)

    def __call__(self, observation, args):
        return self.plan(observation, args)

    def preflight(self, world_id, robot_cfgs, dt, *, groups=None, collision_id=None):
        """Load each configured arm backend on this world worker's device."""
        for robot_cfg in robot_cfgs:
            descriptor = robot_cfg if isinstance(robot_cfg, Mapping) else robot_cfg.describe()
            if not any(group.get("planner") in ("curobo_planner", "pink_planner") for group in descriptor["control_groups"]):
                continue
            key = world_id, descriptor["name"]
            if key not in self._bindings:
                self.bind(world_id, descriptor)
            self._bindings[key].planner_manager.preflight(dt, groups=groups, collision_id=collision_id)

    def plan(self, observation, args):
        """Route a batch to navigation or the selected embodiment's arm planner."""
        with self._lock:
            if self._closed:
                raise RuntimeError("PlannerManager is closed")
        envs = selected_env_ids(args)
        if args.get('groups') in (('chassis',), ['chassis'], 'chassis'):
            return self.navigation_planner(observation, args)
        args = {"world": observation.metadata.get("world_id", "world"), **args}
        key = (args["world"], args.get("robot_name"))
        with self._lock:
            if self._closed:
                raise RuntimeError("PlannerManager is closed")
            if key[1] is None:
                matches = [k for k in self._bindings if k[0] == key[0]]
                if len(matches) != 1:
                    raise ValueError("robot_name is required for ambiguous planner routing")
                key = matches[0]
            if key not in self._bindings:
                if self._invoke_tool is None:
                    raise KeyError(f"No planner configured for {key}")
                descriptor = self._invoke_tool("perception.describe", {
                    "robot": key[1], "env_ids": envs,
                }, observation)
                if descriptor["world_id"] != key[0]:
                    raise ValueError("Planner world differs from its observation")
                self.bind(key[0], descriptor)
            binding = self._bindings[key]
        return binding.invoke(observation, args)

    def unbind(self, world_id):
        """Drop task routing and geometry without stopping shared planner services.

        ServiceManager owns the native processes; matching embodiment/group
        fingerprints can be registered again by a later Session.
        """
        with self._lock:
            keys = [key for key in self._bindings if key[0] == world_id]
            bindings = [self._bindings.pop(key) for key in keys]
        for binding in bindings:
            binding.close()
        self.collision_reader.clear()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            bindings = tuple(self._bindings.values())
            self._bindings.clear()
        errors = []
        for resource in (*bindings, self.navigation_planner, *((self._pool,) if self._pool is not None else ())):
            try:
                resource.close()
            except Exception as exc:
                errors.append(exc)
        self.collision_reader.clear()
        if errors:
            raise RuntimeError(f"PlannerManager close failed: {errors}") from errors[0]
