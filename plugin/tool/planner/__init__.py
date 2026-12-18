"""Stateful planner backend and its registered tool methods."""


def register(manager, cfg=None, **options):
    from roboevolve.utils.config import plugin_config
    parsed = plugin_config(cfg, options)
    from .planner_manager import PlannerManager
    from .common.batching import PlannerBatchAdapter
    manager.load_modules("perception")
    manager.register(PlannerManager(manager.services, invoke=manager.invoke, cfg=parsed),
                     batch_adapter=PlannerBatchAdapter())


def __getattr__(name):
    if name == "PlannerManager":
        from .planner_manager import PlannerManager
        return PlannerManager
    raise AttributeError(name)


__all__ = ["PlannerManager"]
