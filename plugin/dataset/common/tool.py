"""PluginManager-owned dataset collection and finalization."""
from plugin.common import BaseTool, ToolSpec, tool

from plugin.dataset.common.collection import DatasetCollection


class SaveDatasetTool(BaseTool):
    def __init__(self, config, *, available_keys):
        super().__init__(ToolSpec("datasets.save", category="datasets",
                                 description="Save configured fields from the shared Observation."))
        self.collection = DatasetCollection(config, available_keys=available_keys)

    def run(self, observation, *, world_ids=None, env_ids=None, metadata=None, force=False):
        if observation is None:
            raise ValueError("datasets.save requires an Observation")
        return self.collection.save(observation, world_ids=world_ids, env_ids=env_ids, metadata=metadata, force=force)

    def close(self):
        self.collection.close()


def register(manager, cfg=None, **options):
    from roboevolve.utils.config import plugin_config, config_values
    cfg = plugin_config(cfg, options)
    if set(cfg) != {"config", "available_keys"}:
        raise TypeError("Dataset registration requires config and available_keys")
    config, available_keys = config_values(cfg.config), config_values(cfg.available_keys)
    save = manager.create("datasets.save", SaveDatasetTool, config, available_keys=available_keys)

    @tool("datasets.finish", category="datasets", description="Drain writes and finish dataset exports.")
    def finish(observation, args):
        if args.keys() - {"outcomes"}:
            raise TypeError("datasets.finish accepts only episode outcomes")
        save.collection.close(outcomes=args.get("outcomes"))

    @tool("datasets.finish_episodes", category="datasets", description="Seal failed episodes; keep peers open.")
    def finish_episodes(observation, args):
        save.collection.finish_episodes(args["outcomes"])

    manager.register(finish)
    manager.register(finish_episodes)
