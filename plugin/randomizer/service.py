"""Plugin-owned resource catalogs, shared by interaction tools and closed with them."""
from functools import partial
from roboevolve.scene.layout import ResourceManager
from roboevolve.plugin.plugin_manager import FunctionTool


class LayoutResources:
    def __init__(self, *, resources=None, catalog_factory=ResourceManager):
        self._catalogs = {}
        self._borrowed = resources
        self._catalog_factory = catalog_factory
        if resources is not None:
            self._catalogs[str(resources.assets_root)] = resources

    def catalog(self, observation):
        root = observation.metadata['scene_layout']['assets_root']
        if root not in self._catalogs:
            self._catalogs[root] = self._catalog_factory(assets_root=root)
        return self._catalogs[root]

    def invoke(self, function, observation, args):
        from .layout import PlacementError
        from plugin.interaction.actor import CreationResult
        try:
            return (yield from function(observation, args, resources=self.catalog(observation)))
        except PlacementError as exc:
            # Policy rejection needs no Runtime command and cannot mutate physics.
            names = tuple(args.get('actors', ())) + tuple(args.get('robots', ()))
            if not names and ('name' in args or 'actor_type' in args or 'type' in args):
                names = (args.get('name', args.get('actor_type', args.get('type'))),)
            return CreationResult(False, names, str(exc))

    def close(self):
        for resources in self._catalogs.values():
            if resources is not self._borrowed:
                resources.close()
        self._catalogs.clear()


def register_tools(manager, definitions):
    try:
        service = manager.extension('layout_resources')
    except KeyError:
        service = manager.create_extension('layout_resources', 'plugin.randomizer.service:LayoutResources')
    for definition in definitions:
        manager.register(FunctionTool(definition.spec, partial(service.invoke, definition.function)))
