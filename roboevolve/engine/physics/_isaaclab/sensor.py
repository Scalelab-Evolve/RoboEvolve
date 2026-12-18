"""Scene-owned physics sensors; contact capture is independent of rendering."""


class IsaacSensor:
    def __init__(self, native, *, resources=None):
        self.native = native
        self.cfg = native.cfg
        self._resources = resources
        # ContactSensor.num_instances counts sensing bodies, not environment rows.
        self.num_instances = native._num_envs

    @property
    def prim_paths(self):
        """Authored sensor matches, which can include several bodies per environment."""
        if self._resources is None:
            from roboevolve.utils.indexing import find_instance_paths
            return find_instance_paths(self.cfg.prim_path)
        return self._resources.instance_paths(self.cfg.prim_path)

    @property
    def data(self):
        return self.native.data
