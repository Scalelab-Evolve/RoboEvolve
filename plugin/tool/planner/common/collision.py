"""Shared, timestamp-driven Observation collision reader for all planners."""
from collections import OrderedDict
from roboevolve.utils.collision import CollisionCloud


class CollisionReader:
    def __init__(self, capacity=8):
        self.capacity = capacity
        self._cache = OrderedDict()

    def read(self, observation, envs):
        descriptor = observation.metadata.get('collision')
        if descriptor is None:
            return None  # This observation has no background collision source.
        # Reading the version enforces the same observation permission boundary
        # even on a cache hit. World simulation time does not invalidate geometry.
        timestamp = observation.read('background/collision/timestamp', env_ids=(envs[0],))
        key = (descriptor['id'], int(timestamp[0]))
        if key not in self._cache:
            data = observation.read_many(('background/collision/points', 'background/collision/resolution'),
                                         env_ids=(envs[0],))
            points, resolution = data['background/collision/points'], data['background/collision/resolution']
            cloud = CollisionCloud(points[0], float(resolution[0]))
            self._cache[key] = cloud
            while len(self._cache) > self.capacity:
                self._cache.popitem(last=False)
        self._cache.move_to_end(key)
        return key, self._cache[key]

    def clear(self):
        self._cache.clear()
