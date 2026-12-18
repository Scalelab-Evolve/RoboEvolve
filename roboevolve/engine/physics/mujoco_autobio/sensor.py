"""Native SensorBase adapter exposing actual mechanism events as env-first tensors."""
from copy import deepcopy
from types import SimpleNamespace
from typing import Callable
import torch
from isaaclab.sensors import SensorBase, SensorBaseCfg
from isaaclab.utils import configclass


class MechanismSensor(SensorBase):
    def _initialize_impl(self):
        super()._initialize_impl()
        self._data = SimpleNamespace(output={})
        self._output_callback = deepcopy(self.cfg.output_callback)

    @property
    def data(self):
        self._update_outdated_buffers()
        return self._data

    def invalidate(self):
        self._is_outdated.fill_(True)

    def close(self):
        """The native sensor lifecycle is owned by Isaac Lab."""

    def _update_buffers_impl(self, env_mask):
        import warp as wp
        from isaaclab.sim import SimulationContext
        extensions = SimulationContext.instance().physics_manager._solver.extensions
        if extensions.nworld != self._num_envs:
            raise ValueError('Mechanism sensor env count must match the native world count')
        mask = wp.to_torch(env_mask)
        values = extensions.tensors(self.cfg.owner) if self.cfg.owner else {}
        if self._output_callback is not None:
            values.update(self._output_callback(extensions, self.cfg.owner, mask, device=self._device))
        if self.cfg.contact_group:
            values['contacts'] = extensions.contact_counts(self.cfg.contact_group)
        for key in self.cfg.output_fields:
            value = values.get(key)
            if value is None:
                value = torch.empty((self._num_envs, 0), device=self._device)
            if key not in self._data.output:
                self._data.output[key] = torch.zeros(value.shape, device=self._device, dtype=torch.float32)
            self._data.output[key][mask] = value[mask].to(torch.float32)


@configclass
class MechanismSensorCfg(SensorBaseCfg):
    class_type: type = MechanismSensor
    owner: str = ''
    contact_group: str = ''
    output_callback: Callable | None = None
    output_fields: tuple[str, ...] = ('detents', 'locks', 'button_force', 'button_events', 'contacts')

    def prepare_native_cfg(self, native_cfg, *, world):
        """Mechanism sensors use their declared native configuration unchanged."""
        return native_cfg

    def bind(self, native, *, world=None):
        """Publish non-camera fields through the public sensor-wrapper contract."""
        from roboevolve.engine.physics._isaaclab.sensor import IsaacSensor
        # SensorManager first adapts all SensorBase instances. This native
        # mechanism sensor already owns the wrapper lifecycle methods.
        if isinstance(native, IsaacSensor):
            return native.native
        return native
