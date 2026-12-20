"""ThermoMixer device state and display, driven only by measured button firings."""
import json
from pathlib import Path


class ThermalMixerPanel:
    def __init__(self, asset_folder, cache_folder, owner, *, owner_path=None):
        self.asset_folder, self.cache_folder = Path(asset_folder), Path(cache_folder)
        self.owner = owner
        self.owner_path = owner_path or f'/World/envs/env_0/{owner}'
        self.values, self.applied, self._shown = [900, 25, 60], 0, None
        self._reset_revision = None
        self.display = json.loads((self.asset_folder/'model_data.json').read_text())['display']

    def update(self, events, *, reset_revision=None):
        if reset_revision != self._reset_revision or len(events) < self.applied:
            self.values, self.applied = [900, 25, 60], 0
        self._reset_revision = reset_revision
        for name in events[self.applied:]:
            pieces = name.split('-')
            if len(pieces) != 3 or pieces[1] not in ('speed', 'temp', 'time') or pieces[2] not in ('up', 'down'):
                continue
            index = ('speed', 'temp', 'time').index(pieces[1])
            seconds = self.values[2]
            step = 50 if index == 0 else 1 if index == 1 else next(
                increment for boundary, increment in ((300, 5), (1200, 15), (3600, 60), (36000, 300), (float('inf'), 1800))
                if seconds < boundary)
            self.values[index] += step*(1 if pieces[2] == 'up' else -1)
        self.applied = len(events)
        state = tuple(self.values)
        if state == self._shown:
            return
        from PIL import Image, ImageDraw, ImageFont
        from pxr import Sdf, UsdShade
        from isaaclab.sim import get_current_stage

        self.cache_folder.mkdir(parents=True, exist_ok=True)
        path = self.cache_folder/('_'.join(map(str, state))+'.png')
        if not path.exists():
            image = Image.new('RGB', (996, 260), '#d7e9d1')
            draw = ImageDraw.Draw(image)
            font_path = self.asset_folder/'source/autobio/assets/common/font/NotoSans-Bold.ttf'
            font, small = ImageFont.truetype(str(font_path), 55), ImageFont.truetype(str(font_path), 30)
            seconds = self.values[2]
            time_text = f'{seconds//60}:{seconds%60:02}' if seconds < 3600 else f'{seconds//3600}:{seconds%3600//60:02}'
            labels = ((time_text, 'min : s' if seconds < 3600 else 'h : min'),
                      (f'{self.values[1]} / 25', '°C'), (str(self.values[0]), 'rpm'))
            draw.line((0, 58, 996, 58), fill='black', width=3)
            for index, (value, unit) in enumerate(labels):
                draw.text((166+332*index, 138), value, fill='black', font=font, anchor='mm')
                draw.text((166+332*index, 210), unit, fill='black', font=small, anchor='mm')
            image.save(path)
        stage = get_current_stage()
        material_path = self.owner_path+'/'+self.display['material']
        material = UsdShade.Material(stage.GetPrimAtPath(material_path))
        if not material:
            raise ValueError(f'Missing instrument display material {material_path}')
        material.CreateInput(self.display['input'], Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(path)))
        self._shown = state


class ThermalMixerOutput:
    """Per-sensor panel state; called by MechanismSensor with selected envs."""

    def __init__(self, asset_folder, cache_folder):
        self.asset_folder, self.cache_folder = str(asset_folder), str(cache_folder)
        self.panels = None

    def __call__(self, extensions, owner, env_mask, *, device):
        import torch
        import warp as wp
        if self.panels is None:
            spec = extensions.specs[owner]
            paths = spec.get('world_paths', [spec['prim_path']])
            if len(paths) != extensions.nworld:
                raise ValueError('Panel displays require one owner prim path per env')
            self.panels = [ThermalMixerPanel(self.asset_folder, self.cache_folder,
                           owner, owner_path=path) for path in paths]
        revisions = wp.to_torch(extensions.reset_revision).cpu().tolist()
        for env in env_mask.nonzero().flatten().cpu().tolist():
            state = extensions.state(owner, env_id=env)
            self.panels[env].update(state['buttons']['events'], reset_revision=revisions[env])
        return {'panel': torch.tensor([panel.values for panel in self.panels], device=device)}
