"""Shared configuration for collection and evaluation."""
import sys

from omegaconf import OmegaConf

from roboevolve.configs import CONFIG_ROOT, compose_config, read_config

COLLECTION_PHYSICS = ('newton_mjwarp', 'physx', 'newton_vbd', 'mujoco', 'mujoco_autobio', 'mujoco-autobio', 'lambdasim')


def gpu_devices(arg, visible):
    """CLI indices are relative to the inherited CUDA visibility, including UUID masks."""
    indices = [int(i) for i in arg.split(",")] if isinstance(arg, str) else list(arg)
    if min(indices) < 0 or len(set(indices)) != len(indices):
        raise ValueError("--gpu needs distinct nonnegative indices")
    if visible is None:
        return [str(i) for i in indices]
    allowed = visible.split(",") if visible and visible != "-1" else []
    if max(indices) >= len(allowed):
        raise ValueError(f"--gpu exceeds CUDA_VISIBLE_DEVICES={visible}")
    return [allowed[i].strip() for i in indices]


def collection_renderer(config):
    """Resolve device-dependent profiles after overrides, without changing standalone defaults."""
    renderer = config.get('renderer')
    if config.get('physics') != 'lambdasim':
        return None if renderer == 'auto' else renderer
    if renderer == 'auto':
        from roboevolve.engine.physics.lambdasim import LambdaSimPhysics, default_device
        return LambdaSimPhysics.default_renderer(config.get('device') or default_device())
    if renderer == 'newton':
        raise ValueError('LambdaSim supports only isaac_rtx and lambdasim renderers')
    return renderer


def add_camera_mode(parser):
    parser.add_argument('--camera-mode', choices=('collect', 'preview'),
                        help='Select only camera resolution, keeping the same collection configuration')


def camera_size_overrides(mode):
    if mode is None:
        return []
    size = (read_config(CONFIG_ROOT / 'world/sensor/aloha_capture.yml') if mode == 'collect' else
            read_config(CONFIG_ROOT / 'script/collect/visual_quality.yml')['sensor']['camera'])
    return [f'sensor.camera.{axis}={size[axis]}' for axis in ('width', 'height')]


def use_catalog_assets(config):
    """Use the task's reviewed variants while retaining placement and camera calibration."""
    from plugin.randomizer.scene_catalog import DEFAULT_TASK_CONFIG, load_task_profile

    source = config.get('task_config')
    if not source:
        raise ValueError('--diverse-assets requires a scene catalog')
    profile = load_task_profile(config['task'], DEFAULT_TASK_CONFIG if source == 'default' else source)
    options = config['task_options']
    for spec in profile['assets']:
        key = spec['option']
        if key == 'bottle':
            bottle = options.get(key, {})
            bottle.pop('res_path', None)
            bottle.pop('random_actor', None)
        else:
            options.pop(key, None)
    if profile.get('objects'):
        options.pop('object_category', None)
        options.pop('object_id', None)
    table = options.get('table', {})
    table.pop('res_path', None)
    table.pop('random_actor', None)
    config['random_task_assets'] = True


def use_lerobot_writer(config, name):
    writer = compose_config(CONFIG_ROOT / 'script/collect/dataset/lerobo.yml')
    writer.task = name
    config.data.datasets = OmegaConf.to_container(writer.datasets, resolve=True)
    sdk = CONFIG_ROOT.parent / '.cache/lerobot-env/bin/python'
    config.data.datasets.frames.options.python = str(sdk) if sdk.is_file() else sys.executable
