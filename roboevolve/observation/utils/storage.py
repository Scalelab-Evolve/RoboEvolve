"""Actor persistence contains physical state, never semantic annotations."""
from collections.abc import Mapping


def is_storable_key(key: str) -> bool:
    parts = key.split('/')
    if parts[:2] == ['layout', 'actor']:
        return False
    if parts[0] != 'actor':
        return True
    if len(parts) < 3 or any(not part for part in parts):
        return False
    field = parts[2:]
    if field in [['pose'], ['exists'], ['qpos'], ['qvel']]:
        return True
    if len(field) == 2 and field[0] == 'pose' and field[1] in ('env', 'world'):
        return True
    if field in [['particles', 'env'], ['particle_velocities', 'env']]:
        return True
    return (len(field) in (3, 4) and field[0] == 'link' and field[2] == 'pose'
            and (len(field) == 3 or field[3] in ('env', 'world')))


def validate_storage_keys(keys) -> None:
    for key in keys:
        if not is_storable_key(key):
            raise ValueError(f'{key}: Actor persistence only permits physical state; privileged information cannot be saved')


def validate_storage_data(data, prefix='') -> None:
    for key, value in data.items():
        path = f'{prefix}/{key}' if prefix else key
        if isinstance(value, Mapping):
            if path.startswith('layout/actor') or (path.startswith('actor/') and len(path.split('/')) >= 3):
                validate_storage_keys((path,))
            validate_storage_data(value, path)
        else:
            validate_storage_keys((path,))


def storage_metadata(value):
    """Remove known Actor description channels from persisted frame metadata."""
    if isinstance(value, Mapping):
        return {key: storage_metadata(item) for key, item in value.items()
                if key not in ('actor', 'actors', 'scene_layout') and not str(key).startswith(('actor/', 'layout/actor/'))}
    if isinstance(value, (list, tuple)):
        return type(value)(storage_metadata(item) for item in value)
    return value
