"""CPU-only LeRobot v3 SDK worker. Run with the configured export Python."""
from collections import OrderedDict
import json
from pathlib import Path
import sys

import torch

from plugin.dataset.tensor import TensorDataset


def export(root):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    options, schema = manifest["options"], manifest["schema"]
    spool = TensorDataset(root / "_cache", mode="r", compression=options["compression"], level=options["level"])
    return export_frames(root, options, schema, spool, sorted((root / "_cache").glob("frame_*.pt*")))


def export_frames(root, options, schema, spool, paths):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    # Keep only addresses in memory, not episode images or borrowed tensors.
    episodes = OrderedDict()
    index = {}
    for path in paths:
        frame_id = int(path.name.split(".")[0].removeprefix("frame_"))
        frame = spool.read(frame_id, keys=())
        rows = frame["metadata"]["rows"]
        index[frame_id] = {"indices": [None] * len(rows), "metadata": frame["metadata"]}
        for row_index, row in enumerate(rows):
            identity = (row["world_id"], row["env_id"], row.get("episode_id", 0))
            episodes.setdefault(identity, []).append((frame_id, row_index))
    features = {}
    image_mode = options.get("image_mode", "image")  # Old manifests used PNG only.
    for spec in schema.values():
        features[spec["feature"]] = {
            "dtype": image_mode if spec["image"] else spec["dtype"],
            "shape": tuple(spec["shape"]) or (1,),
            "names": ["height", "width", "channels"] if spec["image"] else None,
        }
    dataset = LeRobotDataset.create(repo_id="local/evolve", root=root / "dataset", fps=options["fps"],
        robot_type=options["robot_type"], features=features, use_videos=image_mode == "video",
        image_writer_processes=0, image_writer_threads=0,
        video_backend=options.get("video_backend", "pyav"), vcodec=options.get("vcodec", "h264"))
    total = 0
    try:
        for identity, addresses in episodes.items():
            for frame_id, row in addresses:
                source = spool.read(frame_id)
                values = {"task": options["task"]}
                for key, spec in schema.items():
                    value = source["data"][key][row].contiguous().numpy()
                    values[spec["feature"]] = value if value.ndim else value.reshape(1)
                dataset.add_frame(values)
                index[frame_id]["indices"][row] = total
                total += 1
            dataset.save_episode()
    finally:
        dataset.finalize()
    for frame_id, entry in index.items():
        torch.save(entry, root / "index" / f"frame_{frame_id:012d}.pt")
    (root / "complete.json").write_text(json.dumps({"frames": total, "episodes": len(episodes), "format": "v3.0"}))


def export_session_dataset(session, name):
    from script.session_recording import SessionFrames
    session = Path(session)
    metadata = json.loads((session / 'metadata.json').read_text())
    spec = metadata['datasets'][name]
    options = spec['options']
    reader = SessionFrames(session, spec)
    paths = sorted((session / '.cache').glob('frame_*.pt'))
    values = reader.read(int(paths[0].stem.removeprefix('frame_')))['data']
    schema = {}
    for key, value in values.items():
        image = key.endswith('/rgb') and value.dtype == torch.uint8 and value.ndim == 4 and value.shape[-1] == 3
        feature = options['feature_map'].get(key, 'observation.images.' + key.removeprefix('sensor/').replace('/', '.')
                                             if image else 'observation.' + key.replace('/', '.'))
        schema[key] = {'feature': feature, 'shape': list(value.shape[1:]),
                       'dtype': str(value.dtype).removeprefix('torch.'), 'image': image}
    root = session / 'datasets' / ('.' + name + '.staging')
    root.mkdir()
    (root / 'index').mkdir()
    (root / 'manifest.json').write_text(json.dumps({'options': options, 'schema': schema}))
    (root / 'episode_outcomes.json').write_text(json.dumps(metadata.get('episodes', [])))
    export_frames(root, options, schema, reader, paths)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('root')
    parser.add_argument('--session-dataset')
    args = parser.parse_args()
    if args.session_dataset:
        export_session_dataset(args.root, args.session_dataset)
    else:
        export(args.root)
