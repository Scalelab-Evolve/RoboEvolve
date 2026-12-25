"""Run selected ALOHA experts using the single-task collection entry point."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkdtemp

from roboevolve.configs.task_runtime import aloha_tasks
from script._collection.config import add_camera_mode, gpu_devices
from script.collect_data import parse_collection_args


def main(argv, *, parallel=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", help="Task names, or all (default)")
    parser.add_argument("--gpu", action="append", type=int, help="Logical GPU index. Repeat for parallel runs.")
    parser.add_argument("--output-root", type=Path, default=Path("data/collection"))
    parser.add_argument("--dry-run", action="store_true", help="Print resolved configs without starting simulation")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    add_camera_mode(parser)
    options = ("seed", "num-envs", "num-scenes", "physics", "renderer", "dataset")
    for name in options:
        parser.add_argument("--" + name)
    args = parser.parse_args(argv)

    experts = aloha_tasks()
    suite = list(experts.values())
    tasks = suite if not args.tasks or args.tasks == ["all"] else [experts.get(name, name) for name in args.tasks]
    if not set(tasks).issubset(suite) or len(tasks) != len(set(tasks)):
        parser.error("Choose distinct tasks from " + ", ".join(suite))
    flags = ["--headless"]
    for name in (*options, "camera-mode"):
        value = getattr(args, name.replace("-", "_"))
        if value is not None:
            flags.extend(["--" + name, value])
    for override in args.set:
        flags.extend(["--set", override])

    jobs = {name: ["--task", name, *flags] for name in tasks}
    if args.dry_run:
        configs = {name: parse_collection_args(cli).resolved_config for name, cli in jobs.items()}
        print(json.dumps(configs, indent=2, default=str))
        return 0

    indices = args.gpu
    if parallel and indices is None:
        import torch
        indices = range(torch.cuda.device_count())
    if not parallel and indices and len(indices) > 1:
        parser.error("Use parallel to select multiple GPUs")
    devices = gpu_devices(indices or [0], os.getenv("CUDA_VISIBLE_DEVICES"))
    args.output_root.mkdir(parents=True, exist_ok=True)
    root = Path(mkdtemp(prefix="aloha-", dir=args.output_root))

    def collect(index):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[index])
        success = True
        for name in tasks[index::len(devices)]:
            folder = root / name
            report = folder / "report.json"
            command = [sys.executable, "-m", "script.collect_data", *jobs[name],
                       "--trajectory-dir", str(folder), "--report", str(report)]
            result = subprocess.run(command, env=env)
            if result.returncode or not json.loads(report.read_text())["success"]:
                success = False
        return success

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        return int(not all(pool.map(collect, range(len(devices)))))
