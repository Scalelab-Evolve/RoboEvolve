"""Publish batches of LeRobot frame metadata and row indices."""
from multiprocessing.connection import Connection
from pathlib import Path
import socket
import subprocess
import sys

import torch


INDEX_BATCH_SIZE = 256


def _batch_start(frame):
    return frame // INDEX_BATCH_SIZE * INDEX_BATCH_SIZE


def _batch_path(directory, start):
    return directory / f'batch_{start:012d}.pt'


def read_frame_index(directory, frame):
    """Read one frame from a current batch or a legacy per-frame index."""
    directory = Path(directory)
    path = _batch_path(directory, _batch_start(frame))
    if path.is_file():
        return torch.load(path, weights_only=True)[frame]
    return torch.load(directory / f'frame_{frame:012d}.pt', weights_only=True)


def iter_frame_index(directory):
    """Yield (frame, entry) in capture order for either index format."""
    directory = Path(directory)
    batches = sorted(directory.glob('batch_*.pt'))
    if batches:
        for path in batches:
            yield from sorted(torch.load(path, weights_only=True).items())
    else:
        for path in sorted(directory.glob('frame_*.pt')):
            yield int(path.stem.removeprefix('frame_')), torch.load(path, weights_only=True)


class EpisodeIndexWriter:
    def __init__(self, directory):
        self._entries = {}
        parent, child = socket.socketpair()
        self._connection = Connection(parent.detach())
        try:
            self._process = subprocess.Popen(
                [sys.executable, '-m', 'plugin.dataset.lerobot_index', str(directory), str(child.fileno())],
                pass_fds=(child.fileno(),),
            )
        except BaseException:
            self._connection.close()
            raise
        finally:
            child.close()

    def check(self):
        status = self._process.poll()
        if status is not None:
            raise RuntimeError(f'LeRobot index worker exited unexpectedly ({status})')

    def add_frame(self, frame, metadata):
        self._entries[frame] = {'indices': [None] * len(metadata['rows']), 'metadata': metadata}
        if (frame + 1) % INDEX_BATCH_SIZE == 0:
            self.submit(())

    def submit(self, updates):
        self.check()
        if self._entries or updates:
            self._connection.send((self._entries, updates))
            self._entries.clear()

    def close(self):
        self.submit(())
        self._connection.send(None)
        self._connection.close()
        status = self._process.wait()
        if status:
            raise RuntimeError(f'LeRobot index worker failed ({status})')

    def abort(self):
        self._connection.close()
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()


def publish(directory, connection):
    torch.set_num_threads(1)
    while True:
        try:
            job = connection.recv()
        except EOFError:
            return
        if job is None:
            return
        entries, updates = job
        additions, edits = {}, {}
        for frame, entry in entries.items():
            additions.setdefault(_batch_start(frame), {})[frame] = entry
        for first_index, addresses in updates:
            for offset, (frame, row) in enumerate(addresses):
                edits.setdefault(_batch_start(frame), []).append((frame, row, first_index + offset))
        for start in additions.keys() | edits.keys():
            path = _batch_path(directory, start)
            batch = torch.load(path, weights_only=True) if path.is_file() else {}
            batch.update(additions.get(start, {}))
            for frame, row, index in edits.get(start, ()):
                batch[frame]['indices'][row] = index
            temporary = path.with_suffix('.tmp')
            torch.save(batch, temporary)
            temporary.replace(path)


if __name__ == '__main__':
    with Connection(int(sys.argv[2])) as connection:
        publish(Path(sys.argv[1]), connection)
