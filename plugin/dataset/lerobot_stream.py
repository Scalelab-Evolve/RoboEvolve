"""Live SDK worker: per-env video streams, no raw-frame or PNG video spool."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
from multiprocessing.connection import Connection
from pathlib import Path
import shutil
import traceback

import av
import torch

from plugin.dataset.lerobot_index import EpisodeIndexWriter
from plugin.dataset.stream_protocol import receive, send


class CameraStream:
    def __init__(self, path, options):
        from lerobot.datasets.compute_stats import RunningQuantileStats
        self.path, self.options = path, options
        self.container = self.stream = self.pending = None
        self.batch = []
        self.frames = 0
        self.stats = RunningQuantileStats()

    def write_batch(self, batch):
        from lerobot.datasets.compute_stats import auto_downsample_height_width

        if not batch:
            return
        opts = self.options
        if self.container is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.container = av.open(str(self.path), 'w', format='mp4')
            codec = 'libx264' if opts['vcodec'] in ('h264', 'libx264') else opts['vcodec']
            # Avoid B-frame delay and preserve explicit frame timestamps.
            settings = {'g': str(opts['video_gop']), 'bf': '0'}
            if codec == 'libx264':
                settings.update(preset=opts['video_preset'], crf=str(opts['video_crf']), tune='zerolatency')
            else:
                settings.update(preset=opts['gpu_preset'], rc='constqp', qp=str(opts['video_crf']),
                                gpu=str(opts['gpu_device']))
            self.stream = self.container.add_stream(codec, rate=opts['fps'], options=settings)
            self.stream.height, self.stream.width = batch[0].shape[:2]
            self.stream.pix_fmt = 'yuv420p'
            self.stream.thread_count = opts['encoder_threads']
        time_base = Fraction(1, opts['fps'])
        packets = []
        for array in batch:
            frame = av.VideoFrame.from_ndarray(array, format='rgb24')
            frame.pts = self.frames
            frame.time_base = time_base
            packets.extend(self.stream.encode(frame))
            sampled = auto_downsample_height_width(array.transpose(2, 0, 1))
            self.stats.update(sampled.transpose(1, 2, 0).reshape(-1, 3))
            self.frames += 1
        self.container.mux(packets)

    def close(self):
        batch, self.batch = self.batch, []
        try:
            if self.pending is not None:
                pending, self.pending = self.pending, None
                pending.result()
            self.write_batch(batch)
            if self.stream is not None:
                self.container.mux(self.stream.encode())
        finally:
            if self.container is not None:
                self.container.close()
                self.container = self.stream = None


class EpisodeEncoder:
    """SDK streaming adapter with bounded batches per camera."""
    def __init__(self, dataset, number, options, pool):
        self.dataset, self.number, self.options, self.pool = dataset, number, options, pool
        self.cameras = {}
        self.counts = {}

    def start_episode(self, video_keys, temp_dir):
        for key in video_keys:
            path = self.dataset.root / self.dataset.meta.video_path.format(
                video_key=key, chunk_index=self.number // self.dataset.meta.chunks_size,
                file_index=self.number % self.dataset.meta.chunks_size)
            self.cameras[key] = CameraStream(path, self.options)
            self.counts[key] = 0

    def feed_frame(self, key, array):
        camera = self.cameras[key]
        camera.batch.append(array)
        if len(camera.batch) == self.options['video_batch_size']:
            if camera.pending is not None:
                camera.pending.result()
            batch, camera.batch = camera.batch, []
            camera.pending = self.pool.submit(camera.write_batch, batch)
        self.counts[key] += 1

    def finish_episode(self):
        results = {}
        futures = {key: self.pool.submit(camera.close) for key, camera in self.cameras.items()}
        errors = []
        for key, future in futures.items():
            try:
                future.result()
                camera = self.cameras[key]
                if camera.frames != self.counts[key]:
                    raise RuntimeError(f'{key}: encoded frame count mismatch')
                results[key] = (camera.path, camera.stats.get_statistics())
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup('Video encoding failed', errors)
        return results

    def cancel_episode(self):
        # Sealed media must not be deleted by SDK buffer cleanup.
        pass

    def close(self):
        errors = []
        for camera in self.cameras.values():
            try:
                camera.close()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup('Video close failed', errors)


def sdk_class():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.video_utils import get_video_info

    class LiveDataset(LeRobotDataset):
        def _save_episode_video(self, video_key, episode_index, temp_path=None):
            # Each episode already has its own final video file. v3 explicitly
            # indexes its file and time interval; concatenation is unnecessary.
            encoder = self._streaming_encoder
            camera = encoder.cameras[video_key]
            if temp_path != camera.path:
                raise RuntimeError('Unexpected video path from streaming encoder')
            if not self.meta.info['features'][video_key].get('info'):
                self.meta.info['features'][video_key]['info'] = get_video_info(camera.path)
            return {'episode_index': episode_index,
                    f'videos/{video_key}/chunk_index': encoder.number // self.meta.chunks_size,
                    f'videos/{video_key}/file_index': encoder.number % self.meta.chunks_size,
                    f'videos/{video_key}/from_timestamp': 0.0,
                    f'videos/{video_key}/to_timestamp': camera.frames / self.fps}

    return LiveDataset


class LiveWriter:
    def __init__(self, root, options):
        self.root, self.options = Path(root), options
        self.dataset = None
        self.episodes = OrderedDict()
        self.active = {}
        self.sealed = set()
        self.serial = self.frames = self.rows = 0
        self.pool = ThreadPoolExecutor(max_workers=options['video_workers'], thread_name_prefix='lerobot-video')
        self.index_writer = EpisodeIndexWriter(self.root / 'index')

    def initialize(self, schema):
        features = {spec['feature']: {
            'dtype': self.options['image_mode'] if spec['image'] else spec['dtype'],
            'shape': tuple(spec['shape']) or (1,),
            'names': ['height', 'width', 'channels'] if spec['image'] else None,
        } for spec in schema.values()}
        self.dataset = sdk_class().create(repo_id='local/evolve', root=self.root / 'dataset',
            fps=self.options['fps'], robot_type=self.options['robot_type'], features=features,
            use_videos=self.options['image_mode'] == 'video', image_writer_processes=0,
            image_writer_threads=0, video_backend=self.options['video_backend'],
            vcodec='h264' if self.options['vcodec'] == 'libx264' else self.options['vcodec'],
            metadata_buffer_size=1)
        # SDK imports can reinstall PyAV's Python callback. NVENC may log from
        # native threads while holding locks: keep its callback entirely native.
        av.logging.restore_default_callback()

    def write(self, frame_index, data, metadata, schema):
        self.index_writer.check()
        if self.dataset is None:
            self.initialize(schema)
        rows = metadata['rows']
        self.index_writer.add_frame(frame_index, metadata)
        completed = []
        for row_index, row in enumerate(rows):
            identity = (row['world_id'], row['env_id'], row.get('episode_id', 0))
            if identity in self.sealed:
                raise ValueError(f'Cannot append to sealed episode {identity}')
            previous = self.active.get(identity[:2])
            if previous is not None and previous != identity:
                if identity[2] <= previous[2]:
                    raise ValueError('episode_id must increase on reset')
                completed.append(self.finish_episode(previous))
            if identity not in self.episodes:
                encoder = EpisodeEncoder(self.dataset, self.serial, self.options, self.pool) if self.dataset.meta.video_keys else None
                self.episodes[identity] = {'buffer': self.dataset.create_episode_buffer(self.serial),
                                           'encoder': encoder, 'addresses': []}
                self.serial += 1
            state = self.episodes[identity]
            self.active[identity[:2]] = identity
            self.dataset.episode_buffer = state['buffer']
            self.dataset._streaming_encoder = state['encoder']
            values = {'task': row.get('instruction', self.options['task'])}
            for key, spec in schema.items():
                array = data[key][row_index].contiguous().numpy()
                values[spec['feature']] = array if array.ndim else array.reshape(1)
            self.dataset.add_frame(values)
            state['addresses'].append((frame_index, row_index))
            self.rows += 1
        self.frames += 1
        if completed:
            self.index_writer.submit(completed)

    def finish_episode(self, identity):
        state = self.episodes[identity]
        dataset = self.dataset
        buffer = state['buffer']
        # Completion order, not environment order, determines contiguous LeRobot indices.
        buffer['episode_index'] = dataset.meta.total_episodes
        first_index = dataset.meta.total_frames
        dataset._streaming_encoder = state['encoder']
        image_dirs = {Path(path).parent for key in dataset.meta.image_keys for path in buffer[key]}
        dataset.save_episode(episode_data=buffer, parallel_encoding=False)
        dataset._close_writer()  # Publish the native tables while peers keep recording.
        dataset._writer_closed_for_reading = True
        for directory in image_dirs:
            shutil.rmtree(directory)
        if encoder := state['encoder']:
            media = self.root / f'video-env-{identity[1]}-episode-{identity[2]}.json'
            temporary = media.with_suffix('.tmp')
            temporary.write_text(json.dumps({key: str(camera.path.relative_to(self.root))
                                             for key, camera in encoder.cameras.items()}))
            temporary.replace(media)
        self.sealed.add(identity)
        del self.episodes[identity]
        self.active.pop(identity[:2], None)
        dataset.episode_buffer = None
        dataset._streaming_encoder = None
        return first_index, state['addresses']

    def _finish_episodes(self, identities):
        completed = [self.finish_episode(identity) for identity in identities if identity in self.episodes]
        self.index_writer.submit(completed)

    def finish(self, outcomes):
        self._finish_episodes((row['world_id'], row['env_id'], row['episode_id']) for row in outcomes)

    def close(self):
        try:
            self._finish_episodes(tuple(self.episodes))
            if self.dataset is not None:
                self.dataset.finalize()
            self.index_writer.close()
            temporary = self.root / 'complete.json.tmp'
            temporary.write_text(json.dumps({
                'frames': self.rows, 'batches': self.frames, 'episodes': len(self.sealed), 'format': 'v3.0'}))
            temporary.replace(self.root / 'complete.json')
        finally:
            self.pool.shutdown(wait=True)

    def abort(self):
        self.index_writer.abort()
        for state in self.episodes.values():
            if state['encoder'] is not None:
                try:
                    state['encoder'].close()
                except Exception:
                    traceback.print_exc()
        self.pool.shutdown(wait=True)
        if self.dataset is not None:
            self.dataset._streaming_encoder = None
            self.dataset.finalize()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--fd', required=True, type=int)
    args = parser.parse_args()
    # FFmpeg's Python log callback can deadlock during concurrent NVENC opens.
    av.logging.set_level(None)
    torch.set_num_threads(1)
    connection = Connection(args.fd)
    writer = None
    try:
        while True:
            message = receive(connection)
            op = message.pop('op')
            if op == 'init':
                writer = LiveWriter(**message)
            elif op == 'write':
                writer.write(**message)
            elif op == 'finish':
                writer.finish(**message)
            elif op == 'close':
                writer.close()
                writer = None
                send(connection, {'ok': True})
                break
            else:
                raise ValueError(f'Unknown live writer operation {op}')
            send(connection, {'ok': True})
    except EOFError:
        pass
    except BaseException as exc:
        traceback.print_exc()
        try:
            send(connection, {'error': str(exc)})
        except (OSError, EOFError):
            pass
    finally:
        if writer is not None:
            writer.abort()
        connection.close()


if __name__ == '__main__':
    main()
