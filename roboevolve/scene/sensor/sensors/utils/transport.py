"""Bounded control transport and persistent CUDA IPC image mailboxes."""
from io import BytesIO
import socket
import struct

import torch

MAX_MESSAGE_BYTES = 1024 ** 3


def _read(sock, length):
    data = bytearray()
    while len(data) < length:
        chunk = sock.recv(min(length - len(data), 1024 * 1024))
        if not chunk:
            raise ConnectionError("Renderer closed the connection")
        data.extend(chunk)
    return data


def send(sock, value):
    stream = BytesIO()
    torch.save(value, stream)
    data = stream.getbuffer()
    if len(data) > MAX_MESSAGE_BYTES:
        raise ValueError("Renderer message exceeds 1 GiB; reduce camera resolution/batch size")
    sock.sendall(struct.pack("!Q", len(data)))
    sock.sendall(data)


def receive(sock):
    size, = struct.unpack("!Q", _read(sock, 8))
    if size > MAX_MESSAGE_BYTES:
        raise ValueError("Renderer message exceeds 1 GiB")
    return torch.load(BytesIO(_read(sock, size)), map_location="cpu", weights_only=True)


class RenderClient:
    def __init__(self, path, timeout):
        self.path, self.timeout = str(path), timeout

    def request(self, operation, payload):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout)
            sock.connect(self.path)
            send(sock, {"operation": operation, "payload": dict(payload)})
            result = receive(sock)
        if "error" in result:
            raise RuntimeError(f"3DGS renderer: {result['error']}")
        return result

    def close(self):
        pass  # Each bounded request owns its connection; reconnect after restart.


class CudaRenderClient(RenderClient):
    """Host-owned GPU mailboxes; the worker never returns image payloads.

    CUDA events order producer writes, worker reads/writes, and consumer copies.
    Returned images own GPU storage, so a later request cannot overwrite them.
    The ServiceManager stops the worker before calling close() on this client.
    """

    def __init__(self, path, timeout, max_cached_batches=4):
        super().__init__(path, timeout)
        from collections import OrderedDict
        self.channels = OrderedDict()
        self.capacity = max_cached_batches
        self.serial = 0
        self.failure = None

    def request(self, operation, payload):
        if operation != 'render_batch':
            return super().request(operation, payload)
        if self.failure is not None:
            raise RuntimeError(f'CUDA IPC request failed; restart the renderer service: {self.failure}')
        try:
            return self._render_batch(payload)
        except BaseException as exc:
            # A timeout does not cancel GPU work. Keep all exports alive and
            # forbid mailbox reuse until ServiceManager reaps/restarts worker.
            self.failure = repr(exc)
            raise

    def _render_batch(self, payload):
        import json
        if __package__:
            from .cuda_ipc import export_tensor, device_identity
        else:
            from cuda_ipc import export_tensor, device_identity
        # Grouping upstream limits each job to one resource/configuration.
        results = []
        for job in payload['jobs']:
            source = job['viewmats']
            if not source.is_cuda or job['intrinsics'].device != source.device:
                raise ValueError('cuda_ipc rendering requires camera tensors on one CUDA device')
            options = {k: v for k, v in job.items() if k not in ('viewmats', 'intrinsics')}
            count = len(source)
            key = (json.dumps(options, sort_keys=True), str(source.device))
            channel = self.channels.get(key)
            if channel is not None and channel['size'] < count:
                self._release(key)
                channel = None
            if channel is None:
                while len(self.channels) >= self.capacity:
                    self._release(next(iter(self.channels)))
                with torch.cuda.device(source.device):
                    stream = torch.cuda.current_stream(source.device)
                    size = count
                    h, w = job['height'], job['width']
                    buffers = {'viewmats': torch.empty((size, 4, 4), device=source.device),
                               'intrinsics': torch.empty((size, 3, 3), device=source.device),
                               'rgb': torch.empty((size, h, w, 3), dtype=torch.uint8, device=source.device),
                               'depth': torch.empty((size, h, w, 1), device=source.device),
                               'alpha': torch.empty((size, h, w, 1), device=source.device)}
                    ready = torch.cuda.Event(interprocess=True)
                    ready.record(stream)
                    self.serial += 1
                    channel = {'id': str(self.serial), 'size': size, 'buffers': buffers,
                               'ready': ready, 'device': source.device, 'consumed': None, 'sequence': 0}
                    # Retain exports even when registration fails; worker shutdown
                    # must precede releasing potentially imported allocations.
                    self.channels[key] = channel
                    reply = super().request('register', {'id': channel['id'], 'options': options,
                        'device': str(source.device), 'device_uuid': device_identity(source.device),
                        'buffers': {k: export_tensor(v) for k, v in buffers.items()},
                        'ready': ready.ipc_handle()})
                    channel['done'] = torch.cuda.Event.from_ipc_handle(source.device, reply['done'])
            if 'done' not in channel:
                raise RuntimeError('Incomplete CUDA IPC registration; restart the renderer service')
            self.channels.move_to_end(key)
            with torch.cuda.device(source.device):
                stream = torch.cuda.current_stream(source.device)
                if channel['consumed'] is not None:
                    stream.wait_event(channel['consumed'])
                buffers = channel['buffers']
                buffers['viewmats'][:count].copy_(source)
                buffers['intrinsics'][:count].copy_(job['intrinsics'])
                channel['ready'].record(stream)
                channel['sequence'] += 1
                reply = super().request('render_registered', {'id': channel['id'], 'count': count,
                                                             'sequence': channel['sequence']})
                if reply.get('sequence') != channel['sequence']:
                    raise RuntimeError('Renderer returned a stale capture sequence')
                stream.wait_event(channel['done'])
                results.append({k: buffers[k][:count].clone() for k in ('rgb', 'depth', 'alpha')})
                consumed = torch.cuda.Event()
                consumed.record(stream)
                channel['consumed'] = consumed
        return {'results': results}

    def _release(self, key):
        channel = self.channels[key]
        if channel['consumed'] is not None:
            channel['consumed'].synchronize()
        super().request('unregister', {'id': channel['id']})
        del self.channels[key]

    def close(self):
        # Called only after the owning ServiceManager has reaped the worker.
        for channel in self.channels.values():
            if channel['consumed'] is not None:
                channel['consumed'].synchronize()
        self.channels.clear()
        self.failure = None
