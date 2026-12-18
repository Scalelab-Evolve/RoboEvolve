"""Standalone Gaussian service. No Kit, USD or live Fabric handles enter here."""
import argparse
import gc
import os
import signal
import socket

import torch

from renderer import GaussianRenderer, RendererCfg
from transport import receive, send
from cuda_ipc import import_tensor, device_identity


class RenderState:
    """Resident assets plus GPU camera/output mailboxes, updated per capture."""

    def __init__(self, renderer):
        self.renderer = renderer
        self.channels = {}
        self.stats = {'batches': 0, 'registrations': 0, 'image_cpu_bytes': 0}

    def request(self, operation, payload):
        if operation == 'health':
            return {'ready': True, 'pid': os.getpid()}
        if operation == 'stats':
            return {**self.stats, **self.renderer.stats, 'resident_batches': len(self.channels)}
        if operation == 'register':
            name, device = payload['id'], torch.device(payload['device'])
            if name in self.channels:
                raise ValueError('Duplicate renderer mailbox')
            if device != torch.device(self.renderer.cfg.device) or payload['device_uuid'] != device_identity(device):
                raise ValueError('CUDA IPC producer and renderer must use the same physical GPU')
            buffers = {k: import_tensor(desc, device) for k, desc in payload['buffers'].items()}
            ready = torch.cuda.Event.from_ipc_handle(device, payload['ready'])
            with torch.cuda.device(device):
                done = torch.cuda.Event(interprocess=True)
                done.record()
            self.channels[name] = {'buffers': buffers, 'ready': ready, 'done': done,
                                   'options': payload['options'], 'device': device, 'sequence': 0}
            self.stats['registrations'] += 1
            return {'done': done.ipc_handle()}
        if operation == 'render_registered':
            channel = self.channels[payload['id']]
            count = payload['count']
            if payload['sequence'] != channel['sequence'] + 1:
                raise ValueError('Out-of-order Gaussian capture sequence')
            buffers = channel['buffers']
            if type(count) is not int or not 0 < count <= len(buffers['viewmats']):
                raise ValueError('Invalid renderer mailbox row count')
            with torch.cuda.device(channel['device']):
                stream = torch.cuda.current_stream()
                stream.wait_event(channel['ready'])
                result = self.renderer.render(**channel['options'],
                    viewmats=buffers['viewmats'][:count], intrinsics=buffers['intrinsics'][:count])
                for key in ('rgb', 'depth', 'alpha'):
                    buffers[key][:count].copy_(result[key])
                channel['done'].record(stream)
            self.stats['batches'] += 1
            channel['sequence'] = payload['sequence']
            return {'rows': count, 'sequence': channel['sequence']}
        if operation == 'render_batch':
            # Explicit CPU transport for reference/diagnostics; never a fallback.
            results = []
            for job in payload['jobs']:
                result = {k: v.detach().cpu() for k, v in self.renderer.render(**job).items()}
                self.stats['image_cpu_bytes'] += sum(v.numel()*v.element_size() for v in result.values())
                results.append(result)
                self.stats['batches'] += 1
            return {'results': results}
        if operation == 'unregister':
            channel = self.channels[payload['id']]
            torch.cuda.synchronize(channel['device'])
            del self.channels[payload['id']]
            del channel
            gc.collect()
            return {'released': True}
        if operation == 'release':
            self.close()
            return {'released': True}
        raise ValueError(f'Unknown renderer operation: {operation}')

    def close(self):
        for device in {c['device'] for c in self.channels.values()}:
            torch.cuda.synchronize(device)
        self.channels.clear()
        gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--socket', required=True)
    parser.add_argument('--device', required=True)
    parser.add_argument('--cache-size', type=int, default=2)
    parser.add_argument('--timeout', type=float, default=180.)
    args = parser.parse_args()
    renderer = GaussianRenderer(RendererCfg(mode='inprocess', device=args.device,
                                            max_cached_scenes=args.cache_size))
    state = RenderState(renderer)
    def stop(*_):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        if os.path.exists(args.socket):
            os.unlink(args.socket)
        server.bind(args.socket)
        os.chmod(args.socket, 0o600)
        server.listen(16)
        try:
            while True:
                conn, _ = server.accept()
                with conn:
                    conn.settimeout(args.timeout)
                    try:
                        request = receive(conn)
                        result = state.request(request['operation'], request['payload'])
                    except Exception as exc:
                        # Return diagnostic context across the IPC boundary, then
                        # stop the failed worker instead of reusing its GPU state.
                        send(conn, {'error': f'{type(exc).__name__}: {exc}'})
                        raise
                    send(conn, result)
        finally:
            state.close()
            renderer.close()
            os.unlink(args.socket)


if __name__ == '__main__':
    main()
