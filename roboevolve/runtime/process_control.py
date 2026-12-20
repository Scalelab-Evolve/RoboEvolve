"""Local JSON control transport. Native handles never cross process boundaries."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import socketserver
import threading

MAX_MESSAGE = 8 * 1024 * 1024


def request(address, payload, *, timeout=120):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(str(address))
        connection.sendall(json.dumps(payload).encode() + b'\n')
        stream = connection.makefile('rb')
        line = stream.readline(MAX_MESSAGE + 1)
        if not line:
            raise ConnectionError('Worker disconnected before replying')
        if len(line) > MAX_MESSAGE:
            raise RuntimeError('Worker response exceeded transport limit')
        result = json.loads(line)
        if not result.get('ok'):
            raise RuntimeError(result.get('error', 'Remote operation failed'))
        return result['result']


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, address, dispatch):
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                try:
                    line = self.rfile.readline(MAX_MESSAGE + 1)
                    if len(line) > MAX_MESSAGE:
                        raise ValueError('Request exceeded transport limit')
                    result = {'ok': True, 'result': dispatch(json.loads(line))}
                except Exception as exc:
                    result = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
                try:
                    self.wfile.write(json.dumps(result).encode() + b'\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass
        self.path = Path(address)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Do not unlink a potentially live daemon's socket.
        super().__init__(str(self.path), Handler)
        os.chmod(self.path, 0o600)

    def start(self):
        thread = threading.Thread(target=self.serve_forever, daemon=True)
        thread.start()
        return thread

    def server_close(self):
        super().server_close()
        self.path.unlink(missing_ok=True)
