"""Length-framed, CPU-only messages over a local socket; never spool tensors."""
import io
import torch


def send(connection, value):
    buffer = io.BytesIO()
    torch.save(value, buffer)
    connection.send_bytes(buffer.getbuffer())


def receive(connection):
    return torch.load(io.BytesIO(connection.recv_bytes()), map_location='cpu', weights_only=True)
