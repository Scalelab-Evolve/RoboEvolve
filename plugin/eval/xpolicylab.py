"""Connect to an optional XPolicyLab checkout or an installed client."""

import sys
from importlib import import_module
from pathlib import Path


def connect(*, checkout=None, **connection):
    name = "XPolicyLab.client_server.ws.model_client"
    if checkout:
        root = Path(checkout).expanduser().resolve()
        sys.path.insert(0, str(root))
        try:
            client = import_module(name)
        finally:
            sys.path.remove(str(root))
        # Python may have cached a client from a different checkout.
        if not Path(client.__file__).resolve().is_relative_to(root):
            raise ImportError(f"Expected XPolicyLab under {root}, loaded {client.__file__}")
    else:
        client = import_module(name)
    return client.WsModelClient(**connection)
