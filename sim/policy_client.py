"""Minimal client for openpi's websocket policy server (no openpi-client dependency).

openpi-client pins numpy<2, which clashes with this repo's MuJoCo/Pinocchio venv.
The protocol is small: on connect the server sends its metadata; then each
request is an observation dict and each reply is {"actions": (H, D), ...}, all
msgpack-encoded with NumPy arrays packed as {__ndarray__, data, dtype, shape}.
Mirrors openpi_client/msgpack_numpy.py and websocket_client_policy.py.
"""

from __future__ import annotations

import functools

import msgpack
import numpy as np
from websockets.sync.client import connect


def _pack_array(obj):
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


_packb = functools.partial(msgpack.packb, default=_pack_array)
_unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)


class PolicyClient:
    def __init__(self, url: str):
        """url: ws://host:port or wss://... (e.g. the POLICY_URL a Modal serve function prints)."""
        # No keepalive pings: openpi's server runs inference (and its ~40 s first-call JIT
        # compile) inside its event loop, so it can't answer pings meanwhile and the
        # connection would be dropped. openpi's own client doesn't ping either.
        self._ws = connect(url, compression=None, max_size=None, open_timeout=60, ping_interval=None)
        self.metadata = _unpackb(self._ws.recv())

    def infer(self, obs: dict) -> dict:
        self._ws.send(_packb(obs))
        reply = self._ws.recv()
        if isinstance(reply, str):  # the server sends a traceback string on errors
            raise RuntimeError(f"policy server error:\n{reply}")
        return _unpackb(reply)

    def close(self) -> None:
        self._ws.close()
