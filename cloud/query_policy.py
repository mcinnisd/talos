"""Query a remote openpi policy server from this machine and time the round trip.

Robot-side stand-in: sends LIBERO-shaped observations (scene + wrist image at
224x224, 8-D state, prompt) the way the SO-101 client will, and reports
end-to-end latency, which includes the network, unlike `infer_ms` on the server.

Needs only openpi-client, which pins numpy<2, so keep it out of the talos venv:

    python3 -m venv /tmp/openpi-client && /tmp/openpi-client/bin/pip install typing_extensions \
        "openpi-client @ git+https://github.com/Physical-Intelligence/openpi@215abfb#subdirectory=packages/openpi-client"

(openpi-client imports typing_extensions without declaring it.)
    /tmp/openpi-client/bin/python cloud/query_policy.py wss://<from `modal run cloud/openpi_modal.py::serve`>
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from openpi_client import websocket_client_policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url", help="wss://... printed by the serve function")
    parser.add_argument("-n", type=int, default=20)
    parser.add_argument("--prompt", default="pick up the red block")
    args = parser.parse_args()

    client = websocket_client_policy.WebsocketClientPolicy(host=args.url)
    print("server metadata:", client.get_server_metadata())

    rng = np.random.default_rng(0)

    def obs():
        return {
            "observation/image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "observation/wrist_image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "observation/state": rng.random(8),
            "prompt": args.prompt,
        }

    out = client.infer(obs())  # warm-up (first call can include JIT on a fresh server)
    print("actions", np.asarray(out["actions"]).shape, "| keys", sorted(out))

    round_trip, server = [], []
    for _ in range(args.n):
        t0 = time.perf_counter()
        out = client.infer(obs())
        round_trip.append(1000 * (time.perf_counter() - t0))
        server.append(out["server_timing"]["infer_ms"])

    rt, sv = np.array(round_trip), np.array(server)
    print(f"round trip ms: median {np.median(rt):.0f}, p90 {np.percentile(rt, 90):.0f}, max {rt.max():.0f}")
    print(f"server infer ms: median {np.median(sv):.0f}  ->  network + serialization ≈ {np.median(rt - sv):.0f} ms")


if __name__ == "__main__":
    main()
