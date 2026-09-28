"""openpi on Modal: load a pretrained π checkpoint on a cloud GPU and probe its I/O.

    source .venv/bin/activate
    modal run cloud/openpi_modal.py                       # pi05_libero, 10 timed calls
    modal run cloud/openpi_modal.py --config pi0_libero   # any config with a public checkpoint

LIBERO is the closest public setup to the SO-101: one arm, a scene camera plus a
wrist camera, a joint-state vector. Checkpoints download once into the
`openpi-cache` Volume. Billing is per second against Modal's $30/month Starter
credit; an L4 is about $0.80/hour.
"""

from __future__ import annotations

import modal

OPENPI_REPO = "https://github.com/Physical-Intelligence/openpi.git"
OPENPI_COMMIT = "215abfb"  # 2026-08-24; bump deliberately
CACHE = "/cache"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "git-lfs", "build-essential", "ffmpeg")
    .pip_install("uv")
    .env({"GIT_LFS_SKIP_SMUDGE": "1", "OPENPI_DATA_HOME": CACHE})
    .run_commands(
        f"git clone {OPENPI_REPO} /openpi && cd /openpi && git checkout {OPENPI_COMMIT}",
        # Install exactly what openpi's lockfile pins (including its uv overrides)
        # into the system interpreter, which is the one Modal runs functions with.
        "cd /openpi && uv export --frozen --no-dev --no-hashes --no-emit-workspace -o /tmp/req.txt",
        "uv pip install --system -r /tmp/req.txt",
        "cd /openpi && uv pip install --system --no-deps -e . -e packages/openpi-client",
    )
)

app = modal.App("talos-openpi", image=image)
cache = modal.Volume.from_name("openpi-cache", create_if_missing=True)


def _describe(tree, prefix=""):
    """Flatten a nested dict of arrays into {key: (shape, dtype)} for printing."""
    import numpy as np

    out = {}
    for k, v in tree.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_describe(v, key + "/"))
        elif isinstance(v, str):
            out[key] = f"str {v!r}"
        else:
            a = np.asarray(v)
            out[key] = f"{a.shape} {a.dtype}"
    return out


@app.function(gpu="L4", volumes={CACHE: cache}, timeout=60 * 40)
def probe(config: str = "pi05_libero", n: int = 10) -> dict:
    import time

    import numpy as np
    from openpi.policies import aloha_policy, droid_policy, libero_policy
    from openpi.policies import policy_config
    from openpi.shared import download
    from openpi.training import config as _config

    examples = {
        "libero": libero_policy.make_libero_example,
        "droid": droid_policy.make_droid_example,
        "aloha": aloha_policy.make_aloha_example,
    }
    make_example = next(f for name, f in examples.items() if name in config)

    t0 = time.perf_counter()
    ckpt = download.maybe_download(f"gs://openpi-assets/checkpoints/{config}")
    cache.commit()
    t_download = time.perf_counter() - t0

    t0 = time.perf_counter()
    policy = policy_config.create_trained_policy(_config.get_config(config), ckpt)
    t_load = time.perf_counter() - t0

    example = make_example()
    t0 = time.perf_counter()
    out = policy.infer(example)
    t_first = time.perf_counter() - t0  # includes JIT compile

    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        out = policy.infer(make_example())
        times.append(time.perf_counter() - t0)

    actions = np.asarray(out["actions"])
    return {
        "config": config,
        "inputs": _describe(example),
        "outputs": _describe(out),
        "action_chunk": f"{actions.shape[0]} steps x {actions.shape[1]} dims",
        "first_action": np.round(actions[0], 3).tolist(),
        "download_s": round(t_download, 1),
        "load_s": round(t_load, 1),
        "first_infer_s": round(t_first, 2),
        "infer_ms_median": round(1000 * float(np.median(times)), 1),
        "infer_ms_max": round(1000 * float(np.max(times)), 1),
    }


@app.function(gpu="L4", volumes={CACHE: cache}, timeout=60 * 60)
def serve(config: str = "pi05_libero", minutes: int = 10) -> None:
    """Serve the policy over a websocket (openpi's protocol) through a public Modal tunnel.

    Prints a wss:// URL for cloud/query_policy.py. Billing runs until `minutes` elapse,
    so keep it short. Ctrl-C on the local `modal run` stops it; if that process dies
    another way, run `modal app list` and `modal app stop -y <app id>`.
    """
    import threading
    import time

    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server
    from openpi.shared import download
    from openpi.training import config as _config

    ckpt = download.maybe_download(f"gs://openpi-assets/checkpoints/{config}")
    policy = policy_config.create_trained_policy(_config.get_config(config), ckpt)
    server = websocket_policy_server.WebsocketPolicyServer(policy, port=8000, metadata=policy.metadata)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    with modal.forward(8000) as tunnel:
        print(f"POLICY_URL wss://{tunnel.url.removeprefix('https://')}", flush=True)
        time.sleep(60 * minutes)


@app.local_entrypoint()
def main(config: str = "pi05_libero", n: int = 10):
    import json

    print(json.dumps(probe.remote(config, n), indent=2))
