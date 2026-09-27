import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim import so101  # noqa: E402


def _load(camera):
    import pinocchio as pin

    urdf = so101.urdf_path(camera=camera)
    return so101.load_scene(camera=camera), pin.buildModelFromUrdf(str(urdf))


@pytest.fixture(scope="session", params=["camera", "base"])
def models(request):
    """(MuJoCo model, Pinocchio model) for the wrist-camera arm and the bare arm."""
    try:
        so101.model_dir()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    return _load(camera=request.param == "camera")


@pytest.fixture(scope="session")
def scene_model():
    """The default (wrist-camera) scene, where your week 01 virtual camera goes."""
    try:
        return so101.load_scene()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
