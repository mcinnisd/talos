import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim import so101  # noqa: E402


def _load(mjcf, urdf):
    import mujoco
    import pinocchio as pin

    return mujoco.MjModel.from_xml_path(str(mjcf)), pin.buildModelFromUrdf(str(urdf))


@pytest.fixture(scope="session", params=["base", "camera"])
def models(request):
    """(MuJoCo model, Pinocchio model) for the bare arm and the wrist-camera arm."""
    try:
        so101.model_dir()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    if request.param == "base":
        return _load(so101.scene_path(), so101.urdf_path())
    return _load(so101.camera_mjcf_path(), so101.camera_urdf_path())


@pytest.fixture(scope="session")
def scene_model():
    """Your local scene.xml (where the week 01 virtual camera goes)."""
    try:
        return _load(so101.scene_path(), so101.urdf_path())[0]
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
