import pytest
from arm import ARM

from lamportos import discover
from lamportos.sim import SimBody


@pytest.fixture(scope="session")
def learned():
    """The small arm and the skeleton discovery made of it. The arm is left in its start pose."""
    body = SimBody(ARM, seed=3, cameras=14, pixels=160)
    return body, discover(body)
