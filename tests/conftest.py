import pytest
from arm import ARM

from lamportos import discover
from lamportos.sim import SimBody


@pytest.fixture(scope="session")
def learned():
    """The small arm and the skeleton discovery made of it. The arm is left in its start pose."""
    body = SimBody(ARM, seed=3, cameras=14, pixels=160)
    return body, discover(body)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Looking for robots on the network this happens to run on is not for a test to do."""
    from lamportos import bridged

    monkeypatch.setattr(bridged, "_neighbours", list)
