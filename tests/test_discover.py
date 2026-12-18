import numpy as np
import pytest
from arm import ARM

from lamportos.sim import SimBody


@pytest.fixture(scope="module")
def run(learned):
    body, skeleton = learned
    return skeleton, body.truth()


def test_every_motor_is_found(run):
    skeleton, truth = run
    assert all(j.seen for j in skeleton.joints)


def test_who_rides_on_whom(run):
    skeleton, truth = run
    assert [j.parent for j in skeleton.joints] == truth["parent"]


def test_hinges_and_sliders_are_told_apart(run):
    skeleton, truth = run
    assert [j.kind == "hinge" for j in skeleton.joints] == list(truth["hinge"])


def test_axes_and_units(run):
    skeleton, truth = run
    for j in skeleton.joints:
        i = j.motor
        angle = np.degrees(np.arccos(np.clip(j.axis @ truth["axis"][i], -1, 1)))
        assert angle < 3, (truth["name"][i], angle)
        assert abs(j.per_tick / truth["per_tick"][i] - 1) < 0.03, truth["name"][i]
        if j.kind == "hinge":
            off = truth["point"][i] - j.point
            assert np.linalg.norm(off - (off @ j.axis) * j.axis) < 0.004, truth["name"][i]


def test_travel_comes_from_the_encoder(run):
    skeleton, truth = run
    for j in skeleton.joints:
        lo, hi = sorted((truth["lo"][j.motor], truth["hi"][j.motor]))
        assert lo - 1 <= j.lo <= 0 <= j.hi <= hi + 1


def test_the_body_gives_nothing_away():
    """Two bodies built from the same model disagree on order, sign and scale."""
    a, b = SimBody(ARM, seed=1, cameras=2, pixels=8), SimBody(ARM, seed=2, cameras=2, pixels=8)
    assert a.truth()["name"] != b.truth()["name"]
    assert not np.allclose(a.read(), b.read())


class Catching:
    """A body where one motor stops short on its way home, the first few times it comes back."""

    def __init__(self, body, motor, times):
        self.body, self.motor, self.times, self.home = body, motor, times, body.read()
        self.motors, self.read, self.see = body.motors, body.read, body.see

    def command(self, ticks):
        ticks, was = np.asarray(ticks, float).copy(), self.body.read()
        out = was[self.motor] - self.home[self.motor]
        if self.times and np.array_equal(ticks, self.home) and abs(out) > 2:
            self.times -= 1
            ticks[self.motor] += np.round(0.3 * out)
        self.body.command(ticks)


@pytest.mark.parametrize("times, astray", [(1, 0), (2, 0), (99, 1)])
def test_it_notices_when_it_is_not_back_at_the_start(times, astray):
    from lamportos.discover import _Eyes

    body = Catching(SimBody(ARM, seed=3, cameras=6, pixels=64), 2, times)
    eyes = _Eyes(body)
    eyes.go({2: 200})
    off = eyes.go({})
    assert eyes.caught == 1 and eyes.astray == astray
    assert (np.abs(off).max() < 2) == (not astray)
