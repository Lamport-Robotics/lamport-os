import numpy as np
import pytest

from lamportos.model import Model
from lamportos.reach import reach


@pytest.fixture(scope="module")
def misses(learned):
    """Send each fingertip to a few points it is only shown, and note the miss after every move."""
    body, skeleton = learned
    model, rng, out = Model(skeleton), np.random.default_rng(4), []
    for link, point in model.tips():
        chain, now = model.chain(link), body.follow(point)
        for _ in range(4):
            pose = model.home.copy()
            pose[chain] += np.round(rng.uniform(model.lo[chain], model.hi[chain]))
            body.command(pose)
            target = now()[0].copy()
            body.command(model.home)
            miss = []
            note = lambda what: what != "step" and miss.append(np.linalg.norm(now()[0] - target))  # noqa: B023
            got = reach(body, model, link, point, target, each=note)
            body.command(model.home)
            out.append((miss, got))
    return out


def test_it_gets_there_without_looking(misses):
    assert max(miss[0] for miss, _ in misses) < 0.008


def test_a_look_brings_it_closer(misses):
    assert np.median([miss[1] for miss, _ in misses]) < 0.0006
    assert max(miss[1] for miss, _ in misses) < 0.0015


def test_it_can_tell_how_far_off_it_was(misses):
    """What it measures with its own cameras agrees with the simulator."""
    for miss, got in misses:
        assert abs(got.seen[0] - miss[0]) < 0.0008
