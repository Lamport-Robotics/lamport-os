from importlib import import_module

import numpy as np
import pytest

from lamportos.model import Model
from lamportos.reach import reach

hands = import_module("lamportos.reach")  # the module; the package gives the name to the function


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
    # the last note is where it ended up. A reach that was there after one move does not make another
    assert np.median([miss[-1] for miss, _ in misses]) < 0.0006
    assert max(miss[-1] for miss, _ in misses) < 0.0015


def test_it_can_tell_how_far_off_it_was(misses):
    """What it measures with its own cameras agrees with the simulator."""
    for miss, got in misses:
        assert abs(got.seen[0] - miss[0]) < 0.0008


def test_it_arrives_turned_the_way_it_was_asked(learned):
    """Asked for a point and a turn, it gets both: a hair off without looking, less after a look."""
    body, skeleton = learned
    model, rng = Model(skeleton), np.random.default_rng(5)
    angle = lambda a, b: np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1)))
    for link, point in model.tips():
        chain, now = model.chain(link), body.follow(point, turns=True)
        for _ in range(3):
            pose = model.home.copy()
            pose[chain] += rng.uniform(model.lo[chain], model.hi[chain])  # between ticks: not a pose the motors can hit exactly
            body.put(pose)
            at, turned = now()
            target, turn = at[0].copy(), turned[0].copy()
            body.reset()
            off = []
            note = lambda what: what != "step" and off.append((np.linalg.norm(now()[0][0] - target), angle(turn, now()[1][0])))  # noqa: B023
            reach(body, model, link, point, target, turn=turn, each=note)
            body.reset()
            assert off[0][0] < 0.008 and off[0][1] < 2.5
            assert off[-1][0] < 0.001 and off[-1][1] < 0.5


class Stopping:
    """The arm, with some poses it cannot get into: it stops short of them, as if it had run into itself there."""

    def __init__(self, body, poses, per_tick):
        self.body, self.poses, self.per_tick = body, poses, per_tick

    def __getattr__(self, name):
        return getattr(self.body, name)

    def command(self, ticks):
        if not any((np.abs((ticks - pose) * self.per_tick) < 0.02).all() for pose in self.poses):
            self.body.command(ticks)


def test_when_a_way_ends_inside_the_robot_it_takes_another(learned):
    """A limb with joints to spare has many ways to one point. If the nearest are shut, it finds one that is not."""
    body, skeleton = learned
    model, rng = Model(skeleton), np.random.default_rng(6)
    link, point = model.tips()[0]
    chain, now = model.chain(link), body.follow(point)
    pose = model.home.copy()
    pose[chain] += np.round(rng.uniform(0.3, 0.7, len(chain)) * np.where(rng.random(len(chain)) < 0.5, model.lo[chain], model.hi[chain]))
    body.command(pose)
    target = now()[0].copy()
    body.command(model.home)
    shut = [ticks for ticks, _ in hands._ways(model, link, point, target, body.read(), None)[:3]]
    got = reach(Stopping(body, shut, model.per_tick), model, link, point, target, looks=0)
    there = body.read()
    body.command(model.home)
    assert got.blocked >= 1
    assert all(np.abs((there - s) * model.per_tick).max() >= 0.02 for s in shut)
    assert np.linalg.norm(model.where(link, point, there) - target) < 0.25 * model.grain
