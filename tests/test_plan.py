import numpy as np
import pytest
from arm import ARM

from lamportos.model import Model
from lamportos.plan import Room
from lamportos.reach import reach
from lamportos.sim import SimBody


@pytest.fixture(scope="module")
def cluttered(learned):
    """The same arm with loose things to put around it. What was learned without them still holds."""
    _, skeleton = learned
    return SimBody(ARM, seed=3, cameras=14, pixels=160, things=3), Model(skeleton)


def blocked(body, model, link, point, rng):
    """A target for a limb, with a ball put down on the straight way there. Clear at both ends."""
    chain, now = model.chain(link), body.follow(point)
    for _ in range(40):
        body.scatter([])
        body.reset()
        pose = model.home.copy()
        pose[chain] += np.round(rng.uniform(model.lo[chain], model.hi[chain]))
        body.command(pose)
        if np.abs(body.read() - pose).max() > 1:
            continue
        target = now()[0].copy()
        body.put(model.home + (pose - model.home) * 0.5)
        ball = [now()[0].copy()]
        body.scatter(ball)
        ends = []
        for end in (pose, model.home):
            body.put(end)
            ends.append(body.touching())
        body.reset()
        if not any(ends):
            return target, pose
    raise AssertionError("no such target")


def test_it_goes_round_what_is_in_the_way(cluttered):
    body, model = cluttered
    rng, got_there = np.random.default_rng(2), 0
    link, point = max(model.tips(), key=lambda tip: len(model.chain(tip[0])))
    now = body.follow(point)
    for _ in range(4):
        target, _ = blocked(body, model, link, point, rng)
        before = body.knocks["things"]
        got = reach(body, model, link, point, target)
        assert got.things > 0  # it saw the ball
        assert body.knocks["things"] == before  # and never ran into it
        got_there += got.arrived and np.linalg.norm(now()[0] - target) < 0.002
    body.scatter([])
    body.reset()
    assert got_there >= 3


def test_the_straight_way_is_blocked_and_the_planned_one_is_not(cluttered):
    """The planner's own idea of free and blocked, checked against the simulator."""
    body, model = cluttered
    rng = np.random.default_rng(5)
    link, point = max(model.tips(), key=lambda tip: len(model.chain(tip[0])))
    target, pose = blocked(body, model, link, point, rng)
    from lamportos.reach import look_out

    things = look_out(body, model, link, model.home, [pose])
    room = Room(model, link, model.home, things)
    room._ends = []
    assert not room.line(model.home, pose)
    path = room.path(model.home, pose)
    assert path is not None and len(path) > 1
    # every pose on the planned way is free in the simulator too
    at = model.home
    for stop in path:
        for share in np.linspace(0, 1, 30)[1:]:
            body.put(at + (stop - at) * share)
            assert not body.touching()
        at = stop
    body.scatter([])
    body.reset()


def test_of_several_places_to_end_up_it_takes_one_it_can_get_to(cluttered):
    body, model = cluttered
    rng = np.random.default_rng(5)
    link, point = max(model.tips(), key=lambda tip: len(model.chain(tip[0])))
    target, pose = blocked(body, model, link, point, rng)
    from lamportos.reach import look_out

    things = look_out(body, model, link, model.home, [pose])
    room = Room(model, link, model.home, things)
    inside = np.round(model.home + (pose - model.home) * 0.5)  # where the ball is
    assert not room.clear(inside)
    assert room.path(model.home, [inside]) is None
    path = room.path(model.home, [inside, pose])
    assert path is not None and np.array_equal(path[-1], pose)
    body.scatter([])
    body.reset()


def beside(body, model, link, point):
    """A ball put down against the end of a limb in the start pose: as near as it gets without touching."""
    now = body.follow(point)
    body.scatter([])
    body.reset()
    tip = now()[0].copy()
    out = tip - model.cloud[model.link == link].mean(0)
    out /= np.linalg.norm(out)
    for far in np.arange(0, 0.3, 0.002):
        body.scatter([tip + out * far])
        body.reset()
        if not body.touching():
            return tip + out * far
    raise AssertionError("no room for a ball")


def test_a_thing_that_lies_against_the_robot_is_still_a_thing(cluttered):
    body, model = cluttered
    link, point = max(model.tips(), key=lambda tip: len(model.chain(tip[0])))
    ball = beside(body, model, link, point)
    from lamportos.reach import look_out

    things = look_out(body, model, link, model.home, [model.home])
    assert len(things) > 20
    assert np.median(np.linalg.norm(things - ball, axis=1)) < 0.1 * np.ptp(model.cloud, 0).max()  # and it is the ball
    assert not len(look_out(body, model, link, model.home, [model.home], True))  # in a hand it would come along
    body.scatter([])
    body.reset()


def test_with_nothing_around_no_side_of_the_robot_is_taken_for_a_thing(cluttered):
    body, model = cluttered
    rng = np.random.default_rng(4)
    link, point = max(model.tips(), key=lambda tip: len(model.chain(tip[0])))
    chain = model.chain(link)
    from lamportos.reach import look_out

    body.scatter([])
    for _ in range(4):
        body.reset()
        pose = model.home.copy()
        pose[chain] += np.round(0.8 * rng.uniform(model.lo[chain], model.hi[chain]))
        body.command(pose)
        assert not len(look_out(body, model, link, body.read(), [model.home]))
    body.reset()
