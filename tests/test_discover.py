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
    """A body where one motor is caught a little way from home, the first few times it is sent there."""

    def __init__(self, body, motor, times):
        self.body, self.motor, self.times, self.home = body, motor, times, body.read()
        self.motors, self.read, self.see = body.motors, body.read, body.see

    def command(self, ticks):
        ticks, was = np.asarray(ticks, float).copy(), self.body.read()
        out = was[self.motor] - self.home[self.motor]
        if self.times and np.array_equal(ticks, self.home) and abs(out) > 2:
            self.times -= 1
            ticks[self.motor] += np.sign(out) * 30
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


def sheet(x, y, z=0.0, step=0.002):
    """A flat patch of points, x and y given as (from, to)."""
    gx, gy = np.meshgrid(np.arange(*x, step), np.arange(*y, step))
    return np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)])


class View:
    """What discovery keeps of a look: the points, and how close two looks at a still surface come out."""

    def __init__(self, cloud, near=0.003):
        self.cloud, self.near, self.focus = cloud, near, None


def test_a_stray_point_does_not_decide_where_to_look():
    from lamportos.discover import _clump

    part = sheet((0.50, 0.53), (0.20, 0.22))
    strays = np.array([[0.0, 0.0, 0.0], [1.0, 0.3, 0.2], [0.2, 0.9, 0.5]])
    got = _clump(np.vstack([strays, part]), 0.009)
    assert len(got) == len(part) and np.abs(got - got.mean(0)).max() < 0.03


def test_points_scattered_over_the_robot_do_not_pass_for_one_wide_part():
    """From afar a finger is a few dozen points, and as many stray ones turn up all over. Together they are no part a yard across."""
    from lamportos.discover import _target
    from lamportos.geometry import slide

    finger = sheet((0.50, 0.53), (0.20, 0.22))
    rng = np.random.default_rng(0)
    strays = rng.uniform(-0.4, 0.4, (len(finger), 3))
    view = View(np.vstack([strays, finger]), near=0.009)
    view.grain = 0.006
    fit = dict(T=slide(np.array([0.0, 0, 1.0]), 0.02), moved=np.ones(len(view.cloud), bool), far=0.02)  # it went two scatters far
    centre, radius = _target(view, fit, np.zeros((0, 3)))  # a closer look, at the finger
    assert np.linalg.norm(centre - np.array([0.515, 0.21, 0.01])) < 0.02 and radius < 0.1
    wide = np.vstack([sheet((-0.4, 0.4), (-0.2, 0.2), step=0.01), finger])  # a part that size, all of a piece, is measured well from here
    view = View(wide, near=0.009)
    view.grain = 0.006
    assert _target(view, dict(T=fit["T"], moved=np.arange(len(wide)) < len(wide) - len(finger), far=0.02), np.zeros((0, 3))) is None


def test_what_is_seen_back_in_its_place_was_not_carried():
    """A part slides over its neighbour and hides a strip of it. Half way there the strip was still in view."""
    from scipy.spatial import cKDTree

    from lamportos.discover import _stayed
    from lamportos.geometry import apply, slide

    part = sheet((0.0, 0.06), (0.0, 0.03))
    strip = sheet((0.10, 0.14), (0.0, 0.03), z=-0.004)  # where the part ends up, just under it
    cloud = np.vstack([part, strip])
    T = slide(np.array([1.0, 0, 0]), 0.10)
    half = np.vstack([apply(slide(np.array([1.0, 0, 0]), 0.05), part), strip])
    fit = dict(T=T, moved=np.ones(len(cloud), bool), slides=True, ticks=200.0)  # the strip was hidden, and taken for gone
    still = _stayed(View(cloud), fit, [(100.0, cKDTree(half))])
    assert not still[: len(part)].any()
    assert still[len(part) :].all()


def test_a_joint_measured_with_others_held_aside_does_not_claim_them():
    """What was moved out of its way was not in its view. It cannot say that it carries it, or that it does not."""
    from scipy.spatial import cKDTree

    from lamportos.discover import Joint, _verdict
    from lamportos.geometry import apply, slide

    part = sheet((0.0, 0.06), (0.0, 0.03))
    rest = sheet((0.08, 0.14), (0.04, 0.07))
    aside = sheet((0.0, 0.06), (0.04, 0.07))  # in the start pose this lay beside the part
    T = slide(np.array([1.0, 0, 0]), 0.08)
    j = Joint(0, seen=True, kind="slider", T=T, eyes=View(np.vstack([part, rest])), after=cKDTree(np.vstack([apply(T, part), rest])), pose={1: 300.0})
    yes, no = _verdict(j, np.vstack([part, rest, aside]))
    a, b = len(part), len(part) + len(rest)
    assert yes[:a].all() and no[a:b].all()
    assert not yes[b:].any() and not no[b:].any()
    j.pose = {}  # without that, gone from its place and a surface where the motion would put it reads as carried
    yes, no = _verdict(j, np.vstack([part, rest, aside]))
    assert yes[b:].all()


def test_joints_riding_on_each_other_in_a_ring_can_still_be_asked_whose_a_point_is():
    """Ordering can leave three joints each riding on the next. Proving mends that, and asks this first."""
    from scipy.spatial import cKDTree

    from lamportos.discover import Joint, Skeleton
    from lamportos.geometry import apply, slide

    part = sheet((0.0, 0.06), (0.0, 0.03))
    rest = sheet((0.08, 0.14), (0.04, 0.07))
    T = slide(np.array([1.0, 0, 0]), 0.08)
    cloud = np.vstack([part, rest])
    after = cKDTree(np.vstack([apply(T, part), rest]))
    joints = [Joint(m, seen=True, kind="slider", T=T, eyes=View(cloud), after=after, parent=(m + 1) % 3) for m in range(3)]
    label = Skeleton(joints, cloud, 0.001).links()
    assert (label[: len(part)] >= 0).all()
    assert (label[len(part) :] == -1).all()



def _finger(rng):
    """A palm and a finger of two bones as points, the second bone geared to the first: one motor curls both."""
    from lamportos.geometry import apply, turn

    def box(lo, hi, count):  # points on the faces of a box
        lo, hi = np.array(lo, float), np.array(hi, float)
        pts = rng.uniform(lo, hi, (count, 3))
        face = rng.integers(0, 3, count)
        pts[np.arange(count), face] = np.where(rng.random(count) < 0.5, lo[face], hi[face])
        return pts

    palm = box([-0.06, -0.02, -0.01], [-0.004, 0.02, 0.01], 3000)
    bone = box([0.0, -0.006, -0.008], [0.028, 0.006, 0.008], 3000)
    tip = box([0.03, -0.005, -0.007], [0.055, 0.005, 0.007], 3000)
    up, knuckle, per = np.array([0.0, 0, 1]), np.array([0.03, 0, 0]), 1e-3

    def look(at, with_bone=True):
        """What is seen with the motor at this many ticks."""
        there = turn(up, np.zeros(3), at * per)
        now = np.vstack([palm] + [apply(there, bone)] * with_bone + [apply(there @ turn(up, knuckle, at * per), tip)])
        return now + rng.normal(0, 0.0001, now.shape)

    return palm, bone, tip, up, knuckle, per, look


def test_a_part_riding_on_another_is_measured_again_with_the_motor_sent_further():
    """Its turn on its carrier was read out of a tenth of a radian. Half a radian says which way the line points."""
    from lamportos.discover import Joint, _further
    from lamportos.geometry import turn

    palm, bone, tip, up, knuckle, per, look = _finger(np.random.default_rng(0))
    cloud = np.vstack([palm, bone, tip])
    lean = turn(np.array([1.0, 0, 0]), np.zeros(3), np.radians(3))[:3, :3] @ up  # the line as the first measurement had it

    class View:
        focus, near, grain = None, 0.0008, 0.0005

    View.cloud = cloud
    is_bone, is_tip = (np.arange(len(cloud)) // 3000 == k for k in (1, 2))
    first = Joint(0, seen=True, kind="hinge", axis=up, point=np.zeros(3), per_tick=per, step=150.0, eyes=View, moved=is_bone, hi=600.0)
    first.T = first.motion(150.0)
    second = Joint(1, seen=True, kind="hinge", axis=lean, point=knuckle, per_tick=1.02 * per, step=150.0, eyes=View, moved=is_tip, hi=600.0, drive=0, on=first, parent=0)

    class Eyes:
        near = View.near

        def go(self, offsets):
            self.at = float(offsets.get(0, 0.0))
            return np.array([self.at, self.at])

        def see(self, focus=None):
            return look(self.at)

    _further(Eyes(), second)
    off = knuckle - second.point
    assert second.axis @ up > np.cos(np.radians(0.5))
    assert np.linalg.norm(off - (off @ second.axis) * second.axis) < 0.0003
    assert abs(second.per_tick / per - 1) < 0.005
    # one that cannot go further than it was measured at is left as it was
    second.axis, second.per_tick, second.hi = lean, 1.02 * per, 200.0
    _further(Eyes(), second)
    assert second.axis @ lean > 1 - 1e-12 and second.per_tick == 1.02 * per


def test_a_part_that_goes_further_than_the_first_is_looked_for_at_a_smaller_step():
    """With the first bone at half a radian the second is out of reach at any step meant for a part geared like the first."""
    from lamportos.discover import Joint, _stirs

    palm, bone, tip, up, _, per, look = _finger(np.random.default_rng(0))

    class Bone:
        cloud, near = bone, 0.0008

    first = Joint(0, seen=True, kind="hinge", axis=up, point=np.zeros(3), per_tick=per, step=560.0, eyes=Bone, moved=np.ones(len(bone), bool))
    first.T = first.motion(first.step)

    class Eyes:  # the view the first bone is left out of
        near, grain, floor, focus, slack = 0.0008, 0.0005, 0, None, 0.0
        cloud = np.vstack([palm, tip])
        went = []

        def go(self, offsets):
            self.at = float(offsets.get(0, 0.0))
            self.went += [self.at] if self.at else []
            return np.array([self.at])

        def see(self, focus=None):
            return look(self.at, with_bone=False)

    eyes = Eyes()
    eyes.top = eyes
    assert _stirs(eyes, first)
    assert len(eyes.went) == 2 and abs(eyes.went[1] / eyes.went[0] - 1 / 3) < 0.01


def test_a_limb_turned_about_its_own_length_is_measured_again_further_round():
    """An arm hanging straight at the side of a trunk: the first joint turns it about its own length."""
    from arm import STRAIGHT

    from lamportos import discover

    body = SimBody(STRAIGHT, seed=7, cameras=14, pixels=160)
    said = []
    skeleton = discover(body, say=said.append, prove=False)
    truth = body.truth()
    twist = truth["name"].index("twist")
    j = skeleton.joints[twist]
    assert sum(f"motor {twist}: its part hardly went anywhere" in line for line in said) == 1
    # read off the look at the whole robot it came out a centimetre to one side and six per cent fast
    off = truth["point"][twist] - j.point
    assert j.kind == "hinge" and j.axis @ truth["axis"][twist] > np.cos(np.radians(0.3))
    assert np.linalg.norm(off - (off @ j.axis) * j.axis) < 0.001
    assert abs(j.per_tick / truth["per_tick"][twist] - 1) < 0.005
