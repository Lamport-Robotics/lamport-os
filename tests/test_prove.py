import copy

import numpy as np

from lamportos.discover import _Eyes
from lamportos.geometry import turn
from lamportos.prove import prove


def again(learned, spoil):
    """The learned skeleton with something put wrong in it, sent through the check in other poses once more."""
    body, skeleton = learned
    joints, said = copy.deepcopy(skeleton.joints), []
    spoil(joints, body.truth())
    prove(_Eyes(body), joints, said.append)
    body.reset()
    return joints, body.truth(), said


def test_a_right_skeleton_is_left_alone(learned):
    _, skeleton = learned
    assert all(j.seen and j.proved and not j.why for j in skeleton.joints)


def test_a_joint_hung_on_the_wrong_part_is_hung_back(learned):
    def spoil(joints, truth):
        elbow = truth["name"].index("elbow")
        joints[elbow].parent = truth["name"].index("turn")  # the elbow rides on the shoulder, not on the turntable

    joints, truth, said = again(learned, spoil)
    elbow = truth["name"].index("elbow")
    assert joints[elbow].seen and joints[elbow].parent == truth["name"].index("shoulder")
    assert any(f"motor {elbow}: rides on" in line for line in said)


def test_a_wrong_axis_does_not_get_through(learned):
    """Mended from another pose or left out and said so, but not kept as it is."""

    def spoil(joints, truth):
        j = joints[truth["name"].index("shoulder")]
        j.axis = turn(np.cross(j.axis, [0.3, 0.5, 0.8]), np.zeros(3), 0.4)[:3, :3] @ j.axis  # 23 degrees off

    joints, truth, said = again(learned, spoil)
    j = joints[truth["name"].index("shoulder")]
    off = np.degrees(np.arccos(np.clip(j.axis @ truth["axis"][j.motor], -1, 1)))
    assert (j.seen and off < 3) or (not j.seen and j.why)
    assert said
    # and nothing that rides on it was moved somewhere else because of it
    assert all(q.parent == truth["parent"][q.motor] for q in joints if q.seen and q.motor != j.motor)


def test_a_joint_mended_from_another_pose_has_its_part_measured_again(learned):
    """A first look poor enough to get the axis wrong got the part wrong with it, and the model files surface by that look."""
    from lamportos.discover import Skeleton
    from lamportos.geometry import screw
    from lamportos.model import Model

    def spoil(joints, truth):
        j = joints[truth["name"].index("shoulder")]
        j.axis = turn(np.cross(j.axis, [0.3, 0.5, 0.8]), np.zeros(3), 0.4)[:3, :3] @ j.axis
        j.T = turn(j.axis, j.point, 0.2 * screw(j.T)[0])  # as a look from too far off has it: a fifth of the way, about the wrong line
        few = np.flatnonzero(j.moved)[::40]
        j.moved = np.zeros_like(j.moved)
        j.moved[few] = True

    joints, truth, said = again(learned, spoil)
    _, skeleton = learned
    j = joints[truth["name"].index("shoulder")]
    assert j.seen and np.degrees(np.arccos(np.clip(j.axis @ truth["axis"][j.motor], -1, 1))) < 3
    assert any(f"motor {j.motor}: what it carries measured again" in line for line in said)
    was = Model(skeleton)
    now = Model(Skeleton(joints, skeleton.cloud, skeleton.grain, skeleton.looks, skeleton.home, skeleton.clock))
    assert (now.link == j.motor).sum() > 0.5 * (was.link == j.motor).sum()


def test_a_slider_on_a_slider_is_hung_where_its_part_was_seen():
    """It moves the same way whichever of the two carries it. Where its part is once both have moved does not."""
    from scipy.spatial import cKDTree

    from lamportos.discover import Joint
    from lamportos.geometry import apply, slide
    from lamportos.prove import _seat

    gx, gy = np.meshgrid(np.arange(0, 0.04, 0.002), np.arange(0, 0.03, 0.002))
    part = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.1)])
    rest = part + [0.3, 0, 0]

    class View:
        focus, near, cloud = None, 0.003, np.vstack([part, rest])

    def slider(motor, axis, parent, carries):
        T = slide(np.array(axis, float), 0.03)
        after = cKDTree(np.vstack([apply(T, part) if carries else part, rest]))
        return Joint(motor, seen=True, kind="slider", axis=np.array(axis, float), point=np.zeros(3), per_tick=1e-4, parent=parent, T=T, eyes=View, after=after)

    def joints():  # the lift is thought to ride on the rail. It rides on the carriage, which rides on the rail
        return [slider(0, [0, 0, 1], 1, True), slider(1, [1, 0, 0], None, False), slider(2, [0, 1, 0], 1, False)]

    def view(lift, rail, carriage):
        truly = slide(np.array([1.0, 0, 0]), rail * 1e-4) @ slide(np.array([0, 1.0, 0]), carriage * 1e-4) @ slide(np.array([0, 0, 1.0]), lift * 1e-4)
        return np.array([lift, rail, carriage], float), cKDTree(np.vstack([apply(truly, part), rest])), 0.003

    seen, said = joints(), []
    _seat(seen, {0: part}, [view(200, 300, 500), view(-100, 600, -400)], {0, 1, 2}, said.append)
    assert seen[0].parent == 2 and len(said) == 1
    seen, said = joints(), []
    _seat(seen, {0: part}, [view(200, 300, 500)], {0, 1, 2}, said.append)  # one pose is not enough to go by
    assert seen[0].parent == 1 and not said
    seen, said = joints(), []
    _seat(seen, {0: part}, [view(200, 300, 0), view(-100, 600, 0)], {0, 1, 2}, said.append)  # the carriage never moved: nothing to tell them by
    assert seen[0].parent == 1 and not said


def test_a_joint_a_little_to_one_side_of_where_the_chain_put_it_is_not_blamed():
    """Far down a chain the line a part turns about is off by what the joints above were off by. The motion is still its own."""
    from lamportos.prove import _aside

    rng = np.random.default_rng(0)
    pts = rng.uniform([-0.02, -0.01, 0], [0.02, 0.01, 0.06], (400, 3))
    up, near = np.array([0.0, 0, 1]), 0.003
    said = turn(up, np.zeros(3), 0.4)
    assert _aside(said, turn(up, np.array([0.006, 0.004, 0]), 0.4), pts, near, travel=0.3)  # the pose carried it 30 cm: 7 mm off is the chain's doing
    assert not _aside(said, turn(up, np.array([0.006, 0.004, 0]), 0.4), pts, near, travel=0.0)  # nothing carried it anywhere
    assert not _aside(said, turn(up, np.array([0.06, 0.04, 0]), 0.4), pts, near, travel=0.3)  # that far off is another joint
    assert not _aside(said, turn(up, np.array([0.006, 0.004, 0]), 0.55), pts, near, travel=0.3)  # it turned further than was said
    assert not _aside(said, turn(np.array([0.0, 0.1, 1]) / np.linalg.norm([0.0, 0.1, 1]), np.array([0.006, 0.004, 0]), 0.4), pts, near, travel=0.3)  # about a line that leans


def test_one_pass_stands_for_a_part_that_rides_on_another_part_of_its_motor(monkeypatch):
    """Its mate is left out of the looks by where the skeleton has it, and what shows through of it goes its own way."""
    import lamportos.prove as proving
    from lamportos.discover import Joint

    def joint(motor, on=None):
        return Joint(motor, seen=True, kind="hinge", axis=np.array([0.0, 0, 1]), point=np.zeros(3), per_tick=1e-3, step=300.0, on=on)

    knuckle = joint(0)
    tip, other = joint(2, on=knuckle), joint(1)
    tip.drive, tip.parent = 0, 0
    marks = {0: [True, True], 1: [False, False, True], 2: [False, False, True]}
    monkeypatch.setattr(proving, "_check", lambda joints, j, test: test)
    state = proving._settle([knuckle, other, tip], marks, {0: [], 1: [], 2: []}, {})
    assert state == {0: "holds", 1: "fails", 2: "holds"}


def test_two_readings_that_lean_apart_do_not_agree_though_the_part_lands_alike():
    """A rod lands in the same place whether or not it also twists about its own length. What hangs on it would not."""
    from lamportos.prove import _apart, _same

    rng = np.random.default_rng(0)
    rod = rng.uniform([0, -0.002, -0.002], [0.25, 0.002, 0.002], (300, 3))  # a slender part, reaching out from the hinge along x
    up, near = np.array([0.0, 0, 1]), 0.003
    first = turn(up, np.zeros(3), 0.5)
    along = first[:3, :3] @ np.array([1.0, 0, 0])  # where the rod points once it has turned
    other = turn(along, np.zeros(3), 0.25) @ first  # the same turn, and a twist about the rod on top
    assert _apart(first, other, rod, near) < 1  # the rod itself lands where it did
    assert _same(first, other, rod, near) >= 1  # and it is another joint all the same: its line leans well away
    assert _same(first, turn(up, np.array([0.0005, 0, 0]), 0.505), rod, near) < 1  # a hair to one side and one in a hundred further: the same
    assert _same(first, turn(up, np.zeros(3), 0.56), rod[rod[:, 0] < 0.02], near) >= 1  # close to the line it hardly shows, and it goes an eighth further for the same ticks


def test_a_fresh_measurement_that_tells_another_story_fails_a_joint_nothing_spoke_for(monkeypatch):
    """Measured from scratch in another pose and found to be something else, with no try that passed: it did not hold."""
    import lamportos.prove as proving
    from lamportos.discover import Joint

    def joint(motor, axis):
        j = Joint(motor, seen=True, kind="hinge", axis=np.array(axis, float), point=np.zeros(3), per_tick=1e-3, step=300.0)
        j.eyes = proving._Near(0.003)
        return j

    first, pose = joint(0, [0, 0, 1]), np.zeros(1)
    rng = np.random.default_rng(1)
    part = {0: rng.uniform(-0.05, 0.05, (200, 3)) + [0.1, 0, 0]}
    monkeypatch.setattr(proving, "_check", lambda joints, j, test: test)
    told = lambda fresh, marks=(): proving._settle([first], {0: list(marks)}, {0: fresh}, part)[0]
    assert told([(pose, joint(0, [0, 0, 1]), True)]) == "holds"
    assert told([(pose, joint(0, [0, 1, 0]), True)]) == "fails"  # from scratch, about another line
    assert told([(pose, joint(0, [0, 1, 0]), False)]) == "open"  # only read off a try: that is not a measurement of its own
    assert told([(pose, joint(0, [0, 1, 0]), True)], marks=[True]) == "holds"  # it passed where it was tried
