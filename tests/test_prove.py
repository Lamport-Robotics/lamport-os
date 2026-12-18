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
