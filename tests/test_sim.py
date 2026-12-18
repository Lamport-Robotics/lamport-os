import numpy as np
from arm import ARM
from scipy.spatial import cKDTree

from lamportos.sim import HANDHELD, STEREO, SimBody


def test_the_stereo_camera_is_the_harder_one():
    """Same arm, same place to look at. It cannot come close, so it has fewer pixels on a small part.

    And each time its cameras are moved they end up a little off, so the same
    surface seen from two placements does not quite line up.
    """
    plain, stereo = SimBody(ARM, seed=3), SimBody(ARM, seed=3, camera=STEREO)
    assert np.array_equal(plain.read(), stereo.read())
    whole = plain.see()
    centre, radius = whole[np.argmax(whole[:, 2])], 0.03  # the top of the arm

    def rough(body):
        a, b = body.see(centre, radius), body.see(centre + [0, 0, 0.002], radius)
        return len(a), np.median(cKDTree(b).query(a)[0])

    (many, fine), (few, coarse) = rough(plain), rough(stereo)
    assert few < 0.6 * many
    assert coarse > 2 * fine


def test_carried_by_hand_two_looks_at_the_same_thing_do_not_line_up():
    """Left in place the cameras are off the same way each time. Put down afresh for every look they are not."""
    left, carried = SimBody(ARM, seed=3, camera=STEREO), SimBody(ARM, seed=3, camera=HANDHELD)
    whole = left.see()
    centre, radius = whole[np.argmax(whole[:, 2])], 0.03
    apart = lambda body: np.percentile(cKDTree(body.see(centre, radius)).query(body.see(centre, radius))[0], 90)
    assert apart(carried) > 1.5 * apart(left)


def test_loose_things_stay_out_of_the_way_until_they_are_put_down():
    bare, body = SimBody(ARM, seed=3), SimBody(ARM, seed=3, things=3)
    assert body.things == 3 and np.array_equal(bare.read(), body.read())
    empty = len(body.see())
    assert abs(empty - len(bare.see())) < 0.02 * empty
    cloud = bare.see()
    body.scatter([cloud.mean(0) + [0.25, 0, 0]])
    assert len(body.see()) > 1.02 * empty
    assert not body.touching()
    body.scatter([cloud[np.argmax(cloud[:, 2])]])  # put on the arm itself
    assert body.touching()
