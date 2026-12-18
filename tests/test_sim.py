import numpy as np
from arm import ARM
from scipy.spatial import cKDTree

from lamportos.sim import STEREO, SimBody


def test_the_stereo_camera_is_the_harder_one():
    """Same arm, same place to look at. It cannot come close, so it has fewer pixels on a small part and they are rougher."""
    plain, stereo = SimBody(ARM, seed=3), SimBody(ARM, seed=3, camera=STEREO)
    assert np.array_equal(plain.read(), stereo.read())
    whole = plain.see()
    centre, radius = whole[np.argmax(whole[:, 2])], 0.03  # the top of the arm

    def rough(body):
        a, b = body.see(centre, radius), body.see(centre, radius)
        return len(a), np.percentile(cKDTree(b).query(a)[0], 90)

    (many, fine), (few, coarse) = rough(plain), rough(stereo)
    assert few < 0.6 * many
    assert coarse > 2 * fine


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
