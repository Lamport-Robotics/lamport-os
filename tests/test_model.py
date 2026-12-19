import numpy as np
import pytest
from scipy.spatial import cKDTree

from lamportos.model import Model


@pytest.fixture(scope="module")
def arm(learned):
    body, skeleton = learned
    return body, Model(skeleton)


def poses(model, chain, count, seed):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        ticks = model.home.copy()
        ticks[chain] += np.round(rng.uniform(model.lo[chain], model.hi[chain]))
        yield ticks


def test_both_fingers_are_limbs(arm):
    body, model = arm
    truth = body.truth()
    assert sorted(truth["name"][link] for link, _ in model.tips()) == ["slide", "swing"]


def test_it_knows_where_its_fingertips_are(arm):
    body, model = arm
    for link, point in model.tips():
        now, off = body.follow(point), []
        for ticks in poses(model, model.chain(link), 12, link):
            body.command(ticks)
            off.append(np.linalg.norm(model.where(link, point, body.read()) - now()[0]))
        body.command(model.home)
        assert np.median(off) < 0.002 and max(off) < 0.008, off


def test_the_whole_surface_follows(arm):
    body, model = arm
    ticks = next(poses(model, np.flatnonzero(model.known), 1, 5))
    body.command(ticks)
    guess, real = model.shape(body.read()), body.see()
    body.command(model.home)
    assert (cKDTree(real).query(guess)[0] < 2 * model.grain).mean() > 0.9


def test_motors_get_whole_ticks_inside_their_travel(arm):
    body, model = arm
    link, point = model.tips()[0]
    for ticks, _ in model.ways(link, point, point + [0.0, 0.03, -0.05]):
        move = ticks - model.home
        assert np.array_equal(move, np.round(move))
        assert (move >= model.lo - 1e-9).all() and (move <= model.hi + 1e-9).all()


def test_a_motor_is_counted_by_the_part_it_was_measured_on(arm, tmp_path):
    body, model = arm
    link, point = model.tips()[0]
    target = model.where(link, point, next(poses(model, model.chain(link), 1, 5)))
    model.save(tmp_path / "arm.npz")
    odd = Model.load(tmp_path / "arm.npz")
    first, n = odd.chain(link)[0], len(odd.drive)
    # one motor pulling on two parts, and the part of its own never measured: the other one stands in for it
    for name in ("known", "hinge", "axis", "point", "per_tick", "lo", "hi", "parent", "drive", "home", "firm", "fine"):
        was = np.asarray(getattr(odd, name))
        if was.ndim and len(was) == n:
            setattr(odd, name, np.concatenate([was, was[first : first + 1]]))
    odd.drive[n], odd.per_tick[first], odd.known[first] = first, 0.0, False
    odd.lo[first] = odd.hi[first] = 0
    odd.parent[odd.parent == first] = n
    odd.link[odd.link == first] = n
    odd._sort()
    assert odd._lead([first]) == [n]
    ticks, miss = odd.ways(n if link == first else link, point, target)[0]
    assert np.isfinite(ticks).all() and miss < 1e-3 and ticks[first] != odd.home[first]
    # with nothing to count that motor by it has no travel: it stays, and the miss says how far off that leaves the limb
    odd.per_tick[n] = 0.0
    ticks, miss = odd.ways(n if link == first else link, point, target)[0]
    assert np.isfinite(ticks).all() and np.isfinite(miss) and ticks[first] == odd.home[first]


def test_a_saved_model_comes_back_the_same(arm, tmp_path):
    body, model = arm
    model.save(tmp_path / "arm.npz")
    back = Model.load(tmp_path / "arm.npz")
    link, point = model.tips()[0]
    ticks = next(poses(model, model.chain(link), 1, 9))
    assert np.allclose(back.where(link, point, ticks), model.where(link, point, ticks))
    assert back.chain(link) == model.chain(link)


def test_the_end_of_a_limb_is_not_picked_on_a_face_it_slid_over():
    """A finger slides along a rail and hides a strip of it. The strip went missing where the finger
    went and there is rail where it would have gone, so it is filed under the finger. Not as its end."""
    from scipy.spatial import cKDTree

    from lamportos.discover import Joint, Skeleton
    from lamportos.geometry import apply, slide

    def sheet(x, y, z, step=0.002):
        gx, gy = np.meshgrid(np.arange(*x, step), np.arange(*y, step))
        return np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)])

    class View:
        focus, near, grain = None, 0.003, 0.002

    rail = sheet((0.0, 0.20), (0.0, 0.03), 0.0)
    finger = sheet((0.02, 0.04), (0.0, 0.03), 0.02)  # its top, two centimetres above the rail
    hidden = (rail[:, 0] > 0.06) & (rail[:, 0] < 0.08)  # the rail under where the finger ends up
    T = slide(np.array([1.0, 0, 0]), 0.04)
    view = View()
    view.cloud = np.vstack([rail, finger])
    after = cKDTree(np.vstack([rail[~hidden], apply(T, finger)]))
    j = Joint(0, seen=True, kind="slider", axis=np.array([1.0, 0, 0]), point=np.zeros(3), per_tick=1e-4, lo=0, hi=400, T=T, eyes=view, after=after)
    model = Model(Skeleton([j], view.cloud, 0.002, home=np.zeros(1)))
    inner = (rail[:, 0] > 0.064) & (rail[:, 0] < 0.076)
    assert (model.link[: len(rail)][inner] == 0).all()  # nothing seen tells the strip from the finger
    assert not model.firm[: len(rail)].any() and model.firm[len(rail) :].all()
    (link, tip), = model.tips()
    assert link == 0 and tip[2] > 0.01  # on the finger, though the strip reaches further out
