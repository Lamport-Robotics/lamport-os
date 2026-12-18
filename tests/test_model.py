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


def test_a_saved_model_comes_back_the_same(arm, tmp_path):
    body, model = arm
    model.save(tmp_path / "arm.npz")
    back = Model.load(tmp_path / "arm.npz")
    link, point = model.tips()[0]
    ticks = next(poses(model, model.chain(link), 1, 9))
    assert np.allclose(back.where(link, point, ticks), model.where(link, point, ticks))
    assert back.chain(link) == model.chain(link)
