"""One motor that curls a finger of two bones: the second knuckle is geared to the first."""
import numpy as np
import pytest
from arm import TIED

from bench.score import score
from lamportos import discover
from lamportos.model import Model
from lamportos.sim import SimBody


@pytest.fixture(scope="module")
def tied():
    body = SimBody(TIED, seed=3, cameras=14, pixels=160, tied=True)
    said = []
    skeleton = discover(body, say=said.append)
    return body, skeleton, said


def test_the_second_bone_is_found_riding_on_the_first(tied):
    body, skeleton, said = tied
    truth = body.truth()
    assert body.motors == 5 and len(truth["also"]) == 1
    assert len(skeleton.joints) == 6 and all(j.seen for j in skeleton.joints)
    assert sum("another part" in line for line in said) == 1
    curl = truth["name"].index("curl")
    pair = [j for j in skeleton.joints if (j.motor if j.drive is None else j.drive) == curl]
    rider = [j for j in pair if j.on is not None]
    assert len(pair) == 2 and len(rider) == 1
    tip, first = rider[0], rider[0].on
    assert tip.parent == first.motor and first in pair and first.on is None
    # each is the joint it is: the first knuckle where it is, the second where it is on the first bone
    for j, axis, point, per in ((first, truth["axis"][curl], truth["point"][curl], truth["per_tick"][curl]), (tip, *(truth["also"][0][k] for k in ("axis", "point", "per_tick")))):
        off = point - j.point
        assert j.kind == "hinge" and j.axis @ axis > np.cos(np.radians(3))
        assert np.linalg.norm(off - (off @ j.axis) * j.axis) < 0.002
        assert abs(j.per_tick / per - 1) < 0.03


def test_it_counts_as_found(tied):
    body, skeleton, _ = tied
    s = score(skeleton, body.truth())
    assert s["parts"] == 6 and s["seen"] == 6 and s["kind"] == 6 and s["parent"] == 6 and s["extra"] == 0
    assert all(j.proved for j in skeleton.joints)


def test_the_model_curls_the_finger_the_way_the_finger_curls(tied):
    body, skeleton, _ = tied
    model = Model(skeleton)
    wired = model.wire(body)
    tip = next(j for j in skeleton.joints if j.on is not None)
    lead = int(model.drive[tip.motor])
    mine = (model.link == tip.motor) & model.firm
    assert mine.sum() >= 20
    spot = np.median(model.cloud[mine].astype(float), 0)
    real = body.follow(spot)
    # the whole way round its travel the tip of the finger is where the model says, and nowhere near where it began
    for share in (0.25, 0.5, 0.75, 1.0):
        ticks = model.home.copy()
        ticks[lead] += np.round(share * (model.lo[lead] if abs(model.lo[lead]) > abs(model.hi[lead]) else model.hi[lead]))
        wired.command(ticks)
        assert np.linalg.norm(model.where(tip.motor, spot, wired.read()) - real()[0]) < 0.0015
    assert np.linalg.norm(real()[0] - spot) > 0.02
    # and with the arm somewhere else as well
    rng, off = np.random.default_rng(0), []
    for _ in range(6):
        ticks = model.home.copy()
        ticks[: body.motors] += np.round(rng.uniform(model.lo[: body.motors], model.hi[: body.motors]))
        wired.command(ticks)
        off.append(np.linalg.norm(model.where(tip.motor, spot, wired.read()) - real()[0]))
    assert np.median(off) < 0.002 and max(off) < 0.008, off
    body.reset()
