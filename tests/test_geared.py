"""One motor that moves two parts: the gripper most arms have."""
import json

import mujoco
import numpy as np
import pytest
from arm import GEARED

from lamportos import Robot, discover
from lamportos.export import export
from lamportos.geometry import apply
from lamportos.model import Model
from lamportos.sim import SimBody


@pytest.fixture(scope="module")
def geared():
    body = SimBody(GEARED, seed=3, cameras=14, pixels=160, tied=True)
    said = []
    skeleton = discover(body, say=said.append)
    return body, skeleton, said


def test_both_fingers_are_found_on_the_one_motor(geared):
    body, skeleton, said = geared
    assert body.motors == 4 and len(skeleton.joints) == 5
    assert all(j.seen for j in skeleton.joints)
    extra = skeleton.joints[4]
    assert extra.kind == "slider" and skeleton.joints[extra.drive].kind == "slider"
    assert sum("another part" in line for line in said) == 1
    # the two slide opposite ways, each as far as the other for a tick of the motor
    first = skeleton.joints[extra.drive]
    assert first.axis @ extra.axis < -0.999
    assert abs(extra.per_tick / first.per_tick - 1) < 0.01
    assert first.parent == extra.parent


def test_the_model_puts_both_where_they_are(geared):
    body, skeleton, _ = geared
    model = Model(skeleton)
    wired = model.wire(body)
    assert wired.motors == 5 and list(model.drive[:4]) == [0, 1, 2, 3] and model.drive[4] == skeleton.joints[4].drive
    rng = np.random.default_rng(0)
    spots = {link: np.median(model.cloud[(model.link == link) & model.firm].astype(float), 0) for link in (int(model.drive[4]), 4)}
    real = {link: body.follow(spot) for link, spot in spots.items()}
    off = []
    for _ in range(6):
        ticks = model.home.copy()
        ticks[:4] += np.round(rng.uniform(model.lo[:4], model.hi[:4]))
        wired.command(ticks)
        now = wired.read()
        assert now[4] == now[model.drive[4]]
        off += [np.linalg.norm(model.where(link, spot, now) - real[link]()[0]) for link, spot in spots.items()]
    assert np.median(off) < 0.002 and max(off) < 0.008, off  # as close as the plain arm's model is held to
    # with only the gripper's motor moved the two come apart, each its own way, by what the model says
    lead = int(model.drive[4])
    ticks = model.home.copy()
    ticks[lead] += np.round(model.lo[lead] if abs(model.lo[lead]) > abs(model.hi[lead]) else model.hi[lead])
    wired.command(ticks)
    for link, spot in spots.items():
        went = real[link]()[0] - spot
        assert np.linalg.norm(went) > 0.01 and np.linalg.norm(model.where(link, spot, wired.read()) - real[link]()[0]) < 0.001
    assert (real[lead]()[0] - spots[lead]) @ (real[4]()[0] - spots[4]) < 0
    body.reset()


def test_the_hand_is_two_fingers_and_one_motor(geared):
    body, skeleton, _ = geared
    robot = Robot(body, Model(skeleton))
    assert len(robot.hands) == 1
    hand = robot.hands[0]
    assert len(hand.fingers) == 2 and len(hand.joints) == 1
    limb = robot.limbs[0]
    assert limb.hand is hand and len(limb.joints) == 3  # shoulder, elbow, turn: the gripper's motor is not the arm's
    assert robot._fingers(limb) == []  # and with one motor there is no shutting one finger after the other
    robot.close(limb, 0)
    assert robot.grip(limb) < 0.05
    robot.close(limb, 1)
    assert robot.grip(limb) > 0.9
    robot.close(limb, 0)
    d = robot.describe()
    json.dumps(d)
    assert [j["moves_with"] for j in d["joints"] if "moves_with" in j] == [int(robot.model.drive[4])]
    assert robot.home()


def test_it_reaches_with_that_hand(geared):
    body, skeleton, _ = geared
    robot = Robot(body, Model(skeleton))
    limb = robot.limbs[0]
    robot.move({limb.joints[1]: 0.4})
    real = body.follow(robot.where(limb)[0])
    target = real()[0] + [0.0, 0.02, -0.02]
    got = robot.reach(limb, target)
    assert got.arrived and np.linalg.norm(real()[0] - target) < 0.003
    robot.home()


def test_the_urdf_says_one_follows_the_other(geared, tmp_path):
    _, skeleton, _ = geared
    model = Model(skeleton)
    path = export(model, tmp_path, "arm")
    text = path.read_text()
    lead = int(model.drive[4])
    assert text.count("<mimic") == 1 and f'<mimic joint="joint{lead}" multiplier="' in text
    rows = json.loads((tmp_path / "joints.json").read_text())["joints"]
    assert len(rows) == 5 and sorted(r["motor"] for r in rows) == sorted([0, 1, 2, 3, lead])
    there = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(there)
    rng = np.random.default_rng(0)
    for _ in range(10):
        ticks = model.home.copy()
        ticks[:4] += np.round(rng.uniform(model.lo[:4], model.hi[:4]))
        for row in rows:
            data.qpos[there.joint(row["joint"]).qposadr[0]] = (ticks[row["motor"]] - row["ticks_at_zero"]) * row["per_tick"]
        mujoco.mj_kinematics(there, data)
        frames = model.frames(ticks)
        for row in rows:
            j = int(row["joint"][5:])
            spot = model.point[j] if model.hinge[j] else np.median(model.cloud[model.link == j].astype(float), 0)
            assert np.allclose(data.xpos[there.body(f"link{j}").id], apply(frames[j], spot), atol=1e-5)
