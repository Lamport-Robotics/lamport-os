"""One depth camera, and the robot carries it."""
import base64
import json
from types import SimpleNamespace

import numpy as np
import pytest
from arm import ARM

from bench.aboard import compared, room, stood
from lamportos import Robot
from lamportos.aboard import FIRM, LANDED, Aboard, Room, _Near, _start_from, carried
from lamportos.body import check
from lamportos.bridged import Eye
from lamportos.geometry import apply, inverse, turn
from lamportos.model import Model
from lamportos.reach import reach
from lamportos.sim import STEREO, SimBody

SEAT = ("fore", (0.1, 0, 0.05), (1, 0, 0.1), (0, 0, -1))  # on top of the forearm, looking the way it points


@pytest.fixture(scope="module")
def learned():
    body, eye = stood((ARM, *SEAT), camera=dict(STEREO, scale=0.0))
    seen, start, said = Aboard(body, eye.look), eye.truth.copy(), []
    robot = Robot.learn(seen, say=said.append)
    body.reset()
    return SimpleNamespace(body=body, eye=eye, seen=seen, start=start, robot=robot, said=said)


def shaped(seed=0, n=12000) -> np.ndarray:
    """A corner of a room two metres off, with a box in it."""
    rng = np.random.default_rng(seed)
    u, v = rng.uniform(-1, 1, (2, n))
    k, flat = rng.integers(0, 4, n), np.full(n, 0.0)
    walls = [np.c_[u, v, flat + 2], np.c_[u, flat + 0.8, v * 0.8 + 1.2], np.c_[flat - 0.9, u * 0.8, v * 0.8 + 1.2], np.c_[u * 0.15 + 0.3, v * 0.2 + 0.5, flat + 1.3]]
    return np.choose(k[:, None], walls)


def test_the_joints_that_carry_the_camera_are_found_in_their_order(learned):
    r, to_sim = compared(learned.robot.model, learned.body.truth(), learned.start, 1.0)
    rows = {row["name"]: row for row in r["rows"]}
    for name in ("turn", "shoulder", "elbow"):
        assert rows[name]["seen"] and rows[name]["kind"] and rows[name]["parent"], name
        assert rows[name]["axis_deg"] < 0.3 and rows[name]["axis_mm"] < 2 and rows[name]["scale_pct"] < 0.5, rows[name]
    assert r["extra"] == 0


def test_up_is_up(learned):
    """The frame has z up from the floor, and zero on it."""
    to_sim = learned.start @ inverse(learned.robot.model.eye["at"])
    assert to_sim[2, 2] > 0.9999
    low = SimBody(ARM).see()[:, 2].min()
    assert abs(apply(to_sim, np.zeros((1, 3)))[0, 2] - (low - 0.005)) < 0.005


def test_the_camera_can_be_sent_somewhere(learned):
    body, seen, model = learned.body, learned.seen, learned.robot.model
    limb = learned.robot.limb("camera")
    to_model = model.eye["at"] @ inverse(learned.start)
    pose = model.home.copy()
    for j, by in zip(limb.joints, (0.4, 0.2, -0.3), strict=True):
        pose[j] += np.round(by / model.per_tick[j])
    body.command(pose[: body.motors])
    target = apply(to_model, learned.eye.truth[:3, 3][None])[0]
    body.reset()
    got = reach(seen, model, limb.link, limb.point, target)
    there = apply(to_model, learned.eye.truth[:3, 3][None])[0]
    body.reset()
    assert got.arrived and np.linalg.norm(there - target) < 0.005


def test_the_room_says_where_the_camera_is_when_the_joints_do_not(learned):
    """Told the joints are a centimetre out, a look finds it."""
    limb, model = learned.robot.limb("camera"), learned.robot.model
    link, pose = limb.link, model.home.copy()
    pose[limb.joints[2]] += np.round(-0.5 / model.per_tick[limb.joints[2]])  # up from the floor, at the things about
    learned.body.command(pose[: learned.body.motors])
    assert np.linalg.norm(learned.seen.astray(link)[:3, 3]) < 0.004
    at, turned = model.eye["at"].copy(), model.frames(model.wire(learned.seen).read())[link][:3, :3]
    model.eye["at"] = at.copy()
    model.eye["at"][:3, 3] += [0.01, 0, 0]
    try:
        thought = model.where(link, model.eye["at"][:3, 3], model.wire(learned.seen).read())
        off = apply(learned.seen.astray(link), thought[None])[0] - thought
    finally:
        model.eye["at"] = at
        learned.body.reset()
    assert np.linalg.norm(off - turned @ [-0.01, 0, 0]) < 0.004


def test_it_is_all_kept_in_the_file(learned, tmp_path):
    learned.robot.save(tmp_path / "arm.npz")
    learned.body.reset()
    again = Robot.load(Aboard(learned.body, learned.eye.look), tmp_path / "arm.npz")
    assert [x.name for x in again.limbs] == [x.name for x in learned.robot.limbs]
    one = again.describe()["limbs"][-1]
    assert one["name"] == "camera" and len(one["looks_along"]) == 3
    assert len(again.body.see()) > 1000
    assert again.look()


def test_a_model_from_cameras_on_stands_does_not_say_where_this_one_sits(learned):
    with pytest.raises(ValueError, match="not learned through a camera it carries"):
        learned.seen.__class__(learned.body, learned.eye.look).knows(SimpleNamespace(eye=None))


def test_check_goes_through_before_it_is_learned(learned):
    learned.body.reset()
    fresh = Aboard(learned.body, learned.eye.look)
    assert [line for ok, line in check(fresh) if not ok and "across" not in line] == []


def test_a_camera_beside_the_robot_is_told_from_one_on_it():
    look, rng = shaped(), np.random.default_rng(0)
    with pytest.raises(RuntimeError, match="no motor moves this camera"):
        Aboard(SimBody(ARM), lambda: look + rng.normal(0, 1e-3, look.shape)).learn()


def test_a_bare_wall_is_not_enough():
    rng = np.random.default_rng(0)
    wall = lambda: np.c_[rng.uniform(-1, 1, (15000, 2)), 1.5 + rng.normal(0, 1e-3, 15000)]
    still = SimpleNamespace(motors=1, read=lambda: np.zeros(1), command=lambda t: None)
    with pytest.raises(RuntimeError, match="one flat or even thing"):
        Aboard(still, wall).learn()


def test_a_look_is_laid_on_the_room_from_where_it_was_taken():
    pts, near = shaped(), _Near([0.004, 0.001])
    known = Room(near, 0.015)
    known.add(pts, np.eye(4))
    T = turn(np.array([0.0, 1, 0]), np.zeros(3), 0.1)
    T[:3, 3] += [0.03, -0.02, 0.01]
    guess = turn(np.array([0.0, 1, 0]), np.zeros(3), 0.08)
    X, landed, firm = known.lay(apply(inverse(T), shaped(1)), guess, 0.09)
    assert landed > LANDED and firm
    assert np.linalg.norm(X[:3, 3] - T[:3, 3]) < 2e-3


def test_what_is_seen_through_is_gone_from_the_room():
    near = _Near([0.004, 0.001])
    known, pts = Room(near, 0.015), shaped()
    box = np.abs(pts[:, 2] - 1.3) < 1e-9
    known.add(pts, np.eye(4))
    count = lambda: int((np.abs(known.points - [0.3, 0.5, 1.3]) < [0.1, 0.12, 0.02]).all(1).sum())
    was = count()
    assert was > 50
    # the box is taken away, and the wall behind it shows
    wall = pts[box] * (2 / 1.3)
    known.add(np.vstack([pts[~box], wall]), np.eye(4))
    assert count() < 0.1 * was


def test_a_flat_look_does_not_hold():
    rng, known = np.random.default_rng(0), Room(_Near([0.004, 0.001]), 0.015)
    flat = np.c_[rng.uniform(-1, 1, (8000, 2)), np.full(8000, 1.5)]
    known.add(flat, np.eye(4))
    assert known.holds(flat, np.eye(4)) < FIRM
    known.add(shaped(), np.eye(4))
    assert known.holds(shaped(1), np.eye(4)) > FIRM


def test_a_model_written_down_in_another_pose_is_the_same_robot(learned):
    model = learned.robot.model
    moved = Model.__new__(Model)
    moved.__dict__.update({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in model.__dict__.items()})
    moved.eye = {k: np.array(v) for k, v in model.eye.items()}
    ticks = model.home + np.where(model.known, np.round(0.3 / np.where(model.per_tick, model.per_tick, 1)), 0)
    _start_from(moved, ticks)
    there = model.home + np.where(model.known, np.round(-0.2 / np.where(model.per_tick, model.per_tick, 1)), 0)
    link = int(model.eye["link"])
    assert np.allclose(moved.frames(there)[link] @ moved.eye["at"], model.frames(there)[link] @ model.eye["at"], atol=1e-9)
    assert np.allclose(moved.shape(there), model.shape(there), atol=1e-5)
    assert np.allclose(moved.home + moved.hi, model.home + model.hi)


def test_things_in_the_bench_are_out_of_the_robots_reach():
    _, places = room(ARM)
    middle, far = SimBody(ARM)._whole
    for at in places[5:]:
        assert np.linalg.norm(np.array(at[:2]) - middle[:2]) - 0.25 > far - 0.05


class Bridge:
    """What rosbridge does with a camera's topics: sends them for as long as they are asked for."""

    def __init__(self, depth, k=(100.0, 0, 3.0, 0, 100.0, 2.0, 0, 0, 1.0), kind="16UC1", late=()):
        self.depth, self.k, self.kind, self.on, self.heard, self.late = depth, k, kind, None, [], list(late)

    def send(self, text) -> None:
        said = json.loads(text)
        self.heard.append(said)
        self.on = said["topic"] if said["op"] == "subscribe" else None

    def recv(self, timeout=None) -> str:
        if self.late:
            return self.late.pop()
        if self.on is None:
            raise TimeoutError
        if self.on.endswith("camera_info"):
            return json.dumps({"op": "publish", "topic": self.on, "msg": {"k": list(self.k)}})
        if self.depth is None:
            raise TimeoutError
        return json.dumps({"op": "publish", "topic": self.on, "msg": picture(self.depth, self.kind)})


def picture(depth, kind="16UC1", pad=4) -> dict:
    raw = (np.round(depth * 1000).astype("<u2") if kind == "16UC1" else depth.astype("<f4")).tobytes()
    step = len(raw) // len(depth)
    rows = b"".join(raw[r * step : (r + 1) * step] + b"\0" * pad for r in range(len(depth)))  # rows can be longer than the picture is wide
    return dict(encoding=kind, height=len(depth), width=depth.shape[1], step=step + pad, is_bigendian=0, data=base64.b64encode(rows).decode())


@pytest.mark.parametrize("kind", ["16UC1", "32FC1"])
def test_a_depth_topic_behind_rosbridge_is_a_camera(kind):
    depth = np.zeros((4, 6))
    depth[1, 2], depth[3, 5] = 2.0, 1.0
    if kind == "32FC1":
        depth[0, 0] = np.nan  # how that kind says nothing was read
    link = Bridge(depth, kind=kind)
    eye = Eye(link, "/cam/depth/image_raw", frames=3)
    assert np.allclose(eye.look(), [[-0.02, -0.02, 2.0], [0.02, 0.01, 1.0]])
    asked = [(said["op"], said["topic"]) for said in link.heard]
    assert asked == [(op, f"/cam/depth/{t}") for t in ("camera_info", "image_raw") for op in ("subscribe", "unsubscribe")]


def test_a_picture_from_before_the_move_is_not_used():
    link = Bridge(np.full((4, 6), 1.0))
    eye = Eye(link, "/cam/depth/image_raw", frames=2)
    link.late = [json.dumps({"op": "publish", "topic": "/cam/depth/image_raw", "msg": picture(np.full((4, 6), 3.0))})] * 5
    assert np.allclose(eye.look()[:, 2], 1.0)


def test_a_camera_that_says_nothing_or_shows_colour_is_said_so():
    with pytest.raises(OSError, match="0 of 3 messages came"):
        Eye(Bridge(None), "/cam/depth/image_raw", frames=2, wait=0.05).look()
    link = Bridge(np.ones((4, 6)))
    eye = Eye(link, "/cam/depth/image_raw", frames=2)
    link.recv = lambda timeout=None: json.dumps({"op": "publish", "topic": link.on, "msg": dict(picture(np.ones((4, 6))), encoding="rgb8")}) if link.on else (_ for _ in ()).throw(TimeoutError())
    with pytest.raises(OSError, match="Is it the colour one"):
        eye.look()


def test_auto_finds_out_that_its_one_camera_rides_on_the_robot(tmp_path, monkeypatch):
    from lamportos import cameras, plugged
    from lamportos.sim import TRIPODS

    body, eye = stood((ARM, *SEAT))
    said, kept = [], tmp_path / "cameras.npz"
    Wrist = type("Wrist", (), {"__init__": lambda self, name: setattr(self, "look", eye.look)})
    monkeypatch.setattr(cameras, "find", lambda: [(Wrist, "wrist")])
    assert isinstance(plugged.connect(kept, said.append, motors=body), Aboard)
    assert any("rides on the robot" in line for line in said)
    moved = np.asarray(body.read()).copy()
    assert isinstance(plugged.connect(kept, said.append, motors=body), Aboard)  # kept: it is not tried again
    assert np.array_equal(moved, body.read())
    stand = SimBody(ARM, seed=3, cameras=1, pixels=320, camera=TRIPODS)
    assert not carried(stand, stand.eyes()[0].look)
