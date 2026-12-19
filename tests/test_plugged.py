"""The whole way in: servos that answer on a port, cameras on stands, and a robot learned through both.

The servos are stand-ins that answer with the bytes real ones do
(tests/fakebus.py). The cameras are the simulator's, each giving what it
sees in a frame of its own. Nothing on the way knows where a camera stands,
which motor is which joint, or what a tick is worth.
"""
import numpy as np
import pytest
from arm import ARM
from fakebus import FakeFeetech

from lamportos import cameras, discover, plugged, servos
from lamportos.__main__ import main
from lamportos.body import check
from lamportos.sim import TRIPODS, SimBody

EYES = {}


class Stand:
    """What a camera's class is to plugged: something made from a name, with a look()."""

    def __init__(self, name):
        self.look = EYES[name].look


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    """The small arm on a servo bus, two depth cameras looking at it, and both found by asking."""
    sim = SimBody(ARM, seed=3, cameras=2, pixels=640, camera=TRIPODS)
    EYES.update({f"stand {i}": eye for i, eye in enumerate(sim.eyes())})
    ids = list(range(1, sim.motors + 1))
    port = FakeFeetech(sim, ids)
    patch = pytest.MonkeyPatch()
    patch.setattr(servos, "Quick", lambda port, baud, ids: servos.Feetech(port, baud, ids, pause=0), raising=False)  # nothing to wait for here
    patch.setattr(servos, "find", lambda: [(port, "Quick", 1_000_000, ids)])
    patch.setattr(cameras, "find", lambda: [(Stand, name) for name in EYES])
    yield sim, tmp_path_factory.mktemp("kept") / "cameras.npz"
    patch.undo()


@pytest.fixture(scope="module")
def body(bench):
    sim, kept = bench
    said = []
    return plugged.connect(kept, say=said.append), said


def test_find_says_what_is_plugged_in(bench, capsys):
    assert main(["find"]) == 0
    out = capsys.readouterr().out
    assert "5 Quick servos" in out and "numbered [1, 2, 3, 4, 5]" in out and out.count("Stand camera") == 2


def test_the_cameras_are_placed_once_and_kept(bench, body):
    sim, kept = bench
    first, said = body
    assert kept.exists() and any("finding where the cameras stand" in line for line in said)
    again = []
    second = plugged.connect(kept, say=again.append)
    assert any("taken to stand where" in line for line in again) and not any("placed by" in line for line in again)
    sim.reset()
    assert abs(len(second.see()) - len(first.see())) < 0.02 * len(first.see())


def test_what_was_found_is_a_body(bench, body):
    bench[0].reset()
    assert all(ok for ok, _ in check(body[0]))


def test_it_is_learned_through_what_was_found(bench, body):
    sim, _ = bench
    sim.reset()
    skeleton, truth = discover(body[0]), sim.truth()
    to_sim = next(iter(EYES.values())).truth  # no floor in sight, so the frame is the first camera's. The simulator knows where that is
    assert all(j.seen for j in skeleton.joints)
    assert [j.parent for j in skeleton.joints] == truth["parent"]
    assert [j.kind == "hinge" for j in skeleton.joints] == list(truth["hinge"])
    rows = []
    for j in skeleton.joints:
        axis, real = to_sim[:3, :3] @ j.axis, np.asarray(truth["axis"][j.motor])
        off = truth["point"][j.motor] - (to_sim[:3, :3] @ j.point + to_sim[:3, 3])
        rows.append((
            truth["name"][j.motor],
            round(float(np.degrees(np.arccos(min(1.0, abs(axis @ real))))), 2),  # degrees the axis is off
            round(abs(abs(j.per_tick / truth["per_tick"][j.motor]) - 1) * 100, 2),  # per cent the unit is off
            round(float(np.linalg.norm(off - (off @ real) * real)) * 1e3 if j.kind == "hinge" else 0.0, 1),  # mm the hinge line is off
        ))
    # two cameras from the side see less than fourteen all round, so this is coarser than tests/test_discover.py asks
    assert all(deg < 5 and unit < 3 and mm < 12 for _, deg, unit, mm in rows), rows


def test_motors_opened_another_way_are_taken_and_the_serial_ports_left_alone(bench, body, monkeypatch):
    sim, kept = bench
    monkeypatch.setattr(servos, "find", lambda: 1 / 0)
    got = plugged.connect(kept, motors=sim)
    assert got.read == sim.read and got.command == sim.command and got.motors == sim.motors
    sim.reset()
    assert len(got.see()) > 1000


def test_with_nothing_plugged_in_it_says_so(monkeypatch):
    monkeypatch.setattr(servos, "find", lambda: [])
    monkeypatch.setattr(cameras, "find", lambda: [])
    with pytest.raises(RuntimeError, match="no servo answered"):
        plugged.connect()
    assert main(["find"]) == 1


def test_find_names_a_robot_whose_servos_sit_behind_a_controller(monkeypatch, capsys):
    from lamportos import bridged

    monkeypatch.setattr(servos, "find", lambda: [])
    monkeypatch.setattr(cameras, "find", lambda: [(Stand, "stand 0")])
    monkeypatch.setattr(bridged, "find", lambda: [("ws://10.0.0.7:9090", [19, 20, 21, 22], True)])
    assert main(["find"]) == 0
    out = capsys.readouterr().out
    assert "4 servos behind a controller at ws://10.0.0.7:9090, numbered [19, 20, 21, 22]" in out and "auto leaves these alone" in out
