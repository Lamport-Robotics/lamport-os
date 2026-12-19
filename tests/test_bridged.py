"""Servos behind a controller, with a stand-in for the websocket and the controller behind it."""
import json
import queue
import time

import numpy as np
import pytest
from arm import ARM

from lamportos import discover
from lamportos.body import check
from lamportos.bridged import SEND, STATE, Servos
from lamportos.cameras import Joined
from lamportos.sim import SimBody


class Controller:
    """What rosbridge and the controller behind it do, as far as this goes: take positions, say where the servos are.

    Behind it is anything with read() and command(). A position sent to a
    servo becomes a command there, and where that got to is what is said.
    """

    def __init__(self, body, ids, every=0.002):
        self.body, self.ids, self.every = body, list(ids), every
        self.sent, self.heard, self.quiet, self._gone = [], [], False, queue.Queue()

    def send(self, text) -> None:
        said = json.loads(text)
        self.heard.append(said)
        if said["op"] == "publish":
            assert said["topic"] == SEND[0] and said["msg"]["position_unit"] == "pulse"
            want = np.asarray(self.body.read(), float)
            for row in said["msg"]["position"]:
                want[self.ids.index(row["id"])] = row["position"]
            self.sent.append({row["id"]: row["position"] for row in said["msg"]["position"]})
            self.body.command(want)

    def recv(self) -> str:
        try:
            raise self._gone.get(timeout=self.every)
        except queue.Empty:
            pass
        if self.quiet:
            return "{}"
        rows = [{"id": i, "position": float(p)} for i, p in zip(self.ids, self.body.read(), strict=True)]
        return json.dumps({"op": "publish", "topic": STATE[0], "msg": {"servo_state": rows}})

    def close(self) -> None:
        self._gone.put(ConnectionError("closed"))


class Stops:
    """Three motors that go where they are sent at once, each with an end it cannot pass."""

    motors = 3

    def __init__(self):
        self.at, self.lo, self.hi = np.array([500.0, 500.0, 500.0]), np.array([100.0, 0.0, 300.0]), np.array([900.0, 1000.0, 640.0])

    def read(self):
        return self.at.copy()

    def command(self, ticks):
        self.at = np.clip(np.asarray(ticks, float), self.lo, self.hi)


@pytest.fixture
def wired():
    robot = Stops()
    link = Controller(robot, [7, 8, 9])
    servos = Servos(link, pace=1e5, beat=0.004)
    yield robot, link, servos
    link.close()


def test_it_asks_for_the_two_topics_and_takes_every_servo_it_is_told_of(wired):
    _, link, servos = wired
    assert [said["op"] for said in link.heard[:2]] == ["advertise", "subscribe"]
    assert link.heard[0]["type"] == SEND[1] and link.heard[1]["topic"] == STATE[0]
    assert servos.ids == [7, 8, 9] and servos.motors == 3
    assert np.array_equal(servos.read(), [500, 500, 500])


def test_a_move_inside_the_range_gets_there_and_only_the_servos_that_move_are_told(wired):
    robot, link, servos = wired
    servos.command([500, 620.4, 500])
    assert np.array_equal(robot.at, [500, 620, 500])
    assert all(set(rows) == {8} for rows in link.sent)
    told = len(link.sent)
    servos.command([500, 620, 500])
    assert len(link.sent) == told  # all where they were sent: nothing to say


def test_a_long_move_is_sent_as_small_ones():
    robot = Stops()
    link = Controller(robot, [7, 8, 9])
    servos = Servos(link, pace=1000, beat=0.004)  # four ticks a beat
    servos.command([500, 540, 500])
    link.close()
    steps = [rows[8] for rows in link.sent]
    assert steps == sorted(steps) and len(steps) >= 10 and max(np.diff([500] + steps)) <= 4 and steps[-1] == 540


def test_a_servo_stopped_short_is_told_to_stay_where_it_got_to(wired):
    robot, link, servos = wired
    servos.command([500, 500, 1e7])  # far past its end, the way its travel gets found
    assert robot.at[2] == 640
    assert link.sent[-1] == {9: 640.0}  # not left pushing at 1000
    told = len(link.sent)
    servos.command([500, 500, 640])
    assert len(link.sent) == told
    servos.command([450, 500, 600])  # and it comes back off the stop when asked
    assert np.array_equal(robot.at, [450, 500, 600])


def test_one_servo_stopped_does_not_stop_the_others():
    robot = Stops()
    link = Controller(robot, [7, 8, 9])
    servos = Servos(link, pace=1000, beat=0.004, behind=10)
    servos.command([700, 500, 900])
    link.close()
    assert robot.at[0] == 700 and robot.at[2] == 640
    assert [rows for rows in link.sent if 9 in rows][-1][9] == 640.0


def test_a_range_that_is_given_is_kept_to():
    robot = Stops()
    link = Controller(robot, [7, 8, 9])
    servos = Servos(link, ids=[9, 7], limits={7: (450, 550)}, pace=1e5, beat=0.004)
    assert np.array_equal(servos.read(), [500, 500])
    servos.command([520, 1e7])
    link.close()
    assert np.array_equal(robot.at, [550, 500, 520])


def test_a_servo_the_controller_does_not_know_is_said_so():
    link = Controller(Stops(), [7, 8, 9])
    with pytest.raises(OSError, match=r"servos \[4\]"):
        Servos(link, ids=[7, 4])
    link.close()


def test_a_controller_that_says_nothing_is_said_so(wired):
    _, link, servos = wired
    link.quiet = True
    time.sleep(0.02)
    with pytest.raises(OSError, match="has not said where its servos are"):
        servos._state(wait=0.1)


def test_a_link_that_goes_away_is_said_so(wired):
    _, link, servos = wired
    link.close()
    time.sleep(0.02)
    with pytest.raises(OSError, match="went away"):
        servos.read()


def test_an_arm_behind_a_controller_is_a_body_and_is_learned():
    arm = SimBody(ARM, seed=2)
    wide = {i: (-1e9, 1e9) for i in range(1, arm.motors + 1)}
    link = Controller(arm, range(1, arm.motors + 1), every=0.0005)
    body = Joined(Servos(link, limits=wide, pace=1e12, beat=0.001), arm)
    check(body)
    skeleton = discover(body, say=None)
    link.close()
    truth = arm.truth()
    assert all(j.seen for j in skeleton.joints)
    assert [j.parent for j in skeleton.joints] == truth["parent"]
    assert [j.kind == "hinge" for j in skeleton.joints] == list(truth["hinge"])
    for j in skeleton.joints:
        assert np.degrees(np.arccos(min(1.0, abs(j.axis @ np.asarray(truth["axis"][j.motor]))))) < 1.0
