"""The motor half of a body whose servos sit behind a ROS 2 controller, reached through rosbridge.

Some robots keep their servos behind a board and a controller node, and the
bus itself cannot be got at from outside. The controller takes positions on
one topic and says where the servos are on another, and rosbridge puts both
on a websocket. Nothing of ROS is needed on this computer for that: a laptop
on the robot's network will do.

    motors = Servos("ws://192.168.1.50:9090", ids=[19, 20, 21, 22])

The messages are those of the servo_controller_msgs package: a
ServosPosition going in, which is a time to take and a position for each
servo, and a ServoStateList coming out. Positions are in the controller's
own counts, usually a thousand over the servo's travel. Here they are ticks
like any other.

A controller like that has no torque limit to turn down, so the care is
taken here. A move is sent as many small ones, at about a radian a second.
A servo that falls behind where it was last sent has run into something,
and is told to stay where it got to. That is still a servo pushing as hard
as it can for a few tenths of a second, which is rougher than what
servos.py does on a bus it can reach. Give each servo the range it is safe
in if you know it, and start with one limb.

Nothing in this file has moved a servo yet. It has been run against a
stand-in for the websocket (tests/test_bridged.py). The pace, and how far
behind counts as stopped, are first guesses that a real robot will have to
correct.
"""
import json
import threading
import time

import numpy as np

SEND = ("/servo_controller", "servo_controller_msgs/ServosPosition")
STATE = ("/controller_manager/servo_states", "servo_controller_msgs/ServoStateList")
PACE = 240  # ticks a second: about a radian, for a servo that counts a thousand over 240 degrees
BEAT = 0.1  # seconds from one small move to the next
BEHIND = 40  # ticks: a servo this far from where it was sent, twice running, has been stopped by something
STILL = 2  # ticks: a motor that has moved no more than this since it was last asked has not moved
SETTLED = 3  # times in a row nothing has to have moved before a move counts as over
SHORT = 8  # ticks: a motor that stopped further than this from its target was held up by something


class Servos:
    """Servos behind a controller: motors, read() and command() the way lamportos/body.py asks for them.

    link is the address rosbridge listens on, or anything with send(text),
    recv() and close(). ids are the servos to take, in the order the motors
    will have; with none given, every servo the controller reports. limits
    is {id: (lowest, highest)} for the servos whose safe range is known.
    """

    def __init__(self, link, ids=None, limits=None, pace=PACE, beat=BEAT, behind=BEHIND, send=SEND, state=STATE):
        self._ours = isinstance(link, str)
        self._link = _open(link) if self._ours else link
        self._to, self._from, self._pace, self._beat, self._behind = send[0], state[0], pace, beat, behind
        self._now, self._count, self._lost, self._news = {}, 0, None, threading.Condition()
        self._tell({"op": "advertise", "topic": send[0], "type": send[1]})
        self._tell({"op": "subscribe", "topic": state[0], "type": state[1], "throttle_rate": 50, "queue_length": 1})
        threading.Thread(target=self._listen, name="rosbridge", daemon=True).start()
        there = self._state()
        self.ids = sorted(there) if ids is None else [int(i) for i in ids]
        missing = [i for i in self.ids if i not in there]
        if missing:
            raise OSError(f"the controller says nothing about servos {missing}. It reports {sorted(there)}")
        limits = limits or {}
        self._lo = np.array([limits.get(i, (0, 1000))[0] for i in self.ids], float)
        self._hi = np.array([limits.get(i, (0, 1000))[1] for i in self.ids], float)
        self._sent = np.full(len(self.ids), np.nan)  # where each servo was last told to be, once it has been told

    @property
    def motors(self) -> int:
        return len(self.ids)

    def read(self) -> np.ndarray:
        """Where every motor is, as the controller said after this was asked."""
        there = self._state()
        return np.array([there[i] for i in self.ids], float)

    def command(self, ticks) -> None:
        """Send every motor to a target and come back once they have all stopped.

        A target outside a servo's range is brought inside it. A servo that
        is already where it was last sent is not told again: told to be
        where it is, it would give a little more under what it carries each
        time. A motor that something stopped is told to stay where it got
        to, so that it does not go on pushing.
        """
        goal = np.clip(np.round(np.asarray(ticks, float)), self._lo, self._hi)
        was = now = self.read()
        go = np.where(np.isnan(self._sent), np.abs(goal - was) >= 1, goal != self._sent)
        if not go.any():
            return
        steps = max(1, int(np.ceil(np.abs(goal - was)[go].max() / (self._pace * self._beat))))
        late, held = np.zeros(len(goal), int), np.zeros(len(goal), bool)
        for step in range(1, steps + 1):
            aim = np.round(was + (goal - was) * step / steps)
            self._move(aim, go & ~held)
            time.sleep(self._beat)
            now = self.read()
            late = np.where(go & ~held & (np.abs(now - aim) > self._behind), late + 1, 0)
            self._stay(now, late >= 2, held)
            if held[go].all():
                break
        # Nothing having moved a few times in a row means stopped. One that never settles is given two seconds.
        still, until = 0, time.monotonic() + 2
        while still < SETTLED and time.monotonic() < until:
            time.sleep(self._beat / 2)
            last, now = now, self.read()
            still = still + 1 if np.abs(now - last).max() <= STILL else 0
        self._sent = np.where(go & ~held, goal, self._sent)
        self._stay(now, go & ~held & (np.abs(now - goal) > SHORT), held)

    def close(self) -> None:
        """Let go of the websocket, if it was opened here. The servos stay as they are."""
        if self._ours:
            self._link.close()

    def _stay(self, now, which, held) -> None:
        if which.any():
            here = np.clip(np.round(now), self._lo, self._hi)
            self._move(here, which)
            self._sent[which], held[which] = here[which], True

    def _move(self, aim, which) -> None:
        rows = [{"id": i, "position": float(p)} for i, p, take in zip(self.ids, aim, which, strict=True) if take]
        if rows:
            self._tell({"op": "publish", "topic": self._to, "msg": {"duration": self._beat, "position_unit": "pulse", "position": rows}})

    def _tell(self, what) -> None:
        self._link.send(json.dumps(what, separators=(",", ":")))

    def _state(self, wait=2.0) -> dict:
        """Every servo's place, from a message that came in after this was asked."""
        with self._news:
            have = self._count
            came = self._news.wait_for(lambda: self._count > have or self._lost is not None, wait)
            if self._lost is not None:
                raise OSError(f"the link to the robot went away: {self._lost}")
            if not came:
                raise OSError(f"the controller has not said where its servos are for {wait:.0f} s. Is it running, and is {self._from} its topic?")
            return dict(self._now)

    def _listen(self) -> None:
        while True:
            try:
                heard = json.loads(self._link.recv())
            except ValueError:
                continue
            except Exception as why:  # closed, or the network went: whoever asks next is told
                with self._news:
                    self._lost = why
                    self._news.notify_all()
                return
            if heard.get("op") == "publish" and heard.get("topic") == self._from:
                with self._news:
                    for servo in heard.get("msg", {}).get("servo_state", []):
                        self._now[int(servo["id"])] = float(servo["position"])
                    self._count += 1
                    self._news.notify_all()


def _open(url):
    try:
        from websockets.sync.client import connect
    except ImportError:
        raise ImportError("talking to rosbridge takes websockets: pip install websockets") from None
    return connect(url, open_timeout=5)
