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

On the first robot this met, that list turned out to repeat what the servos
were last told, the moment they were told it. A servo held up by something
looks, there, as if it had arrived. So where the servos are is asked of the
board that drives them, through its own service, when it has one: position
and nothing else. The same service, asked for a servo's voltage or whether
its torque is on, brought that board's driver down, and nothing here asks.
Where there is no such service the list is all there is, felt is False, and
a servo that was stopped cannot be told from one that got there: give every
servo its safe range then.

A controller like that has no torque limit to turn down, so the care is
taken here. A move is sent as many small ones, at about a radian a second.
A servo that has stopped moving while where it was sent runs on ahead has
run into something, and is told to stay where it got to. That is still a
servo pushing as hard as it can for a few tenths of a second, which is
rougher than what servos.py does on a bus it can reach. Give each servo the
range it is safe in if you know it, and start with one limb.

This has moved one servo of one robot: a pan joint, 150 counts each way
and back, landing within four counts of where it was sent. The pace, and
how far behind counts as stopped, are still first guesses.
"""
import base64
import json
import threading
import time

import numpy as np

SEND = ("/servo_controller", "servo_controller_msgs/ServosPosition")
STATE = ("/controller_manager/servo_states", "servo_controller_msgs/ServoStateList")
ASK = ("/ros_robot_controller/bus_servo/get_state", "ros_robot_controller_msgs/srv/GetBusServoState")
DEPTH = "/depth_cam/depth/image_raw"  # where such robots usually put their depth picture
PACE = 240  # ticks a second: about a radian, for a servo that counts a thousand over 240 degrees
BEAT = 0.1  # seconds from one small move to the next
BEHIND = 40  # ticks: a servo this far from where it was sent and not moving, twice running, has been stopped by something
STILL = 2  # ticks: a motor that has moved no more than this since it was last asked has not moved
SLACK = 5  # ticks a servo may stop short of where it was sent with nothing in its way. The first one measured stopped up to four short
SETTLED = 3  # times in a row nothing has to have moved before a move counts as over
SHORT = 8  # ticks: a motor that stopped further than this from its target was held up by something


class Servos:
    """Servos behind a controller: motors, read() and command() the way lamportos/body.py asks for them.

    link is the address rosbridge listens on, or anything with send(text),
    recv() and close(). ids are the servos to take, in the order the motors
    will have; with none given, every servo the controller reports. limits
    is {id: (lowest, highest)} for the servos whose safe range is known.
    ask is the service that reads a servo's place off the servo itself, or
    None to go by the controller's list alone. felt says which it came to.
    """

    def __init__(self, link, ids=None, limits=None, pace=PACE, beat=BEAT, behind=BEHIND, send=SEND, state=STATE, ask=ASK, slack=SLACK):
        self.slack = slack
        self._ours = isinstance(link, str)
        self._link = _open(link) if self._ours else link
        self._to, self._from, self._pace, self._beat, self._behind = send[0], state[0], pace, beat, behind
        self._now, self._count, self._lost, self._news = {}, 0, None, threading.Condition()
        self._answers, self._asked = {}, 0
        self._tell({"op": "advertise", "topic": send[0], "type": send[1]})
        self._tell({"op": "subscribe", "topic": state[0], "type": state[1], "throttle_rate": 50, "queue_length": 1})
        threading.Thread(target=self._listen, name="rosbridge", daemon=True).start()
        there = self._state()
        self.ids = sorted(there) if ids is None else [int(i) for i in ids]
        missing = [i for i in self.ids if i not in there]
        if missing:
            raise OSError(f"the controller says nothing about servos {missing}. It reports {sorted(there)}")
        self._ask, self.felt = ask, False
        if ask is not None:
            try:
                if ids is None:  # the list can name servos that are not on the robot. The board knows which answer
                    rows = self._call(ask[0], {"cmd": [{"id": i, "get_position": 1} for i in self.ids]}, wait=2 + 0.3 * len(self.ids))["state"]
                    self.ids = [i for i, row in zip(self.ids, rows, strict=True) if len(row.get("position", [])) == 1] or self.ids
                self._real(tries=2)
                self.felt = True
            except (OSError, KeyError, TypeError, ValueError):
                self._ask = None  # no such service here: the list is all there is
        limits = limits or {}
        self._lo = np.array([limits.get(i, (0, 1000))[0] for i in self.ids], float)
        self._hi = np.array([limits.get(i, (0, 1000))[1] for i in self.ids], float)
        self._sent = np.full(len(self.ids), np.nan)  # where each servo was last told to be, once it has been told
        # A servo that starts outside the range given for it would be dragged into it by the first move
        # of any size. That happened: a step of 20 counts became one of 300. So it is said here instead.
        for i, at, lo, hi in zip(self.ids, self._where(), self._lo, self._hi, strict=True):
            if i in limits and not lo - slack <= at <= hi + slack:
                self.close()
                raise ValueError(f"servo {i} is at {at:.0f}, outside the range {lo:.0f} to {hi:.0f} given for it. Give a range that holds where it is, or put it there first")

    @property
    def motors(self) -> int:
        return len(self.ids)

    def read(self) -> np.ndarray:
        """Where every motor is. Read off the servos twice where that can be done, and a third time if the two differ."""
        if self._ask is None:
            return self._told()
        first, again = self._real(), self._real()
        return again if np.abs(first - again).max() <= STILL else np.median([first, again, self._real()], axis=0)

    def command(self, ticks) -> None:
        """Send every motor to a target and come back once they have all stopped.

        A target outside a servo's range is brought inside it. A servo that
        is already where it was last sent is not told again: told to be
        where it is, it would give a little more under what it carries each
        time. A motor that something stopped is told to stay where it got
        to, so that it does not go on pushing.
        """
        goal = np.clip(np.round(np.asarray(ticks, float)), self._lo, self._hi)
        was = now = last = self.read()
        go = (np.abs(goal - was) >= 1) & (goal != self._sent)
        if not go.any():
            return
        steps = max(1, int(np.ceil(np.abs(goal - was)[go].max() / (self._pace * self._beat))))
        late, held = np.zeros(len(goal), int), np.zeros(len(goal), bool)
        took = self._beat
        for step in range(1, steps + 1):
            began = time.monotonic()
            aim = np.round(was + (goal - was) * step / steps)
            self._move(aim, go & ~held, took)
            time.sleep(self._beat)
            now = self._where()
            stopped = go & ~held & (np.abs(now - aim) > self._behind) & (np.abs(now - last) <= STILL)
            late = np.where(stopped, late + 1, 0)
            self._stay(now, late >= 2, held)
            last, took = now, max(self._beat, time.monotonic() - began)  # asking takes time too, and the next step is given that long
            if held[go].all():
                break
        # Nothing having moved a few times in a row means stopped. One that never settles is given two seconds.
        still, until = 0, time.monotonic() + 2
        while still < SETTLED and time.monotonic() < until:
            time.sleep(self._beat / 2)
            last, now = now, self._where()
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

    def _move(self, aim, which, over=None) -> None:
        rows = [{"id": i, "position": float(p)} for i, p, take in zip(self.ids, aim, which, strict=True) if take]
        if rows:
            self._tell({"op": "publish", "topic": self._to, "msg": {"duration": over or self._beat, "position_unit": "pulse", "position": rows}})

    def _where(self) -> np.ndarray:
        return self._told() if self._ask is None else self._real()

    def _told(self) -> np.ndarray:
        there = self._state()
        return np.array([there[i] for i in self.ids], float)

    def _real(self, tries=3) -> np.ndarray:
        """Every servo's place as the board reads it off the servo. Position is all that is asked for."""
        why = "no answer"
        for _ in range(tries):
            try:
                got = self._call(self._ask[0], {"cmd": [{"id": i, "get_position": 1} for i in self.ids]})
            except OSError as said:
                why = str(said)
                if self._lost is not None:
                    break
                continue
            rows = got.get("state", []) if isinstance(got, dict) else []
            if len(rows) == len(self.ids) and all(len(row.get("position", [])) == 1 for row in rows):
                return np.array([row["position"][0] for row in rows], float)
            why = f"servos {[i for i, row in zip(self.ids, rows, strict=False) if len(row.get('position', [])) != 1]} did not answer"
        raise OSError(f"the board did not say where its servos are: {why}")

    def _call(self, service, args, wait=2.0):
        with self._news:
            self._asked += 1
            mine = f"lamportos{self._asked}"
        self._tell({"op": "call_service", "service": service, "args": args, "id": mine})
        with self._news:
            came = self._news.wait_for(lambda: mine in self._answers or self._lost is not None, wait)
            if self._lost is not None:
                raise OSError(f"the link to the robot went away: {self._lost}")
            if not came:
                raise OSError(f"{service} did not answer in {wait:.0f} s")
            heard = self._answers.pop(mine)
        if not heard.get("result", True):
            raise OSError(f"{service}: {heard.get('values')}")
        return heard.get("values")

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
            elif heard.get("op") == "service_response":
                with self._news:
                    if len(self._answers) > 50:  # answers nobody waited for
                        self._answers.clear()
                    self._answers[heard.get("id")] = heard
                    self._news.notify_all()


class Eye:
    """A depth camera behind the same rosbridge: a topic of sensor_msgs/Image, and the CameraInfo that goes with it.

    look() gives points in the camera's own frame, as every camera in
    cameras.py does. Pictures are only asked for while it looks. At ten a
    second they would fill a wireless link, and one that comes in on a link
    that is kept waiting may be from before the robot stopped.
    """

    def __init__(self, link, topic=DEPTH, info=None, frames=5, wait=5.0):
        self._ours = isinstance(link, str)
        self._link, self._topic, self.frames, self._wait = _open(link) if self._ours else link, topic, frames, wait
        k = self._hear(info or topic.rsplit("/", 1)[0] + "/camera_info", "sensor_msgs/CameraInfo", 1)[0]
        k = k.get("k") or k.get("K")  # ROS 2 writes it small, ROS 1 did not
        self._lens = (k[0], k[4], k[2], k[5])
        if not k[0] > 0:
            raise OSError("the camera does not say what its lens is: the numbers in its camera_info are zero")

    def look(self) -> np.ndarray:
        from .cameras import points, steady

        got = self._hear(self._topic, "sensor_msgs/Image", self.frames + 1)
        return points(steady([_picture(msg) for msg in got[1:]]), *self._lens)  # the first may have been on its way already

    def close(self) -> None:
        if self._ours:
            self._link.close()

    def _hear(self, topic, kind, count) -> list:
        """So many messages of a topic, all sent after this was asked."""
        try:
            while True:
                self._link.recv(timeout=0)  # what was still on its way when the last look was over
        except TimeoutError:
            pass
        self._link.send(json.dumps({"op": "subscribe", "topic": topic, "type": kind, "queue_length": 1}))
        out, until = [], time.monotonic() + self._wait
        try:
            while len(out) < count:
                try:
                    heard = json.loads(self._link.recv(timeout=max(0.0, until - time.monotonic())))
                except TimeoutError:
                    raise OSError(f"{len(out)} of {count} messages came on {topic} in {self._wait:.0f} s. Is the camera running, and is that its topic?") from None
                if heard.get("op") == "publish" and heard.get("topic") == topic:
                    out.append(heard["msg"])
        finally:
            self._link.send(json.dumps({"op": "unsubscribe", "topic": topic}))
        return out


def _picture(msg) -> np.ndarray:
    """A depth picture as ROS sends it, in metres. Nothing read is zero."""
    kinds = {"16UC1": ("u2", 1e-3), "mono16": ("u2", 1e-3), "32FC1": ("f4", 1.0)}  # whole millimetres, or metres
    if msg["encoding"] not in kinds:
        raise OSError(f"the picture on that topic is {msg['encoding']}, and a depth picture is 16UC1 or 32FC1. Is it the colour one?")
    kind, unit = kinds[msg["encoding"]]
    raw = np.frombuffer(base64.b64decode(msg["data"]), np.uint8).reshape(msg["height"], msg["step"])
    size = int(kind[1])
    out = raw[:, : msg["width"] * size].copy().view((">" if msg.get("is_bigendian") else "<") + kind)
    return np.nan_to_num(out.astype(float) * unit, nan=0.0, posinf=0.0, neginf=0.0)


def find(port=9090, wait=0.3, hosts=None) -> list:
    """Robots on this network whose servos sit behind such a controller: (address, servos that answer, whether they are felt).

    Every address on this computer's own network is tried once on the port
    rosbridge usually listens on, and whatever answers is asked which
    servos it has. Nothing is moved.
    """
    found = []
    for host in _listening(_neighbours() if hosts is None else hosts, port, wait):
        url = f"ws://{host}:{port}"
        try:
            servos = Servos(url)
        except (OSError, TimeoutError, ValueError):
            continue  # something else lives on that port, or a bridge with no such controller behind it
        found.append((url, servos.ids, servos.felt))
        servos.close()
    return found


def _neighbours() -> list:
    """This computer, and the other 253 addresses of the network it is on."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))  # nothing is sent: this only asks which of our addresses faces outward
            mine = probe.getsockname()[0]
        except OSError:
            return ["127.0.0.1"]
    net = mine.rsplit(".", 1)[0]
    return ["127.0.0.1"] + [f"{net}.{k}" for k in range(1, 255) if f"{net}.{k}" != mine]


def _listening(hosts, port, wait) -> list:
    import socket
    from concurrent.futures import ThreadPoolExecutor

    def there(host):
        try:
            socket.create_connection((host, port), wait).close()
            return True
        except OSError:
            return False

    hosts = list(hosts)
    with ThreadPoolExecutor(64) as pool:
        return [host for host, up in zip(hosts, pool.map(there, hosts), strict=True) if up]


def _open(url):
    try:
        from websockets.sync.client import connect
    except ImportError:
        raise ImportError("talking to rosbridge takes websockets: pip install websockets") from None
    return connect(url, open_timeout=5, max_size=None).__enter__()  # kept open until close(), not for the length of a with
