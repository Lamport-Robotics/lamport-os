"""The motor half of a body, for the two servo buses most small robots are built on.

Feetech is the STS and SMS series, Dynamixel the X series speaking Protocol
2.0. Either one gives motors, read() and command() the way lamportos/body.py
asks for them, in the servo's own ticks, 4096 to a turn. Add what your
cameras see and it is a body:

    class MyRobot:
        def __init__(self):
            bus = Feetech("/dev/ttyACM0")
            self.motors, self.read, self.command = bus.motors, bus.read, bus.command

        def see(self, centre=None, radius=None): ...

The bytes on the wire are written and read here, with no maker's library in
between. pyserial opens the port, and is only asked for when a port is given
by its path. find() looks on every port for either kind.

Nothing in this file has turned a real servo yet. It has been run against
stand-ins that answer with the same bytes (tests/fakebus.py). The register
addresses are from Feetech's SMS_STS.h and memory table and from the ROBOTIS
e-manual for the X series. The waits and thresholds in command() are first
guesses that a real bus will have to correct.
"""
import time

import numpy as np

PING, READ, WRITE, SYNC_READ, SYNC_WRITE = 0x01, 0x02, 0x03, 0x82, 0x83  # the same numbers on both buses
ALL = 0xFE  # the ID every servo listens to
TRIES = 3  # times a servo is asked before it is given up on
WAIT = 0.03  # seconds an answer is waited for. A servo takes a millisecond or two; a USB adapter can sit on it for sixteen more
STILL = 2  # ticks: a motor that has moved no more than this since it was last asked has not moved
SETTLED = 3  # times in a row nothing has to have moved before a move counts as over
SHORT = 8  # ticks: a motor that stopped further than this from its target was held up by something
SPEED = 650  # ticks a second, about a radian: what gentle() sets, and what the longest wait is worked out from
RAMP = 0.25  # seconds a motor is given to get up to that speed


class BusError(OSError):
    """A servo did not answer, or would not do what it was asked."""


class _Lost(Exception):
    """An answer that did not come, or came damaged. It is asked for again before anyone hears of it."""


class _Bus:
    """What the two kinds of bus have in common. A kind adds how its packets are framed and where its registers are."""

    slack = 2  # ticks a servo may stop short of where it was sent with nothing in its way. A guess: not measured on one yet

    def __init__(self, port, baud, ids=None, as_is=False, pause=0.03):
        self._ours = isinstance(port, str)
        self._port = _open(port, baud) if self._ours else port
        self._where = f" on {port}" if self._ours else ""
        self.pause = pause  # seconds between asking the motors where they are, while they move
        self._together = True  # whether the servos answer when they are all asked at once
        self.ids = self.scan() if ids is None else [int(i) for i in ids]
        self._lo, self._hi = self._range()
        if not as_is:
            self.gentle()

    @property
    def motors(self) -> int:
        return len(self.ids)

    def scan(self, ids=None) -> list:
        """Which IDs have a servo behind them. Each is asked once: a servo that is there answers at once."""
        found = []
        for i in range(self.LAST + 1) if ids is None else ids:
            self._port.reset_input_buffer()
            self._port.write(self._wrap(i, PING))
            try:
                self._reply(i)
                found.append(i)
            except _Lost:
                pass
        return found

    def read(self) -> np.ndarray:
        """Where every motor is, in the servo's own ticks."""
        return self._get_all(self.PRESENT_POSITION)

    def command(self, ticks) -> None:
        """Send every motor to a target and come back once they have all stopped.

        A target the servo cannot take is brought inside what it can, so asking for far past the
        end of a joint is safe. That is how its travel gets found. A motor that something held
        up short of its target is told to stay where it got to, so that it does not go on pushing.
        """
        if not self.ids:
            return
        goal = np.clip(np.round(np.asarray(ticks, float)), self._lo, self._hi)
        was, still = self.read(), 0
        until = time.monotonic() + 2 + 3 * np.abs(goal - was).max() / SPEED
        # A servo that is switched on goes for whatever target it has in it, and one that was off may
        # have an old one. So each is first given the place it is in, then switched on, then sent.
        self._put_all(self.GOAL_POSITION, np.clip(was, self._lo, self._hi))
        self._put_all(self.TORQUE_ENABLE, 1)
        self._put_all(self.GOAL_POSITION, goal)
        # Nothing having moved a few times in a row means stopped. Then the servos' own moving flags
        # are asked as well: a motor that has not started yet looks just like one that has finished.
        # One that never settles is given three times what the move should take, and two seconds.
        while time.monotonic() < until:
            time.sleep(self.pause)
            now = self.read()
            still = still + 1 if np.abs(now - was).max() <= STILL else 0
            was = now
            if still >= SETTLED and not self._get_all(self.MOVING).any():
                break
        stay = np.clip(was, self._lo, self._hi)  # a motor found outside its range is held at the edge of it
        for k in np.flatnonzero(np.abs(was - goal) > SHORT):
            self._put(self.ids[k], self.GOAL_POSITION, stay[k])

    def limp(self) -> None:
        """Switch every motor off. The robot can be moved by hand then, and whatever it held up comes down."""
        self._put_all(self.TORQUE_ENABLE, 0)

    def close(self) -> None:
        """Let go of the port, if it was opened here. The servos stay as they are, holding if they were."""
        if self._ours:
            self._port.close()

    def _take(self, n) -> bytes:
        """The next n bytes on the line."""
        got = b""
        while len(got) < n:
            more = self._port.read(n - len(got))
            if not more:
                raise _Lost("did not answer")
            got += more
        return got

    def _reply(self, servo, size=None) -> bytes:
        """What one servo sent back. Anything else that is on the line before it is passed over."""
        while True:
            who, data = self._unwrap()
            if who == servo:
                if size is not None and len(data) != size:
                    raise _Lost("sent an answer of the wrong length")
                return data

    def _ask(self, servo, what, params=b"", size=0) -> bytes:
        """Send one servo an instruction and return its answer. One that is missing or damaged is asked for again."""
        for _ in range(TRIES):
            self._port.reset_input_buffer()
            self._port.write(self._wrap(servo, what, params))
            try:
                return self._reply(servo, size)
            except _Lost as lost:
                why = str(lost)
        raise BusError(
            f"servo {servo}{self._where} {why}, asked {TRIES} times. "
            "Check its power and its cable, and that no other servo has the same ID."
        )

    def _at(self, *numbers) -> bytes:
        """A register's address, and its length where that is asked for, the way this bus writes them."""
        return b"".join(n.to_bytes(self.WIDE, "little") for n in numbers)

    def _get(self, servo, reg) -> int:
        """One register of one servo."""
        return self._number(self._ask(servo, READ, self._at(*reg), reg[1]))

    def _put(self, servo, reg, value) -> None:
        """Write one register of one servo, and hear it say that it has."""
        self._ask(servo, WRITE, self._at(reg[0]) + self._bytes(value, reg[1]))

    def _get_all(self, reg) -> np.ndarray:
        """One register from every servo.

        They are asked all at once, in one packet however many they are. Some servos do not
        answer that. If asking one at a time works where that did not, it is done that way from
        then on, and if a servo is not there, asking one at a time is what says which.
        """
        if not self.ids:
            return np.zeros(0)
        for _ in range(TRIES if self._together else 0):
            self._port.reset_input_buffer()
            self._port.write(self._wrap(ALL, SYNC_READ, self._at(*reg) + bytes(self.ids)))
            try:
                return np.array([self._number(self._reply(i, reg[1])) for i in self.ids], float)
            except _Lost:
                pass
        got = np.array([self._get(i, reg) for i in self.ids], float)
        self._together = False
        return got

    def _put_all(self, reg, values) -> None:
        """Write one register on every servo with a single packet, so they all start together. Nobody answers it."""
        values = np.broadcast_to(values, len(self.ids))
        each = b"".join(bytes([i]) + self._bytes(v, reg[1]) for i, v in zip(self.ids, values, strict=True))
        self._port.write(self._wrap(ALL, SYNC_WRITE, self._at(*reg) + each))


class Feetech(_Bus):
    """Feetech STS and SMS servos, such as the STS3215.

    port is a path like /dev/ttyACM0, or anything with write(), read(n) and
    reset_input_buffer(). With no ids given the bus is asked who is there,
    which takes a few seconds. as_is leaves torque, speed and acceleration
    the way they are found; otherwise gentle() is called. pause is how long
    to leave between asking the motors where they are while they move.
    """

    WIDE, LAST = 1, 253  # bytes in an address, and the highest ID a servo can have
    # (address, bytes), as in Feetech's SMS_STS.h. The first three outlast the power and are only read here.
    MIN_ANGLE_LIMIT, MAX_ANGLE_LIMIT, PHASE = (9, 2), (11, 2), (18, 1)
    TORQUE_ENABLE, ACC, GOAL_POSITION, GOAL_SPEED, TORQUE_LIMIT = (40, 1), (41, 1), (42, 2), (46, 2), (48, 2)
    PRESENT_POSITION, MOVING = (56, 2), (66, 1)

    def __init__(self, port, baud=1_000_000, ids=None, as_is=False, pause=0.03):
        super().__init__(port, baud, ids, as_is, pause)

    def gentle(self, share=0.25) -> None:
        """Make it harmless for a joint to run into its end stop, or into the rest of the robot.

        Every servo is held to a share of its full torque, to about a radian a second, and to a
        soft start. The servo keeps these until its power goes; nothing is written that outlasts
        that. Each servo is told by itself and has to say that it heard.
        """
        for i in self.ids:
            self._put(i, self.TORQUE_LIMIT, round(1000 * share))  # in thousandths of all it has
            self._put(i, self.ACC, round(SPEED / RAMP / 100))  # in hundreds of ticks a second, every second
            # a servo counts its speed in ticks a second or in fifties of them, and one bit of this byte says which
            fine = self._get(i, self.PHASE) & 4
            self._put(i, self.GOAL_SPEED, SPEED if fine else round(SPEED / 50))

    def _range(self):
        lo, hi = self._get_all(self.MIN_ANGLE_LIMIT), self._get_all(self.MAX_ANGLE_LIMIT)
        free = hi <= lo  # both limits at zero is how one of these is set to turn on and on. Then it takes any number it can be sent
        return np.where(free, -32767.0, lo), np.where(free, 32767.0, hi)

    @staticmethod
    def _wrap(servo, what, params=b"") -> bytes:
        body = bytes([servo, len(params) + 2, what]) + params
        return b"\xff\xff" + body + bytes([~sum(body) & 0xFF])

    def _unwrap(self):
        """The next packet a servo sent: whose it is and what is in it."""
        head = self._take(4)
        while head[:2] != b"\xff\xff" or head[2] == 0xFF:
            head = head[1:] + self._take(1)
        rest = self._take(head[3]) if head[3] >= 2 else b""
        if not rest or ~sum(head[2:] + rest[:-1]) & 0xFF != rest[-1]:
            raise _Lost("sent bytes that do not add up")
        # rest[0] is the servo's health: voltage, heat, load. It says nothing about the packet and is not looked at
        return head[2], rest[1:-1]

    @staticmethod
    def _bytes(value, size) -> bytes:
        value = int(value)
        if value < 0:  # a minus is the top bit set, with the size of the number below it
            value = -value | 0x8000
        return value.to_bytes(size, "little")

    @staticmethod
    def _number(data) -> int:
        value = int.from_bytes(data, "little")
        return -(value & 0x7FFF) if len(data) == 2 and value & 0x8000 else value


class Dynamixel(_Bus):
    """Dynamixel X series servos on Protocol 2.0, such as the XL430 and the XM430.

    port, ids, as_is and pause are as for Feetech. A servo has to be in one
    of its position modes, as it is when new.
    """

    WIDE, LAST = 2, 252
    # (address, bytes), as in the control table for the X series in the ROBOTIS e-manual.
    # Those up to address 63 outlast the power and are only read here.
    DRIVE_MODE, OPERATING_MODE, PWM_LIMIT, CURRENT_LIMIT = (10, 1), (11, 1), (36, 2), (38, 2)
    MAX_POSITION_LIMIT, MIN_POSITION_LIMIT = (48, 4), (52, 4)
    TORQUE_ENABLE, GOAL_PWM, GOAL_CURRENT = (64, 1), (100, 2), (102, 2)
    PROFILE_ACCELERATION, PROFILE_VELOCITY, GOAL_POSITION = (108, 4), (112, 4), (116, 4)
    MOVING, PRESENT_POSITION = (122, 1), (132, 4)
    REFUSALS = {  # what a servo says when it will not do as it was told
        1: "it could not carry it out",
        2: "it does not know the instruction",
        4: "the value is outside what that register takes",
        5: "the value is the wrong length for that register",
        6: "the value is outside the limits set on the servo",
        7: "that register cannot be read or written now",
    }

    def __init__(self, port, baud=57_600, ids=None, as_is=False, pause=0.03):
        super().__init__(port, baud, ids, as_is, pause)

    def gentle(self, share=0.25) -> None:
        """Make it harmless for a joint to run into its end stop, or into the rest of the robot.

        Every servo is held to a share of the voltage it may put on its motor, which is what
        decides how hard it presses when stopped, and to about a radian a second with a soft
        start. The servo keeps these until its power goes; nothing is written that outlasts
        that. Each servo is told by itself and has to say that it heard.
        """
        for i, mode in zip(self.ids, self._mode, strict=True):
            self._put(i, self.GOAL_PWM, round(share * self._get(i, self.PWM_LIMIT)))
            if mode == 5:  # the mode that goes to a position with a set current: there the current is what presses
                self._put(i, self.GOAL_CURRENT, round(share * self._get(i, self.CURRENT_LIMIT)))
            if not self._get(i, self.DRIVE_MODE) & 4:  # set to do its moves in a given time, the next two would mean milliseconds
                self._put(i, self.PROFILE_ACCELERATION, round(SPEED / RAMP * 3600 / 4096 / 214.577))  # in 214.577 turns a minute, every minute
                self._put(i, self.PROFILE_VELOCITY, round(SPEED * 60 / 4096 / 0.229))  # in 0.229 turns a minute

    def _range(self):
        self._mode = [self._get(i, self.OPERATING_MODE) for i in self.ids]
        for i, mode in zip(self.ids, self._mode, strict=True):
            if mode not in (3, 4, 5):
                raise BusError(
                    f"servo {i}{self._where} is in operating mode {mode}, which does not go to a position. "
                    "Set it to position control first."
                )
        lo, hi = self._get_all(self.MIN_POSITION_LIMIT), self._get_all(self.MAX_POSITION_LIMIT)
        turns = np.array(self._mode) != 3  # the modes that count turns go 256 of them either way and do not look at the limits
        return np.where(turns, -1048575.0, lo), np.where(turns, 1048575.0, hi)

    @staticmethod
    def _wrap(servo, what, params=b"") -> bytes:
        # FF FF FD inside a packet would read as the start of the next one, so wherever it turns up a second FD is put after it
        body = (bytes([what]) + params).replace(b"\xff\xff\xfd", b"\xff\xff\xfd\xfd")
        head = b"\xff\xff\xfd\x00" + bytes([servo]) + (len(body) + 2).to_bytes(2, "little")
        return head + body + crc16(head + body).to_bytes(2, "little")

    def _unwrap(self):
        """The next packet a servo sent: whose it is and what is in it."""
        head = self._take(7)
        while head[:4] != b"\xff\xff\xfd\x00":
            head = head[1:] + self._take(1)
        size = int.from_bytes(head[5:], "little")
        rest = self._take(size) if size >= 4 else b""
        if not rest or crc16(head + rest[:-2]) != int.from_bytes(rest[-2:], "little"):
            raise _Lost("sent bytes that do not add up")
        who, body = head[4], rest[:-2].replace(b"\xff\xff\xfd\xfd", b"\xff\xff\xfd")
        if body[0] != 0x55:  # an instruction and not an answer: our own come back down the wire, or somebody else's
            return None, b""
        if body[1] & 0x80:
            raise BusError(
                f"servo {who}{self._where} reports a fault in itself (overload, heat or voltage) and may have "
                "switched its motor off. It goes on saying so until its power has been off and on again."
            )
        if body[1] == 3:
            raise _Lost("says what reached it was damaged")
        if body[1]:
            raise BusError(f"servo {who}{self._where} would not do as it was told: {self.REFUSALS.get(body[1], f'error {body[1]}')}.")
        return who, body[2:]

    @staticmethod
    def _bytes(value, size) -> bytes:
        return (int(value) % (1 << 8 * size)).to_bytes(size, "little")

    @staticmethod
    def _number(data) -> int:
        return int.from_bytes(data, "little", signed=len(data) > 1)


class Several:
    """More than one bus as one set of motors, in the order the buses are given."""

    def __init__(self, buses):
        self.buses = list(buses)
        self.slack = max((getattr(bus, "slack", 0) for bus in self.buses), default=0)

    @property
    def motors(self) -> int:
        return sum(bus.motors for bus in self.buses)

    def read(self) -> np.ndarray:
        return np.concatenate([bus.read() for bus in self.buses])

    def command(self, ticks) -> None:
        """One bus after another: the motors on a bus move together, and the next bus waits for them."""
        ticks, k = np.asarray(ticks, float), 0
        for bus in self.buses:
            bus.command(ticks[k : k + bus.motors])
            k += bus.motors

    def limp(self) -> None:
        for bus in self.buses:
            bus.limp()

    def close(self) -> None:
        for bus in self.buses:
            bus.close()


def find(ids=range(21), ports=None) -> list:
    """Look for servos on this computer's serial ports: [(port, kind, baud, ids), ...].

    kind is "Feetech" or "Dynamixel", the name of the class here that talks to them, and the
    other three are what that class takes. Each port is tried with both kinds at the speeds they
    are usually set to. Only low IDs are asked at first, since servos come as ID 1 and get
    numbered up from there; where one answers, every ID is asked.

    Unless ports are named, the ones tried are the USB adapters, which is how a servo bus is
    plugged in. Whatever else sits on one of those gets a few stray bytes written to it.
    """
    if ports is None:
        ports = [p.device for p in _pyserial().tools.list_ports.comports() if p.vid is not None]
    usual = [(Feetech, 1_000_000), (Feetech, 115_200)]
    usual += [(Dynamixel, 57_600), (Dynamixel, 1_000_000), (Dynamixel, 115_200), (Dynamixel, 2_000_000)]
    found = []
    for port in ports:
        for kind, baud in usual:
            try:
                bus = kind(port, baud, ids=[], as_is=True)
                try:
                    here = bus.scan() if bus.scan(ids) else []
                finally:
                    bus.close()
            except BusError:  # a servo is there and has something to say
                raise
            except (OSError, ValueError):  # the port will not open, or not at this speed, or it went away
                continue
            if here:
                found.append((port, kind.__name__, baud, here))
                break
    return found


def crc16(data) -> int:
    """The two bytes a Dynamixel packet ends on: a CRC-16 with the polynomial 0x8005, started at zero."""
    crc = 0
    for byte in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC[(crc >> 8) ^ byte]
    return crc


def _table() -> list:
    """That CRC for each single byte, worked out once."""
    out = []
    for n in range(256):
        crc = n << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x8005 if crc & 0x8000 else crc << 1) & 0xFFFF
        out.append(crc)
    return out


_CRC = _table()


def _pyserial():
    try:
        import serial
        import serial.tools.list_ports
    except ImportError:
        raise ImportError("talking to servos over a serial port takes pyserial: pip install pyserial") from None
    return serial


def _open(port, baud):
    """A serial port by its path."""
    return _pyserial().Serial(port, baud, timeout=WAIT)
