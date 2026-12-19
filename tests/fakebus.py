"""Servo buses with no servos on them.

A stand-in serial port for each kind of bus lamportos.servos speaks. It takes
the instruction packets written to it, keeps a table of registers for every
servo and answers with status packets framed the way the real ones are.
Behind it stands anything with motors, read() and command(): a goal position
written to a servo becomes a command there, and a servo's present position is
what that reads.

Whatever stands behind counts in ticks of its own. Each motor is shifted by a
whole number of them, so that its start pose lies in the middle of the
servo's range. Nothing is scaled and nothing is lost.

The framing and the checks are written out again here on purpose, and not
taken from lamportos.servos. The two have to agree byte for byte.
"""
import numpy as np

PING, READ, WRITE, SYNC_READ, SYNC_WRITE, ALL = 0x01, 0x02, 0x03, 0x82, 0x83, 0xFE
MIDDLE = 2048  # of a servo that counts 4096 to the turn


class _FakeBus:
    """A port, the servos on it, and whatever it is they turn."""

    def __init__(self, body, ids=None, step=np.inf, late=0):
        self.body = body
        self.ids = list(range(1, body.motors + 1)) if ids is None else list(ids)
        self.shift = (MIDDLE - np.round(np.asarray(body.read(), float))).astype(int)
        # What stands behind moves at once. What the servos say can be made to trail it, so that there
        # is something to wait for: step is how many ticks a servo has got on each time it is asked
        # where it is, late how many times it is asked before it starts. Its moving flag is up meanwhile.
        self.step, self.late = step, late
        self._shown, self._wait = self.where(), np.zeros(len(self.ids), int)
        self.table = {}
        for k, i in enumerate(self.ids):
            self.table[i] = bytearray(256)
            for reg, value in self.START.items():
                self.put(i, reg, value)
            self.put(i, self.GOAL, self._shown[k])
        self.dead = set()  # servos that say nothing
        self.health = {}  # for a servo, the error byte it sends with every answer
        self.spoil = 0  # how many of the next answers go out with their check wrong
        self.together = True  # whether servos answer when they are all asked at once
        self.heard = []  # every instruction that arrived whole: (servo, instruction, parameters)
        self.refused = 0  # goals outside a servo's range, which it does not go to
        self.holds = True  # whether a servo that is switched on stays where it is. If not, it goes for the goal it had
        self.closed = False
        self._out = b""

    def where(self) -> np.ndarray:
        """Where the motors really are, in servo ticks."""
        return np.asarray(self.body.read(), float) + self.shift

    def look(self, servo, reg) -> int:
        """A register, as a number."""
        return self._number(self.table[servo][reg[0] : reg[0] + reg[1]])

    def put(self, servo, reg, value) -> None:
        self.table[servo][reg[0] : reg[0] + reg[1]] = self._bytes(int(value), reg[1])

    # the port

    def write(self, data) -> int:
        got = self._parse(bytes(data))
        if got:
            self.heard.append(got)
            self._do(*got)
        return len(data)

    def read(self, n) -> bytes:
        out, self._out = self._out[:n], self._out[n:]
        return out

    def reset_input_buffer(self) -> None:
        self._out = b""

    def close(self) -> None:
        self.closed = True

    # the servos

    def _do(self, servo, what, params) -> None:
        number = lambda k: int.from_bytes(params[k * self.WIDE : (k + 1) * self.WIDE], "little")
        mine, rest = servo in self.table, params[2 * self.WIDE :]
        if what == PING and mine:
            self._say(servo, self.HELLO)
        elif what == READ and mine:
            self._say(servo, self._read(servo, number(0), number(1)))
        elif what == WRITE and mine:
            if self._write(servo, number(0), params[self.WIDE :]):
                self._go()
            self._say(servo)
        elif what == SYNC_READ and servo == ALL and self.together:
            for i in rest:
                if i in self.table:
                    self._say(i, self._read(i, number(0), number(1)))
        elif what == SYNC_WRITE and servo == ALL:
            each = number(1) + 1
            told = [self._write(rest[n], number(0), rest[n + 1 : n + each]) for n in range(0, len(rest), each) if rest[n] in self.table]
            if any(told):
                self._go()

    def _say(self, servo, data=b"") -> None:
        if servo in self.dead:
            return
        frame = self._frame(servo, self.health.get(servo, 0), data)
        if self.spoil:
            self.spoil -= 1
            frame[-1] ^= 0x10
        self._out += bytes(frame)

    def _read(self, servo, addr, size) -> bytes:
        k = self.ids.index(servo)
        real, (place, _) = self.where()[k], self.PRESENT
        if addr <= place < addr + size:  # asked where it is
            if self._wait[k]:
                self._wait[k] -= 1
            else:
                self._shown[k] += np.clip(real - self._shown[k], -self.step, self.step)
        self.put(servo, self.PRESENT, self._shown[k])
        self.put(servo, self.MOVING, self._shown[k] != real)
        return bytes(self.table[servo][addr : addr + size])

    def _write(self, servo, addr, data) -> bool:
        """Put bytes in a servo's table. Says whether that gave the servo somewhere to go."""
        k, (place, _) = self.ids.index(servo), self.GOAL
        goal, on = self.look(servo, self.GOAL), self.look(servo, self.TORQUE)
        self.table[servo][addr : addr + len(data)] = data
        if addr <= place < addr + len(data):
            lo, hi = self._span(servo)
            if not lo <= self.look(servo, self.GOAL) <= hi:
                self.put(servo, self.GOAL, goal)
                self.refused += 1
                return False
            self._wait[k] = self.late
            return True
        if self.look(servo, self.TORQUE) and not on:
            if not self.holds:
                return True
            self.put(servo, self.GOAL, self.where()[k])
        return False

    def _go(self) -> None:
        """Every servo that is switched on goes for the goal in its table."""
        want = np.asarray(self.body.read(), float)
        for k, i in enumerate(self.ids):
            if self.look(i, self.TORQUE):
                want[k] = self.look(i, self.GOAL) - self.shift[k]
        self.body.command(want)


class FakeFeetech(_FakeBus):
    """STS and SMS servos: addresses of one byte, a sum for a check, a minus kept in the top bit."""

    WIDE, HELLO = 1, b""
    LOWEST, HIGHEST, MAX_TORQUE, PHASE = (9, 2), (11, 2), (16, 2), (18, 1)  # (address, bytes) in a servo's table
    TORQUE, ACC, GOAL, GOAL_SPEED, TORQUE_LIMIT = (40, 1), (41, 1), (42, 2), (46, 2), (48, 2)
    PRESENT, MOVING = (56, 2), (66, 1)
    # what a servo has in it when it is switched on. This phase is speeds in ticks a second, and a speed of zero for flat out
    START = {HIGHEST: 4095, MAX_TORQUE: 1000, PHASE: 12, TORQUE_LIMIT: 1000}

    def _span(self, servo):
        lo, hi = self.look(servo, self.LOWEST), self.look(servo, self.HIGHEST)
        return (lo, hi) if lo < hi else (-32767, 32767)  # with both limits at zero it turns on and on

    def _parse(self, data):
        if len(data) < 6 or data[:2] != b"\xff\xff" or data[3] != len(data) - 4 or data[-1] != 255 - sum(data[2:-1]) % 256:
            return None
        return data[2], data[4], data[5:-1]

    def _frame(self, servo, error, data) -> bytearray:
        body = bytes([servo, len(data) + 2, error]) + data
        return bytearray(b"\xff\xff" + body + bytes([255 - sum(body) % 256]))

    def _bytes(self, value, size) -> bytes:
        return (abs(value) | (0x8000 if value < 0 else 0)).to_bytes(size, "little")

    def _number(self, data) -> int:
        value = int.from_bytes(data, "little")
        return -(value - 0x8000) if len(data) == 2 and value >= 0x8000 else value


class FakeDynamixel(_FakeBus):
    """X series servos on Protocol 2.0: addresses of two bytes, a CRC for a check, FD put in where a packet seems to start."""

    WIDE, HELLO = 2, bytes([0xFC, 0x03, 45])  # model number 1020, firmware 45
    MODEL, DRIVE_MODE, OPERATING_MODE, PWM_LIMIT, CURRENT_LIMIT = (0, 2), (10, 1), (11, 1), (36, 2), (38, 2)
    HIGHEST, LOWEST = (48, 4), (52, 4)
    TORQUE, GOAL_PWM, GOAL_CURRENT = (64, 1), (100, 2), (102, 2)
    PROFILE_ACCELERATION, PROFILE_VELOCITY, GOAL = (108, 4), (112, 4), (116, 4)
    MOVING, PRESENT = (122, 1), (132, 4)
    START = {MODEL: 1020, OPERATING_MODE: 3, PWM_LIMIT: 885, CURRENT_LIMIT: 1193, HIGHEST: 4095, GOAL_PWM: 885, GOAL_CURRENT: 1193}

    def _span(self, servo):
        if self.look(servo, self.OPERATING_MODE) != 3:  # the modes that count turns
            return -1048575, 1048575
        return self.look(servo, self.LOWEST), self.look(servo, self.HIGHEST)

    def _parse(self, data):
        if len(data) < 10 or data[:4] != b"\xff\xff\xfd\x00" or int.from_bytes(data[5:7], "little") != len(data) - 7:
            return None
        if crc(data[:-2]) != int.from_bytes(data[-2:], "little"):
            return None
        body = data[7:-2].replace(b"\xff\xff\xfd\xfd", b"\xff\xff\xfd")
        return data[4], body[0], body[1:]

    def _frame(self, servo, error, data) -> bytearray:
        body = (bytes([0x55, error]) + data).replace(b"\xff\xff\xfd", b"\xff\xff\xfd\xfd")
        head = b"\xff\xff\xfd\x00" + bytes([servo]) + (len(body) + 2).to_bytes(2, "little")
        return bytearray(head + body + crc(head + body).to_bytes(2, "little"))

    def _bytes(self, value, size) -> bytes:
        return value.to_bytes(size, "little", signed=value < 0)

    def _number(self, data) -> int:
        return int.from_bytes(data, "little", signed=len(data) > 1)


def crc(data) -> int:
    """CRC-16 with the polynomial 0x8005, a bit at a time from the top, started at zero."""
    out = 0
    for byte in data:
        out ^= byte << 8
        for _ in range(8):
            out = (out << 1 ^ 0x8005 if out & 0x8000 else out << 1) & 0xFFFF
    return out
