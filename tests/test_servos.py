"""The servo buses, byte for byte, with a stand-in on the other end of the wire."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from arm import ARM
from fakebus import FakeDynamixel, FakeFeetech

from lamportos import discover, servos
from lamportos.body import check
from lamportos.servos import PING, READ, SYNC_READ, SYNC_WRITE, WRITE, BusError, Dynamixel, Feetech
from lamportos.sim import SimBody

KINDS = {"feetech": (Feetech, FakeFeetech), "dynamixel": (Dynamixel, FakeDynamixel)}


@pytest.fixture(params=list(KINDS))
def kind(request):
    return KINDS[request.param]


class Rods:
    """Three motors that go where they are sent, each as far as an end stop a little way to either side."""

    def __init__(self, reach=300.0):
        self.at = np.array([120.0, -4000.0, 9000.0])  # in ticks of their own, nothing like a servo's
        self.lo, self.hi, self.motors = self.at - reach, self.at + reach, 3

    def read(self):
        return self.at.copy()

    def command(self, ticks):
        self.at = np.clip(np.round(np.asarray(ticks, float)), self.lo, self.hi)


class Line:
    """A port with some bytes waiting on it and nobody at the other end."""

    def __init__(self, waiting=b""):
        self.waiting = waiting

    def write(self, data):
        return len(data)

    def read(self, n):
        out, self.waiting = self.waiting[:n], self.waiting[n:]
        return out

    def reset_input_buffer(self):
        pass


class Wired:
    """A body with its motors on a servo bus and its cameras where they were."""

    def __init__(self, bus, body):
        self.motors, self.read, self.command, self.see = bus.motors, bus.read, bus.command, body.see


def wire(kind, body=None, ids=(1, 2, 3), as_is=False, **trailing):
    """A body, the stand-in bus in front of it, and the real thing talking to that."""
    Bus, Fake = kind
    body = body or Rods()
    fake = Fake(body, ids, **trailing)
    return body, fake, Bus(fake, ids=ids, as_is=as_is, pause=0)


def test_feetech_packets_are_the_ones_in_its_manual():
    h = bytes.fromhex
    assert Feetech._wrap(1, PING) == h("ff ff 01 02 01 fb")
    assert Feetech._wrap(1, READ, h("38 02")) == h("ff ff 01 04 02 38 02 be")
    assert Feetech._wrap(1, WRITE, h("2a 00 08 00 00 e8 03")) == h("ff ff 01 09 03 2a 00 08 00 00 e8 03 d5")
    assert Feetech._wrap(0xFE, SYNC_READ, h("38 08 01 02")) == h("ff ff fe 06 82 38 08 01 02 36")
    four = b"".join(bytes([i]) + h("00 08 00 00 e8 03") for i in (1, 2, 3, 4))
    assert Feetech._wrap(0xFE, SYNC_WRITE, h("2a 06") + four) == h("ff ff fe 20 83 2a 06") + four + h("58")
    bus = Feetech(Line(h("ff ff 01 04 00 18 05 dd")), ids=[], as_is=True)
    assert bus._unwrap() == (1, h("18 05")) and bus._number(h("18 05")) == 1304


def test_dynamixel_packets_are_the_ones_in_its_manual():
    h = bytes.fromhex
    assert Dynamixel._wrap(1, PING) == h("ff ff fd 00 01 03 00 01 19 4e")
    assert Dynamixel._wrap(1, READ, h("84 00 04 00")) == h("ff ff fd 00 01 07 00 02 84 00 04 00 1d 15")
    assert Dynamixel._wrap(1, WRITE, h("74 00 00 02 00 00")) == h("ff ff fd 00 01 09 00 03 74 00 00 02 00 00 ca 89")
    assert Dynamixel._wrap(0xFE, SYNC_READ, h("84 00 04 00 01 02")) == h("ff ff fd 00 fe 09 00 82 84 00 04 00 01 02 ce fa")
    two = h("74 00 04 00 01 96 00 00 00 02 aa 00 00 00")
    assert Dynamixel._wrap(0xFE, SYNC_WRITE, two) == h("ff ff fd 00 fe 11 00 83") + two + h("82 87")
    bus = Dynamixel(Line(h("ff ff fd 00 01 08 00 55 00 a6 00 00 00 8c c0")), ids=[], as_is=True)
    assert bus._unwrap() == (1, h("a6 00 00 00")) and bus._number(h("a6 00 00 00")) == 166
    bus = Dynamixel(Line(h("ff ff fd 00 01 07 00 55 00 06 04 26 65 5d")), ids=[], as_is=True)
    assert bus._unwrap() == (1, h("06 04 26"))  # what a servo says to a ping: its model and firmware


def test_a_dynamixel_packet_never_has_the_start_of_another_inside_it():
    params = bytes.fromhex("74 00 ff ff fd 00")
    packet = Dynamixel._wrap(1, WRITE, params)
    assert packet[7:-2] == bytes.fromhex("03 74 00 ff ff fd fd 00")  # one FD more after the three that look like a start
    assert packet[5:7] == bytes([10, 0])  # and the length counts it
    assert FakeDynamixel(Rods())._parse(packet) == (1, WRITE, params)


def test_what_one_end_frames_the_other_reads(kind):
    Bus, Fake = kind
    fake, line = Fake(Rods()), Line()
    bus = Bus(line, ids=[], as_is=True)
    for inside in (b"", b"\x00", b"\xff\xff\xfd", b"\xff\xff\xfd\xfd", b"\xff\xff\xff\xfd\x00\xff\xff\xfd", bytes(range(56, 256))):
        assert fake._parse(bus._wrap(7, WRITE, inside)) == (7, WRITE, inside)
        line.waiting = bytes(fake._frame(7, 0, inside))
        assert bus._unwrap() == (7, inside)


def test_a_reply_with_one_bit_wrong_is_not_believed(kind):
    Bus, Fake = kind
    line = Line()
    bus, good = Bus(line, ids=[], as_is=True), Fake(Rods())._frame(7, 0, bytes([0x34, 0x12, 0xFF, 0x07]))
    for place in range(len(good)):
        for bit in range(8):
            bad = bytearray(good)
            bad[place] ^= 1 << bit
            line.waiting = bytes(bad)
            with pytest.raises(servos._Lost):
                bus._unwrap()


def test_what_else_is_on_the_line_before_an_answer_is_passed_over(kind):
    Bus, Fake = kind
    fake, line = Fake(Rods()), Line()
    bus = Bus(line, ids=[], as_is=True)
    line.waiting = b"\x00\xff\x13" + bytes(fake._frame(9, 0, b"\x01\x02") + fake._frame(7, 0, b"\x03\x04"))
    assert bus._reply(7, 2) == b"\x03\x04"  # after some noise, and something another servo had said
    line.waiting = bytes(fake._frame(7, 0, b"\x05"))
    with pytest.raises(servos._Lost):
        bus._reply(7, 2)  # an answer to some other question


def test_numbers_keep_their_sign_on_the_way_through(kind):
    Bus, Fake = kind
    bus, fake = Bus(Line(), ids=[], as_is=True), Fake(Rods())
    size = Bus.GOAL_POSITION[1]
    for value in (0, 1, 2047, 4095, -1, -52, -4095, 30000, -30000):
        assert bus._number(bus._bytes(value, size)) == value
        assert fake._number(bus._bytes(value, size)) == value and bus._number(fake._bytes(value, size)) == value


def test_a_scan_finds_who_is_there(kind):
    Bus, Fake = kind
    fake = Fake(Rods(), ids=[9, 2, 31])
    bus = Bus(fake, pause=0)
    assert bus.ids == [2, 9, 31] and bus.motors == 3
    assert np.array_equal(bus.read(), fake.where()[[1, 0, 2]])


def test_read_says_where_the_body_is(kind):
    rods, fake, bus = wire(kind)
    assert np.array_equal(bus.read(), [2048, 2048, 2048]) and bus.read().dtype == float
    rods.at += [5, -17, 300]  # moved by hand
    assert np.array_equal(bus.read(), [2053, 2031, 2348])
    rods.at[1] -= 2083  # and turned back past where the servo counts from
    assert bus.read()[1] == -52


def test_command_gets_there_and_comes_back(kind):
    rods, fake, bus = wire(kind)
    start = rods.read()
    bus.command(bus.read() + [50, -80, 120])
    assert np.array_equal(rods.at - start, [50, -80, 120])
    assert np.array_equal(bus.read(), [2098, 1968, 2168])
    targets = [p for _, what, p in fake.heard if what == SYNC_WRITE and p[0] == fake.GOAL[0]]
    assert len(targets) == 2  # where they are, before they are switched on. Then the targets in one packet, so the motors set off together


def test_a_servo_with_an_old_target_in_it_does_not_jump_when_it_is_switched_on(kind):
    rods, fake, bus = wire(kind)
    fake.holds = False  # this kind goes for whatever goal it has the moment it is switched on
    for i in fake.ids:
        fake.put(i, fake.GOAL, 1900)  # left there by whoever had the robot before
    start, been = rods.read(), []
    told = rods.command
    rods.command = lambda ticks: (been.append(np.array(ticks, float)), told(ticks))[1]
    bus.command(bus.read() + [0, 30, 0])
    assert np.array_equal(rods.at - start, [0, 30, 0])
    assert all(np.abs(at - start).max() <= 30 for at in been)  # at no point was any motor sent off to 1900


def test_a_motor_held_up_by_an_end_stop_is_reported_where_it_stopped_and_told_to_hold(kind):
    rods, fake, bus = wire(kind)
    want = bus.read() + [1e7, 0, -40]
    bus.command(want)
    assert np.array_equal(bus.read(), [2348, 2048, 2008])
    assert fake.look(1, fake.GOAL) == 2348  # and no longer the far end of its range, which it was sent towards
    assert fake.look(3, fake.GOAL) == 2008
    assert fake.refused == 0  # nothing was asked of a servo that a servo does not take
    bus.command(want - [2e7, 0, 0])
    assert np.array_equal(bus.read(), [1748, 2048, 2008]) and fake.look(1, fake.GOAL) == 1748


def test_a_motor_found_outside_its_range_is_held_at_the_edge_of_it(kind):
    rods, fake, bus = wire(kind)
    rods.at[0] -= 2100  # turned by hand to below where the servo counts from
    rods.lo[0] = rods.hi[0] = rods.at[0]  # and stuck there
    bus.command([2148, 2048, 2048])
    assert bus.read()[0] == -52 and fake.look(1, fake.GOAL) == 0
    assert fake.refused == 0


def test_a_target_is_brought_inside_the_limits_set_on_the_servo(kind):
    Bus, Fake = kind
    fake = Fake(Rods(reach=5000))
    fake.put(2, fake.LOWEST, 1900)
    fake.put(2, fake.HIGHEST, 2500)
    bus = Bus(fake, ids=[1, 2, 3], pause=0)
    bus.command(bus.read() + [1e7, 1e7, 0])
    assert np.array_equal(bus.read(), [4095, 2500, 2048])
    bus.command(bus.read() - [1e7, 1e7, 0])
    assert np.array_equal(bus.read(), [0, 1900, 2048])
    assert fake.refused == 0


def test_a_servo_set_to_turn_on_and_on_is_not_held_to_one_turn(kind):
    Bus, Fake = kind
    fake = Fake(Rods(reach=5000))
    if Fake is FakeFeetech:
        fake.put(1, fake.HIGHEST, 0)
    else:
        fake.put(1, fake.OPERATING_MODE, 4)
    bus = Bus(fake, ids=[1, 2, 3], pause=0)
    bus.command(bus.read() + [1e7, 0, 0])
    assert np.array_equal(bus.read(), [7048, 2048, 2048]) and fake.refused == 0


def test_a_damaged_reply_is_asked_for_again(kind):
    rods, fake, bus = wire(kind)
    fake.spoil = 2
    assert np.array_equal(bus.read(), [2048, 2048, 2048])
    fake.spoil = 2
    bus.gentle()  # here each servo is spoken to by itself
    assert fake.spoil == 0


def test_a_servo_that_does_not_answer_is_named(kind):
    rods, fake, bus = wire(kind)
    fake.dead.add(2)
    with pytest.raises(BusError, match="servo 2 did not answer"):
        bus.read()
    with pytest.raises(BusError, match="servo 2 did not answer"):
        bus.command([2048, 2048, 2048])


def test_a_servo_whose_answers_never_add_up_is_named(kind):
    rods, fake, bus = wire(kind)
    fake.spoil = 99
    with pytest.raises(BusError, match="servo 1 sent bytes that do not add up"):
        bus.read()


def test_servos_that_do_not_answer_all_at_once_are_asked_one_by_one(kind):
    Bus, Fake = kind
    fake = Fake(Rods())
    fake.together = False
    bus = Bus(fake, ids=[1, 2, 3], pause=0)
    asked = lambda: sum(what == SYNC_READ for _, what, _ in fake.heard)
    tried = asked()
    assert tried == servos.TRIES  # that way was tried when the bus was opened, and given up
    bus.command(bus.read() + 30)
    assert np.array_equal(bus.read(), [2078, 2078, 2078]) and asked() == tried


def test_command_waits_for_motors_that_take_their_time(kind):
    rods, fake, bus = wire(kind, step=40)
    bus.command(bus.read() + [250, 0, -90])
    assert [fake.look(i, fake.PRESENT) for i in fake.ids] == [2298, 2048, 1958]  # the last thing each servo said: it was there


def test_a_motor_that_has_not_started_yet_is_not_taken_to_have_stopped(kind):
    rods, fake, bus = wire(kind, step=40, late=6)
    bus.command(bus.read() + [250, 0, 0])
    assert fake.look(1, fake.PRESENT) == 2298


def test_a_motor_that_never_settles_is_not_waited_for_for_ever(kind, monkeypatch):
    clock = iter(range(10**6))
    monkeypatch.setattr(servos, "time", SimpleNamespace(monotonic=lambda: float(next(clock)), sleep=lambda s: None))
    looks = []
    for far in (10, 1300):
        rods, fake, bus = wire(kind, step=1e-6)  # it says it is on its way, and comes no nearer
        bus.command(bus.read() + [far, 0, 0])
        looks.append(sum(what in (READ, SYNC_READ) for _, what, _ in fake.heard))
        assert fake.look(1, fake.GOAL) == 2048  # given up on, it is told to stay where it says it is
    assert looks[0] < looks[1]  # the further it had to go, the longer it was given


def test_limp_switches_the_motors_off_and_a_command_switches_them_on(kind):
    rods, fake, bus = wire(kind)
    on = lambda: [fake.look(i, fake.TORQUE) for i in fake.ids]
    assert on() == [0, 0, 0]  # opening the bus does not make the robot go stiff
    bus.command(bus.read() + 10)
    assert on() == [1, 1, 1]
    bus.limp()
    assert on() == [0, 0, 0]


def test_a_port_that_was_handed_over_open_is_left_open(kind):
    rods, fake, bus = wire(kind)
    bus.close()
    assert not fake.closed


def test_feetech_servos_are_made_gentle_unless_told_to_leave_them():
    rods, fake, bus = wire(KINDS["feetech"])
    kept = lambda i: (fake.look(i, fake.TORQUE_LIMIT), fake.look(i, fake.GOAL_SPEED), fake.look(i, fake.ACC))
    assert [kept(i) for i in fake.ids] == [(250, 650, 26)] * 3
    bus.gentle(0.5)
    assert kept(2) == (500, 650, 26)
    rods, fake, bus = wire(KINDS["feetech"], as_is=True)
    assert [kept(i) for i in fake.ids] == [(1000, 0, 0)] * 3


def test_a_feetech_that_counts_its_speed_in_fifties_is_given_the_same_speed():
    fake = FakeFeetech(Rods())
    fake.put(2, fake.PHASE, 8)
    Feetech(fake, ids=[1, 2, 3], pause=0)
    assert [fake.look(i, fake.GOAL_SPEED) for i in fake.ids] == [650, 13, 650]


def test_dynamixel_servos_are_made_gentle_unless_told_to_leave_them():
    rods, fake, bus = wire(KINDS["dynamixel"])
    kept = lambda i: (fake.look(i, fake.GOAL_PWM), fake.look(i, fake.PROFILE_VELOCITY), fake.look(i, fake.PROFILE_ACCELERATION))
    assert [kept(i) for i in fake.ids] == [(221, 42, 11)] * 3
    assert fake.look(1, fake.GOAL_CURRENT) == 1193  # not the thing that presses in this mode, and left alone
    bus.gentle(0.5)
    assert kept(2) == (442, 42, 11)
    rods, fake, bus = wire(KINDS["dynamixel"], as_is=True)
    assert [kept(i) for i in fake.ids] == [(885, 0, 0)] * 3


def test_a_dynamixel_that_goes_by_current_has_its_current_held_down_too():
    fake = FakeDynamixel(Rods())
    fake.put(2, fake.OPERATING_MODE, 5)
    Dynamixel(fake, ids=[1, 2, 3], pause=0)
    assert [fake.look(i, fake.GOAL_CURRENT) for i in fake.ids] == [1193, 298, 1193]
    assert [fake.look(i, fake.GOAL_PWM) for i in fake.ids] == [221, 221, 221]


def test_a_dynamixel_set_to_move_by_the_clock_keeps_its_times():
    fake = FakeDynamixel(Rods())
    fake.put(1, fake.DRIVE_MODE, 4)
    fake.put(1, fake.PROFILE_VELOCITY, 1500)  # milliseconds for a whole move, on this one
    Dynamixel(fake, ids=[1, 2, 3], pause=0)
    assert [fake.look(i, fake.PROFILE_VELOCITY) for i in fake.ids] == [1500, 42, 42]
    assert [fake.look(i, fake.GOAL_PWM) for i in fake.ids] == [221, 221, 221]


def test_a_dynamixel_that_does_not_go_to_positions_is_turned_down():
    fake = FakeDynamixel(Rods())
    fake.put(3, fake.OPERATING_MODE, 1)
    with pytest.raises(BusError, match="servo 3 is in operating mode 1"):
        Dynamixel(fake, ids=[1, 2, 3], pause=0)


def test_a_dynamixel_that_reports_a_fault_or_refuses_is_named():
    rods, fake, bus = wire(KINDS["dynamixel"])
    fake.health[2] = 0x80
    with pytest.raises(BusError, match="servo 2 reports a fault"):
        bus.read()
    fake.health = {3: 7}
    with pytest.raises(BusError, match="servo 3 would not do as it was told: that register cannot"):
        bus.read()


def test_a_feetech_that_says_it_is_unwell_is_still_listened_to():
    rods, fake, bus = wire(KINDS["feetech"])
    fake.health[2] = 0x20  # under load, by its own account
    bus.command(bus.read() + 15)
    assert np.array_equal(bus.read(), [2063, 2063, 2063])


def plug(monkeypatch, there):
    """Give the computer three serial ports. Two are USB adapters: one with nothing on it, and /dev/arm with this bus on it at 115200 baud."""
    opened, nobody = [], type(there)(Rods(), ids=[])

    def open_port(port, baud, timeout):
        opened.append((port, baud))
        return there if (port, baud) == ("/dev/arm", 115_200) else nobody

    port = lambda device, vid=0x1A86: SimpleNamespace(device=device, vid=vid)
    ports = SimpleNamespace(comports=lambda: [port("/dev/other"), port("/dev/built-in", None), port("/dev/arm")])
    monkeypatch.setattr(servos, "_pyserial", lambda: SimpleNamespace(Serial=open_port, tools=SimpleNamespace(list_ports=ports)))
    return opened


def test_find_says_what_is_on_which_port(kind, monkeypatch):
    Bus, Fake = kind
    there = Fake(Rods(), ids=[1, 2, 40])
    opened = plug(monkeypatch, there)
    assert servos.find() == [("/dev/arm", Bus.__name__, 115_200, [1, 2, 40])]  # 40 was only asked once 1 had answered
    assert there.closed and len([o for o in opened if o[0] == "/dev/other"]) == 6
    assert "/dev/built-in" not in [port for port, _ in opened]  # not a USB adapter, so nothing was written to it
    there.closed = False
    assert servos.find(ports=["/dev/arm"])[0][3] == [1, 2, 40] and there.closed
    bus = Bus("/dev/arm", 115_200, ids=[1, 2, 40], pause=0)  # and what it returns is what opens the bus
    assert bus.motors == 3
    there.dead.add(2)
    with pytest.raises(BusError, match="servo 2 on /dev/arm did not answer"):
        bus.read()


def test_find_passes_on_what_a_servo_has_to_say_for_itself(monkeypatch):
    there = FakeDynamixel(Rods())
    there.health[1] = 0x80
    plug(monkeypatch, there)
    with pytest.raises(BusError, match="servo 1 on /dev/arm reports a fault"):
        servos.find()
    assert there.closed


def test_without_pyserial_it_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "serial", None)
    with pytest.raises(ImportError, match="pip install pyserial"):
        Feetech("/dev/ttyACM0")
    with pytest.raises(ImportError, match="pip install pyserial"):
        servos.find()


def test_a_body_on_a_bus_passes_the_check(kind):
    sim, fake, bus = wire(kind, SimBody(ARM, seed=3, cameras=6, pixels=64), ids=range(1, 6))
    for ok, line in check(Wired(bus, sim)):
        assert ok, line


@pytest.fixture(scope="module", params=list(KINDS))
def run(request):
    """The small arm, learned with its motors behind a bus and its cameras straight from the simulator."""
    sim = SimBody(ARM, seed=3, cameras=14, pixels=160)
    _, fake, bus = wire(KINDS[request.param], sim, ids=range(1, sim.motors + 1))
    return discover(Wired(bus, sim)), sim.truth(), fake


def test_through_the_bus_the_chain_is_found(run):
    skeleton, truth, fake = run
    assert all(j.seen for j in skeleton.joints)
    assert [j.parent for j in skeleton.joints] == truth["parent"]
    assert [j.kind == "hinge" for j in skeleton.joints] == list(truth["hinge"])


def test_through_the_bus_axes_and_units_come_out(run):
    skeleton, truth, fake = run
    for j in skeleton.joints:
        i = j.motor
        angle = np.degrees(np.arccos(np.clip(j.axis @ truth["axis"][i], -1, 1)))
        assert angle < 3, (truth["name"][i], angle)
        assert abs(j.per_tick / truth["per_tick"][i] - 1) < 0.03, truth["name"][i]
        if j.kind == "hinge":
            off = truth["point"][i] - j.point
            assert np.linalg.norm(off - (off @ j.axis) * j.axis) < 0.004, truth["name"][i]


def test_through_the_bus_travel_comes_from_the_encoder(run):
    skeleton, truth, fake = run
    for j in skeleton.joints:
        lo, hi = sorted((truth["lo"][j.motor], truth["hi"][j.motor]))
        assert lo - 1 <= j.lo <= 0 <= j.hi <= hi + 1
    assert fake.refused == 0  # the far targets that find the end stops never reached a servo as they were
