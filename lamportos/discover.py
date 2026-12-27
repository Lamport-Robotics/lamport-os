"""Learn a robot's skeleton by moving one motor at a time and watching.

For every motor we find a step big enough to see, fit the rigid motion of
whatever moved, and read the joint out of it: hinge or slider, where the axis
is, and how many ticks make a radian or a metre. Small parts get a second,
closer look. Which joint sits on which is settled from what each one carries:
a joint further down the chain moves a subset of what its ancestors move. When
two joints carry the same parts we move both and check whose axis got dragged
along.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .body import Body
from .geometry import align, apply, inverse, screw, slide, turn

ENOUGH = 50  # a moving part this many grains across is measured well; smaller ones get a closer look
MOST = 60000  # points kept from one look; more only costs time
SURE = 1.5  # a part has to travel this many times the look-to-look scatter to count as measured
BOTH = 1000  # points a moving part has to show before it is asked whether it is two: on fewer, either half fitted alone can come out as anything
# what a real robot is taken to need, for saying how long this would take on one
TURN, SLIDE = 1.0, 0.05  # radians and metres a second: a careful pace for a body nobody knows yet
SETTLE, LOOK = 0.3, 0.5  # seconds to come to rest after a move, and to take one look


@dataclass
class Joint:
    motor: int
    seen: bool = False
    kind: str = ""  # "hinge" or "slider"
    axis: np.ndarray = None  # unit vector, positive ticks turn or push along it
    point: np.ndarray = None  # a point on the axis (hinge only)
    per_tick: float = 0.0  # radians or metres for one tick
    lo: float = 0.0  # how far it goes from the start pose, in ticks
    hi: float = 0.0
    parent: int | None = None  # motor of the joint this one rides on
    drive: int | None = None  # for a second part on a motor that already moves one: that motor. Its own number comes after the real ones
    on: "Joint" = field(default=None, repr=False)  # for a part carried by another part of its own motor: that part. Its axis and rate are then its own joint's, on that part
    why: str = ""  # if it was measured and then left out, the reason
    proved: bool = False  # it also did what the skeleton says in poses it was not measured in
    # working data, kept for building the model later
    step: float = field(default=0.0, repr=False)
    T: np.ndarray = field(default=None, repr=False)
    eyes: object = field(default=None, repr=False)  # the view it was measured in
    moved: np.ndarray = field(default=None, repr=False)  # points of that view it carries
    after: cKDTree = field(default=None, repr=False)  # the view once it had moved
    whole: bool = field(default=True, repr=False)  # the view held everything it carries
    pose: dict = field(default_factory=dict, repr=False)  # other motors held aside while it was measured
    shown: tuple = field(default=None, repr=False)  # if its axis came from another pose: that pose and the measurement made there
    before: cKDTree = field(default=None, repr=False)  # the view before it moved, if others were held aside
    stayed: cKDTree = field(default=None, repr=False)  # points that left with it in one look and were back in another
    firm: bool = field(default=True, repr=False)  # two looks told the same story, or a closer one did again: more than one rough reading
    rest: tuple = field(default=None, repr=False)  # if what moved was two parts and this is one of them: the other's motion, and its points in the same view

    def motion(self, ticks: float) -> np.ndarray:
        amount = ticks * self.per_tick
        return turn(self.axis, self.point, amount) if self.kind == "hinge" else slide(self.axis, amount)

    def alone(self, ticks: float) -> np.ndarray:
        """Where its motor takes its part from the start pose, every other motor still."""
        return self.motion(ticks) if self.on is None else self.on.alone(ticks) @ self.motion(ticks)

    def to_dict(self) -> dict:
        out = dict(motor=self.motor, seen=self.seen, lo=float(self.lo), hi=float(self.hi), parent=self.parent)
        if self.drive is not None:
            out["drive"] = self.drive
        if self.seen:
            out.update(kind=self.kind, axis=self.axis.tolist(), point=self.point.tolist(), per_tick=self.per_tick)
        return out


@dataclass
class Skeleton:
    joints: list
    cloud: np.ndarray  # what the robot looked like in its start pose
    grain: float  # typical gap between neighbouring points, metres
    looks: int = 0  # how many times the cameras were used
    home: np.ndarray = None  # raw motor ticks in the start pose
    clock: dict = None  # what finding this out cost: looks, moves, and how long that is on a real robot

    def to_dict(self) -> dict:
        return {"joints": [j.to_dict() for j in self.joints], "grain": self.grain, "looks": self.looks}

    def links(self, points=None) -> np.ndarray:
        """For each point, the motor of the last joint that carries it, or -1 for the base.

        Without points it answers for the start pose cloud.
        """
        points = self.cloud if points is None else points
        by_motor = {j.motor: j for j in self.joints}

        def depth(j, hops=0):  # ordering can leave a few joints riding on each other in a ring, until proving mends it
            return 0 if j.parent is None or hops > len(self.joints) else 1 + depth(by_motor[j.parent], hops + 1)

        label, deepest = np.full(len(points), -1), np.full(len(points), -1)
        for j in self.joints:
            if j.seen:
                mine = _verdict(j, points)[0] & (depth(j) > deepest)
                label[mine], deepest[mine] = j.motor, depth(j)
        return label


class _Eyes:
    """One view of the robot: the whole thing, or a ball around a small part."""

    def __init__(self, body: Body, focus=None, top=None):
        self.body, self.focus, self.top = body, focus, top or self
        self.slack = float(getattr(body, "slack", 0))  # ticks a motor may stop short of where it was sent with nothing in its way
        if top is None:
            self.home, self.looks, self.pick = body.read(), 0, np.random.default_rng(0)
            self.caught = self.astray = 0  # times a part came back caught on another, and times it could not be freed
            self.widest = {}  # for each motor, the look at the whole robot with that motor furthest from where it started: how far, the look, and how fine it is
            self.out = self.home  # the last pose it was sent to that was not the start pose
        self.cloud = self.see()
        again = self.see()
        self.grain = _grain(self.cloud, again)
        self.near = 1.5 * self.grain
        # even with nothing moving, this many points seem to have left their place
        self.floor = int((cKDTree(again).query(self.cloud)[0] > self.near).sum()) if len(again) >= 50 else 0

    def see(self, focus="same"):
        self.top.looks += 1
        focus = self.focus if isinstance(focus, str) else focus
        cloud = _unseen(self.body, self.body.see(*focus) if focus else self.body.see(), getattr(self, "near", 0.0))
        if len(cloud) > MOST:
            cloud = cloud[self.top.pick.choice(len(cloud), MOST, replace=False)]
        return cloud

    def go(self, offsets: dict) -> np.ndarray:
        """Move some motors away from the start pose; returns how far each got."""
        want = self.top.home.copy()
        for motor, ticks in offsets.items():
            want[motor] += ticks
        top, was = self.top, self.body.read()
        self.body.command(want)
        if offsets:
            top.out = want
            return self.body.read() - top.home
        # Everything seen is compared with the first look, so back has to mean back. A part can
        # catch on another on its way home: ask once more, then go out again part of the way it
        # came, a different distance each time, and return from there.
        back = lambda: (np.abs(self.body.read() - want) <= np.maximum(2, 0.02 * np.abs(was - want))).all()
        top.caught += not back()
        for nth, share in enumerate((0, 0.5, 0.25, 0.75, 1, 0.4, 0.6, 0.9, 0.3)):
            if back():
                break
            self.body.command(np.round(want + share * (top.out - want)))
            # All going home at once, the part that is in another's way stays in its way. One at a
            # time, in one order or the other, whichever has to clear out first gets to.
            now = self.body.read()
            for motor in np.flatnonzero(np.abs(now - want) > 0.5)[:: 1 if nth % 2 == 0 else -1]:
                now[motor] = want[motor]
                self.body.command(now)
                now = self.body.read()
            self.body.command(want)
        top.astray += not back()
        return self.body.read() - self.top.home

    def closer(self, centre, radius):
        self.go({})
        return _Eyes(self.body, (centre, radius), self.top)


class _Counted:
    """A body, with every look and every move it is asked for written down."""

    def __init__(self, body: Body):
        self.body = body
        self.looks, self.moves, self._at, self._sent = 0, [], None, False
        # A motor can move more than one part. Each further part is given a number after the real
        # motors and from then on is treated as a motor of its own, one that always reads what the
        # real one reads and goes where it goes.
        self.also = []  # for each such number, the motor behind it
        self.start = None  # where every motor was at the very beginning
        self.hide, self.joints = [], []  # parts to leave out of every look for now, and the skeleton so far, to know where they are
        self.slack = float(getattr(body, "slack", 0))  # ticks a motor may stop short of where it was sent with nothing in its way

    @property
    def motors(self) -> int:
        return self.body.motors + len(self.also)

    def split(self, motor: int) -> int:
        """One more part on a motor. Returns the number it goes by."""
        self.read()
        self.also.append(motor)
        self.start = np.append(self.start, self.start[motor])
        return self.motors - 1

    def read(self):
        at = np.asarray(self.body.read(), float)
        if self._sent and self._at is not None and np.any(at != self._at):
            self.moves.append(np.abs(at - self._at).astype(np.float32))
        self._at, self._sent = at, False
        at = np.append(at, at[self.also]) if self.also else at
        if self.start is None:
            self.start = at.copy()
        return at

    def command(self, ticks) -> None:
        now = self.read()
        ticks = np.array(ticks, float)
        real = ticks[: self.body.motors]
        for k, motor in enumerate(self.also, start=self.body.motors):
            if abs(ticks[k] - now[k]) > abs(real[motor] - now[motor]):  # whichever of its parts is being sent somewhere says where the motor goes
                real[motor] = ticks[k]
        self.body.command(real)
        self._sent = True

    def see(self, *where):
        self.looks += 1
        return self.body.see(*where)

    def clock(self, joints: list) -> dict:
        """The cost so far, and how long it would take a real robot.

        Nothing here has a clock, so the time is worked out: every move takes
        as long as the joint with furthest to go needs at TURN or SLIDE, plus
        SETTLE to come to rest, and every look takes LOOK.
        """
        joints = joints[: self.body.motors]
        rate = np.array([j.per_tick if j.seen else np.nan for j in joints])
        slow = np.array([SLIDE if j.seen and j.kind == "slider" else TURN for j in joints])
        rate[np.isnan(rate)] = np.nanmedian(rate) if np.isfinite(rate).any() else 0.0
        took = sum(float((m * rate / slow).max()) for m in self.moves)
        seconds = took + SETTLE * len(self.moves) + LOOK * self.looks
        return dict(looks=self.looks, moves=len(self.moves), minutes=seconds / 60, turn=TURN, slide=SLIDE, settle=SETTLE, look=LOOK)


def _grain(cloud, again) -> float:
    """How far apart two looks at the same still surface come out, metres.

    Sensor noise and the sampling pattern both end up in this number, so it
    is the yardstick for telling "moved" from "just measured again".
    """
    if min(len(cloud), len(again)) < 50:
        return np.inf
    return float(np.percentile(cKDTree(again).query(cloud)[0], 99))


def _drive(j: Joint) -> int:
    """The motor that really moves a joint."""
    return j.motor if j.drive is None else j.drive


def _mates(joints: list, j: Joint) -> list:
    """The other parts the same motor moves."""
    return [q for q in joints if q is not j and q.seen and _drive(q) == _drive(j)]


def _up(j: Joint) -> list:
    """The parts of its own motor that carry a joint, nearest first."""
    out = []
    while j.on is not None:
        j = j.on
        out.append(j)
    return out


def _down(joints: list) -> list:
    """Seen joints, each after the one it rides on."""
    by_motor = {j.motor: j for j in joints}

    def depth(j, hops=0):
        return 0 if j.parent is None or hops > len(joints) else 1 + depth(by_motor[j.parent], hops + 1)

    return sorted((j for j in joints if j.seen), key=depth)


def _frames(joints: list, pose) -> dict:
    """How each link has moved from the start pose, going by the skeleton as it stands."""
    out = {None: np.eye(4)}
    for j in _down(joints):
        out[j.motor] = out.get(j.parent, np.eye(4)) @ j.motion(pose[j.motor])
    return out


def _unseen(body, cloud, near):
    """A look with some parts taken out of it: the ones a motor moves besides the part being studied."""
    hide = getattr(body, "hide", None)
    if not hide or not len(cloud):
        return cloud
    frames = _frames(body.joints, body.read() - body.start)
    for j in hide:
        there = apply(frames[j.motor], j.eyes.cloud[j.moved])
        cloud = cloud[cKDTree(there).query(cloud)[0] > max(2 * j.eyes.near, near)]
    return cloud


def _others(eyes: _Eyes, j: Joint, known: list) -> list:
    """What else this motor moves.

    The part already found is taken out of every look and the motor is
    measured again as if for the first time. Whatever that finds is taken out
    too, until nothing is left that moves. A part that only does what one
    already found does is that one's own shadow on what lies behind it.
    """
    body, out, motor = eyes.body, [], j.motor

    def add(more: Joint) -> None:
        more.motor, more.drive, more.lo, more.hi = body.split(motor), motor, j.lo, j.hi
        if motor in eyes.top.widest:
            # It was found close up, or with the first part left out of every look. What it does to
            # the rest of the robot is in the look the first part was found with: the whole robot,
            # with their motor at its furthest.
            more.eyes.top.widest.setdefault(motor, eyes.top.widest[motor])
        eyes.top.home = np.append(eyes.top.home, eyes.top.home[motor])
        eyes.top.out = eyes.top.home
        _rides(eyes, [j] + out, more)
        out.append(more)

    if j.rest is not None:  # what left its place was two parts, each going its own way, and the fit kept to one
        more = _other_end(eyes, j, known)
        if more is not None and more.seen and not _alike(more, j):
            add(more)
    while len(out) < 6:
        where = _left(eyes.top, j, [j] + out)
        if where is None:
            break
        body.joints, body.hide = known + out, [j] + out
        there = _Eyes(body, where or None)
        more = _probe(there, motor) if len(there.cloud) >= 200 and _stirs(there, j) else None
        body.hide = []
        eyes.top.looks += there.looks
        if more is None or not more.seen or any(_alike(more, q) for q in [j] + out):
            break
        # One rough reading that never came out the same way twice will do for the part a motor is
        # known to move: something is there. It will not do to say that there is a second part. The
        # rim of a big part that the first fit left behind reads like that, as a short slide.
        if not more.firm:
            break
        # Cameras that stand still cannot look behind a part. A strip it hid on its neighbour is
        # then all that left with it, and a part is more than that: a tenth of the first, at least.
        if getattr(body.body, "still", False) and more.moved.sum() < 0.1 * j.moved.sum():
            break
        add(more)
    return out


def _other_end(eyes: _Eyes, j: Joint, known: list):
    """The other of two parts a fit found going each its own way, measured as a part of its own.

    Where it is and about how it goes is known from that fit, so nothing has
    to be searched for. But the view was chosen for the first part, and so
    was the step. This one gets a view of its own, with the first part left
    out of every look, and a step at which it has turned far enough to
    measure and no further.
    """
    body, motor = eyes.body, j.motor
    (T, moved), j.rest = j.rest, None
    pts = j.eyes.cloud[moved]
    if len(pts) < 20:
        return None
    T, slides = _plain(j.eyes, pts, j.after.data, j.after, T)
    k = 1.0 if slides else min(1.0, 0.45 / max(screw(T)[0], 1e-9))
    rough = dict(T=_scaled(T, k), ticks=j.step * k, size=1.0, slides=slides)
    spots = np.vstack([pts, apply(rough["T"], pts)])
    centre = (spots.min(0) + spots.max(0)) / 2
    radius = max(1.4 * np.linalg.norm(spots - centre, axis=1).max(), 8 * j.eyes.grain)
    body.joints, body.hide = known, [j]
    there, more = _Eyes(body, (centre, radius)), None
    if len(there.cloud) >= 200:
        fit, _ = _refine(there, motor, rough, j.eyes.near)
        if fit:
            more = _keep(there, Joint(motor), fit)
    body.hide = []
    eyes.top.looks += there.looks
    eyes.go({})
    return more


def _rides(eyes: _Eyes, parts: list, new: Joint) -> None:
    """Settle whether a part just found is carried by another part of its motor, or carries one.

    Two fingers on one servo each go about their own axis, and neither carries
    the other. A knuckle geared to the one before it is carried by it: seen
    from outside it turns about a line that itself moves, and no one joint
    does that. At the step a part was measured at nothing can tell the two
    apart, because any motion can be written as riding on any other there. So
    the motor is sent somewhere else, to where the accounts put the parts
    furthest apart, and one look is taken. Each account says where the part
    should be by then, and it is in one of those places. Where no place tells
    them apart, or the look cannot say, each part stays a joint of its own.
    """
    motor, parts = _drive(new), parts + [new]
    lo, hi = sorted((new.lo, new.hi))
    spin = max(screw(q.T)[0] / abs(q.step) for q in parts)
    most = 1.6 / spin if spin > 0 else np.inf  # a quarter turn or so for the quickest of them: past that a finger is folded into the palm
    own = {id(q): q.eyes.cloud[q.moved][:: max(1, int(q.moved.sum()) // 600)] for q in parts}
    fine = max(q.eyes.near for q in parts)

    def accounts(at) -> list:
        """Every way one of these parts could ride on another, with where that would put it with the motor there."""
        out = []
        for under in parts:
            for over in parts:
                if over.on is under or any(over is q for q in [under] + _up(under)):  # what carries the one cannot ride on it
                    continue
                rel = _mount(Joint(over.motor, step=over.step, T=over.T, eyes=over.eyes, moved=over.moved), under)
                if rel is not None:
                    out.append((under, over, rel.alone(at)))
        return out

    def tells(at) -> float:
        """How far apart riding and not riding put a part with the motor there, over every pair. Past plain to see, further adds nothing."""
        gaps = [float(np.median(np.linalg.norm(apply(T, own[id(over)]) - apply(over.alone(at), own[id(over)]), axis=1))) for _, over, T in accounts(at)]
        return sum(min(gap, 4 * fine) for gap in gaps)

    spots = [s for s in np.linspace(max(lo, -most), min(hi, most), 17) if abs(s) >= 1]
    if not spots:
        return
    t = max(spots, key=tells)
    if tells(t) < 2 * fine:
        return
    got = eyes.go({motor: t})[motor]
    cases = accounts(got)
    if not cases or tells(got) < 2 * fine:
        eyes.go({})
        return
    focus, near = None, eyes.near
    close = [q for q in parts if q.eyes.focus]
    if close:  # look where the parts are in every account
        spots = np.vstack([own[id(q)] for q in parts] + [apply(q.alone(got), own[id(q)]) for q in parts] + [apply(T, own[id(over)]) for _, over, T in cases])
        centre = (spots.min(0) + spots.max(0)) / 2
        radius = 1.2 * np.linalg.norm(spots - centre, axis=1).max()
        focus, near = (centre, radius), max(q.eyes.near * max(1.0, radius / q.eyes.focus[1]) for q in close)
    cloud = eyes.see(focus)
    eyes.go({})
    if len(cloud) < 50:
        return
    tree = cKDTree(cloud)
    for _ in range(2 * len(parts)):  # a chain of three settles in two goes
        best = None
        for under, over, riding in cases:
            pts, as_is = own[id(over)], over.alone(got)
            pts = pts[np.linalg.norm(apply(riding, pts) - apply(as_is, pts), axis=1) > near]  # where the two accounts differ
            if len(pts) < 12:
                continue
            carried, by_itself = (float(np.median(tree.query(apply(T, pts))[0])) for T in (riding, as_is))
            if carried < near and carried < 0.7 * by_itself and (best is None or carried < best[0]):
                best = (carried, under, over)
        if best is None:
            break
        _mount(best[2], best[1])
        cases = accounts(got)


def _further(eyes: _Eyes, over: Joint) -> None:
    """Measure a part that rides on another part of its motor once more, with the motor sent further.

    What it does on the part that carries it was read out of the step the two
    were found at, with the carrier's motion taken off. A tenth of a radian
    or so is what that leaves, and a direction read out of so little is a few
    degrees out. By now it is known where both parts go, so they can be
    followed to where this one has turned half a radian on its carrier. One
    look there says where each of them is, and what is between the two is
    this joint again, over four times the angle. It is kept if it tells the
    same story as the first measurement.
    """
    under, motor = over.on, _drive(over)
    if over.kind != "hinge" or over.per_tick <= 0:
        return
    first = abs(over.step * over.per_tick)
    room = {1.0: max(over.hi, 0.0), -1.0: max(-over.lo, 0.0)}
    sign = max(room, key=lambda s: (min(room[s], 0.5 / over.per_tick), s == np.sign(over.step)))
    got = eyes.go({motor: sign * min(room[sign], 0.5 / over.per_tick)})[motor]
    if abs(got) * over.per_tick < 2 * first:
        eyes.go({})
        return  # it cannot be taken far enough for a second look to say more than the first
    mine, its = (q.eyes.cloud[q.moved][:: max(1, int(q.moved.sum()) // 3000)] for q in (over, under))
    focus, near = None, eyes.near
    close = [q for q in (over, under) if q.eyes.focus]
    if close:
        spots = np.vstack([apply(over.alone(got), mine), apply(under.alone(got), its)])
        centre = (spots.min(0) + spots.max(0)) / 2
        radius = max(1.3 * np.linalg.norm(spots - centre, axis=1).max(), 8 * min(q.eyes.grain for q in close))
        focus, near = (centre, radius), max(q.eyes.near * max(1.0, radius / q.eyes.focus[1]) for q in close)
    cloud = eyes.see(focus)
    eyes.go({})
    if len(cloud) < 50:
        return
    tree = cKDTree(cloud)

    def seen(pts, T):
        """Where a part is in this look, starting from where the skeleton has it."""
        for reach in (3 * near, 2 * near):
            T, miss = align(pts, cloud, tree, T, reach=reach, keep=0.9)
        lands = tree.query(apply(T, pts))[0] < near
        if miss > near or lands.sum() < 20 or lands.mean() < 0.6:
            return None
        return align(pts[lands], cloud, tree, T, reach=2 * near, keep=0.95)[0]

    carrier, part = seen(its, under.alone(got)), seen(mine, over.alone(got))
    if carrier is None or part is None:
        return
    angle, axis, point, _ = screw(inverse(carrier) @ part)
    axis, rate = (-axis if got < 0 else axis), angle / abs(got)
    if abs(rate / over.per_tick - 1) < 0.15 and axis @ over.axis > np.cos(np.radians(10)):
        over.axis, over.point, over.per_tick = axis, point, rate


def _mount(over: Joint, under: Joint):
    """Rewrite a part as riding on another part of its motor: what is left of its motion once that one's is taken off.

    Returns the joint, or None if nothing is left to speak of.
    """
    rest = inverse(under.alone(over.step)) @ over.T
    pts = over.eyes.cloud[over.moved]
    if np.percentile(np.linalg.norm(apply(rest, pts) - pts, axis=1), 90) < SURE * over.eyes.near:
        return None
    spread = float(np.percentile(np.linalg.norm(pts - pts.mean(0), axis=1), 95))
    _write(over, rest, over.step, screw(rest)[0] * spread < over.eyes.near)
    over.on, over.parent = under, under.motor
    return over


def _left(top: _Eyes, j: Joint, parts: list):
    """Going by the looks already taken: with these parts left out, did anything else leave its place and turn up somewhere?

    Nothing is moved for this. A part swinging over its neighbour hides a
    patch of it and bares another, and that is not a part: what lies right
    where one of the known parts was or is now does not count. Returns where
    to look for it: () for the whole robot, a centre and a radius if it only
    shows close up, None if nothing is left.
    """

    def rest(before, after, got, near, floor):
        size = len(before)
        for q in parts:
            pts = q.eyes.cloud[q.moved]
            spots = cKDTree(np.vstack([pts, apply(q.alone(got), pts)]))
            clear = max(2 * q.eyes.near, 2 * near)
            before, after = before[spots.query(before)[0] > clear], after[spots.query(after)[0] > clear]
        if min(len(before), len(after)) < 50:
            return False
        gone = int((cKDTree(after).query(before)[0] > near).sum())
        came = int((cKDTree(before).query(after)[0] > near).sum())
        # A big part leaves a rim of points behind that the fit did not take with it. Another part is
        # more than that: something like a tenth of what is known to move here, at least.
        return min(gone, came) >= max(40 + 4 * floor, 0.1 * (size - len(before)))

    got, tree, _ = top.widest.get(j.motor, (0, None, 0))
    if tree is not None and rest(top.cloud, np.asarray(tree.data), got, top.near, top.floor):
        return ()
    # A small part on a big robot was measured close up, and so is whatever moves beside it:
    # from afar neither shows. The close look it was measured in is asked the same question.
    view = j.eyes
    if view.focus and j.after is not None and rest(view.cloud, np.asarray(j.after.data), j.step, view.near, view.floor):
        return view.focus[0], 1.5 * view.focus[1]
    return None


def _stirs(eyes: _Eyes, j: Joint) -> bool:
    """One small step and one look: does something move with it that hangs together the way a part does?"""
    pts = j.eyes.cloud[j.moved]
    far = float(np.percentile(np.linalg.norm(apply(j.T, pts) - pts, axis=1), 90))
    for reach in (6 * eyes.near, 24 * eyes.near):
        share = min(1.0, 0.7 * reach / max(far, 1e-9))  # far enough that a part geared about like the first one shows, and is still within reach
        # A part that rides on the first one goes two or three times as far as it does, and is out
        # of reach where the first is well within it. A third of the way there it is within reach too.
        for part in (1.0, 1 / 3):
            got = eyes.go({j.motor: part * share * j.step})[j.motor]
            cloud = eyes.see()
            eyes.go({})
            if len(cloud) < 50 or abs(got) < 1:
                return False
            fit, _ = _fit(eyes, cloud, cKDTree(cloud), np.eye(4), reach)
            if fit and fit["big"]:
                return True
            if fit:
                break  # something was followed, and it is small: less far it is smaller still
        if share >= 1.0:
            break
    return False


def _alike(a: Joint, b: Joint) -> bool:
    """Do two parts on one motor move as one?"""
    pts, near = a.eyes.cloud[a.moved], max(a.eyes.near, b.eyes.near)
    mine, other = apply(a.T, pts), apply(b.alone(a.step), pts)
    gap = np.percentile(np.linalg.norm(mine - other, axis=1), 90)
    return bool(gap < near + 0.1 * np.percentile(np.linalg.norm(mine - pts, axis=1), 90))


def discover(body: Body, say=None, prove=True) -> Skeleton:
    """Work the skeleton out. With prove, every joint is then tried in poses it was not measured in."""
    say = say or (lambda *_: None)
    body = _Counted(body)
    eyes = _Eyes(body)
    joints, more = [], []
    for motor in range(body.motors):  # the count is taken now: parts split off later get numbers after these
        j = _probe(eyes, motor)
        joints.append(j)
        if j.seen:
            where = "close up" if j.eyes.focus else "from afar"
            say(f"motor {motor}: {j.kind}, moved it {abs(j.step * j.per_tick):.3f}, measured {where}")
            for f in _others(eyes, j, joints + more):
                more.append(f)
                rides = f" and rides on {f.on.motor}" if f.on else f" and carries {j.motor}" if j.on is f else ""
                say(f"motor {motor}: it moves another part too, a {f.kind}. That one goes by {f.motor}{rides}")
        else:
            say(f"motor {motor}: nothing seen")
    joints += more
    body.joints = joints
    eyes.go({})
    for j in list(joints):
        if _cramped(j) and j.on is None:
            freed = _make_room(eyes, j, joints)
            if freed:
                joints[j.motor] = freed
                for q in joints:
                    if q.on is j:  # what rides on it rides on the new measurement of it
                        _mount(q, freed)
                say(f"motor {j.motor}: had no room, measured again with {len(freed.pose)} others held aside")
    for j in list(joints):  # every part has been found by now: a second look at one changes nothing about how the others were found
        if j.on is not None and not j.pose and not j.on.pose:
            _further(eyes, j)
    for j in list(joints):
        if (_slim(j) or _weak(j)) and not _mates(joints, j):
            again = _same(j, _wider(eyes, j, _outer(j)))
            if again is not None:
                j.axis, j.point, j.per_tick = again.axis, again.point, again.per_tick
                j.T = j.motion(j.step)
                say(f"motor {j.motor}: its part hardly went anywhere, measured again further round and close up on its far end")
    _order(eyes, joints, say)
    eyes.go({})
    if prove:
        from .prove import prove as try_out  # it builds on this module

        try_out(eyes, joints, say)
    if eyes.caught:
        say(f"a part came back caught on another {eyes.caught} times, {eyes.astray} of them it could not be freed")
    clock = body.clock(joints)
    say(f"{clock['looks']} looks and {clock['moves']} moves: about {clock['minutes']:.0f} minutes on a robot that turns {TURN:g} rad/s and takes {LOOK:g} s a look")
    return Skeleton(joints, eyes.cloud, eyes.grain, eyes.looks, eyes.home, clock)


def _slim(j: Joint) -> bool:
    """A hinge that turned its part about the part's own length, so that little of it went anywhere.

    An arm hanging straight, turned about its own length, slides along its
    own surface. What does leave its place lies a hand's width from the
    line, and at a third of a radian it goes a few times what two looks
    differ by. How far it turned and where the line lies are read from that
    little, and one can be traded for the other: a few per cent in the rate
    against a centimetre in the line.
    """
    if not (j.seen and j.kind == "hinge" and j.on is None and not j.pose):
        return False
    d = j.eyes.cloud[j.moved] - j.point
    out = float(np.percentile(np.linalg.norm(d - np.outer(d @ j.axis, j.axis), axis=1), 90))  # how far from the line its part reaches
    return abs(j.step * j.per_tick) * out < 8 * j.eyes.near


def _weak(j: Joint) -> bool:
    """A hinge read off the look at the whole robot that could not be turned a third of a radian."""
    return bool(j.seen and j.kind == "hinge" and j.on is None and not j.pose and not j.eyes.focus and not j.firm)


def _outer(j: Joint) -> np.ndarray:
    """The points of a joint's part that it took furthest: the far end of a limb."""
    pts = j.eyes.cloud[j.moved]
    went = np.linalg.norm(apply(j.T, pts) - pts, axis=1)
    pts = pts[went > 0.5 * went.max()]
    return pts[:: max(1, len(pts) // 3000)]


def _same(j: Joint, again):
    """A second measurement of a joint, if it is the same joint and had more to go by. Otherwise None."""
    if again is None or again.kind != "hinge":
        return None
    told = lambda q: abs(q.step * q.per_tick) / q.eyes.near  # how far it turned, for how finely it was seen
    if told(again) < 1.5 * told(j):
        return None
    # What it says of the part as it lay in the start pose may differ from the first measurement
    # by what that one could not see, and no more.
    pts = j.eyes.cloud[j.moved]
    gap = np.percentile(np.linalg.norm(apply(again.motion(j.step), pts) - apply(j.T, pts), axis=1), 90)
    if again.axis @ j.axis < np.cos(np.radians(10)) or abs(again.per_tick / j.per_tick - 1) > 0.25 or gap > 3 * j.eyes.near:
        return None
    return again


def _wider(top: _Eyes, j: Joint, pts):
    """Measure a hinge that is already known once more: most of a radian round, in a view of its own.

    The first measurement stopped as soon as it had plenty, a third of a
    radian, and for a whole limb it was read off the look at the whole robot.
    Where the line lies is known as well as the part was seen, over how far
    it turned. pts are points the joint carries: the view is drawn round
    where they are before and after. Returns the new measurement, or None.
    """
    whole = float(np.linalg.norm(top.cloud - (top.cloud.min(0) + top.cloud.max(0)) / 2, axis=1).max())

    def view(ticks):
        """The ball that holds the points before and after, and how much more a look into it would have to go by."""
        both = np.vstack([pts, apply(j.motion(ticks), pts)])
        centre = (both.min(0) + both.max(0)) / 2
        radius = max(1.4 * float(np.linalg.norm(both - centre, axis=1).max()), 8 * top.grain)
        # A view sees as finely as it is small, and one that takes in most of the robot is the look
        # at all of it. A joint measured close up had a view drawn round its part already: a
        # smaller one is not counted for it, only how much further round it goes.
        coarse = max(1.0, radius / j.eyes.focus[1]) if j.eyes.focus else min(1.0, radius / whole)
        return centre, radius, abs(ticks / j.step) / coarse

    want, got = 0.9 / j.per_tick, 0.0
    if max(view(sign * min(abs(side), want))[2] for sign, side in ((1.0, j.hi), (-1.0, j.lo)) if abs(side) >= 1) < 1.5:
        return None  # no further round and no closer: it would say what the first one said
    for sign in (np.sign(j.step), -np.sign(j.step)):  # whichever way it has room, the way it went before first
        asked = sign * min(abs(j.hi if sign > 0 else j.lo), want)
        went = top.go({j.motor: asked})[j.motor]
        top.go({})
        if abs(went - asked) > 2 + top.slack:
            went *= 0.9  # something stopped it: stay clear of that
        if abs(went) > abs(got):
            got = float(went)
        if abs(got) >= 0.9 * want:
            break
    if abs(got) * j.per_tick < 0.15:
        return None
    centre, radius, more = view(got)
    if more < 1.5:
        return None
    eyes = top if radius > 0.7 * whole else top.closer(centre, radius)
    if len(eyes.cloud) < 200:
        return None
    fit, _ = _refine(eyes, j.motor, dict(T=j.motion(got), ticks=got, size=1.0), top.near)
    if fit is not None:
        # That started from a line that may be a centimetre out, and had to reach that far. From
        # where it ended up, a look only has to reach as far as two looks differ.
        fit = _refine(eyes, j.motor, fit, 0.0)[0] or fit
    top.go({})
    if fit is None:
        return None
    again = Joint(j.motor, seen=True, step=fit["ticks"], eyes=eyes, moved=fit["moved"])
    again.T = _write(again, fit["T"], fit["ticks"], fit["slides"])
    return again


def _cramped(j: Joint) -> bool:
    """A hinge that could only be turned a few degrees before something stopped it."""
    return j.seen and j.kind == "hinge" and abs(j.step * j.per_tick) < 0.15


def _make_room(eyes: _Eyes, j: Joint, joints: list):
    """Move unrelated parts out of the way and measure the joint where it can swing.

    Only joints that share nothing with it are used, so its axis stays where
    it is. The encoder alone says whether holding one aside buys more travel.
    """
    travel = lambda pose: max(abs(eyes.go({**pose, j.motor: t})[j.motor]) for t in (1e7, -1e7))
    start = best = travel({})
    pose = {}
    for s in joints:
        if s is j or not s.seen or _cramped(s) or _drive(s) == _drive(j):
            continue
        a, b = _share(j, s), _share(s, j)
        if a is None or b is None or max(a, b) > 0.1:
            continue
        got = travel({**pose, s.motor: s.step})
        if got > 1.3 * best:
            pose, best = {**pose, s.motor: s.step}, got
    eyes.go({})
    if best < 2 * start:
        return None
    eyes.go(pose)
    eyes.body.hide = _mates(joints, j)
    there = _Eyes(eyes.body)  # this pose is the start pose for the new measurement
    again = _probe(there, j.motor)
    eyes.body.hide = []
    eyes.top.looks += there.looks
    eyes.go({})
    if not again.seen or abs(again.step * again.per_tick) < 2 * abs(j.step * j.per_tick):
        return None
    again.lo, again.hi, again.pose, again.drive = j.lo, j.hi, pose, j.drive
    return again


def _probe(eyes: _Eyes, motor: int) -> Joint:
    j = Joint(motor)
    # how far it can travel, from the encoder alone
    j.hi = eyes.go({motor: 1e7})[motor]
    j.lo = eyes.go({motor: -1e7})[motor]
    eyes.go({})
    best, hint = _both_ways(eyes, motor)
    for _ in range(4):
        target = _target(eyes, best, hint)
        if target is None:
            break
        nearer = eyes.closer(*target)
        if len(nearer.cloud) < 200:
            break
        again, hint2 = _refine(nearer, motor, best, eyes.near) if best else _both_ways(nearer, motor)
        if again is None and best is not None:
            # A rough answer from far off can be too far out to start from. Up close the part is
            # plain to see: follow it from a small step, as if nothing were known.
            again, hint2 = _both_ways(nearer, motor)
            if again is None:
                break
        eyes, best, hint = nearer, again, hint2
    eyes.go({})
    return j if best is None else _keep(eyes, j, best)


def _keep(eyes: _Eyes, j: Joint, best) -> Joint:
    """Write a measurement into its joint: how it moves, and what of this view it carries."""
    motor = j.motor
    # A part that moves over its neighbour hides some of it, and what is hidden looks just like
    # what has left. But it was in plain view on the way there, and it is again with the joint
    # turned the other way. What any of those looks shows still in its place is not this joint's.
    looks = list(best.get("looks", []))
    got = eyes.go({motor: -best["ticks"]})[motor]
    if abs(got) >= 0.3 * abs(best["ticks"]):
        cloud = eyes.see()
        if len(cloud) >= 50:
            looks.append((got, cKDTree(cloud)))
    eyes.go({})
    still = _stayed(eyes, best, looks)
    if still.any():
        j.stayed = cKDTree(eyes.cloud[best["moved"]][still])
        best = _without(eyes, best, still)
    ticks = best["ticks"]
    j.seen, j.step, j.T, j.eyes = True, ticks, _write(j, best["T"], ticks, best["slides"]), eyes
    j.firm, j.rest = best.get("size", 1.0) >= 1, best.get("also")
    j.moved, j.after = best["moved"], best["after"]
    j.whole = not _cut(eyes, j.moved) and not _runs_on(eyes, j)
    return j


def _write(j: Joint, T, ticks, slides) -> np.ndarray:
    """Read a joint out of the motion its part made in so many ticks. Returns that motion as the joint makes it."""
    angle, axis, point, _ = screw(T)
    if slides:
        travel = np.linalg.norm(T[:3, 3])
        j.kind, j.axis, j.point, j.per_tick = "slider", T[:3, 3] / travel, np.zeros(3), travel / abs(ticks)
    else:
        j.kind, j.axis, j.point, j.per_tick = "hinge", axis, point, angle / abs(ticks)
        T = turn(axis, point, angle)
    if ticks < 0:
        j.axis = -j.axis
    return T


def _stayed(eyes: _Eyes, fit, looks) -> np.ndarray:
    """Of the points a fit took for moving, the ones another look shows still in their place.

    Each look is of the same joint at some other step. A point the joint
    carries has left its place there too, once the step is big enough to
    see, unless the part itself has moved into that place.
    """
    pts = eyes.cloud[fit["moved"]]
    angle, axis, point, along = screw(fit["T"])
    out = np.zeros(len(pts), bool)
    for got, tree in looks:
        k = got / fit["ticks"]
        part = slide(fit["T"][:3, 3], k) if fit["slides"] else turn(axis, point, angle * k)
        then = apply(part, pts)
        far = np.linalg.norm(then - pts, axis=1) > 1.5 * eyes.near
        filled = cKDTree(then).query(pts)[0] < eyes.near
        out |= far & ~filled & (tree.query(pts)[0] < eyes.near)
    return out


def _without(eyes: _Eyes, fit, still):
    """The same fit with some of the points it took for moving left out. Unchanged if too few are left."""
    if not still.any():
        return fit
    moved = fit["moved"].copy()
    moved[np.flatnonzero(moved)[still]] = False
    if moved.sum() < max(20, 0.3 * fit["moved"].sum()):
        return fit
    tree = fit["after"]
    T, miss = align(eyes.cloud[moved], tree.data, tree, fit["T"], reach=2 * eyes.near, keep=0.95, only_shift=fit["slides"])
    if miss > eyes.near:
        return fit
    return {**fit, "T": T, "moved": moved}


def _cut(eyes: _Eyes, moved) -> bool:
    """Does the moving part run past the edge of this view?"""
    if not eyes.focus:
        return False
    out = np.linalg.norm(eyes.cloud[moved] - eyes.focus[0], axis=1) > 0.9 * eyes.focus[1]
    return bool(out.mean() > 0.02)


def _runs_on(eyes: _Eyes, j: Joint) -> bool:
    """Could what this joint carries go on out of the view without that showing?

    A part that leaves the view is seen moving at the edge, except where it
    leaves along the joint's own line: a round neck turning about its middle
    looks still, and so does a rod sliding along itself. If the robot is there
    where that line leaves the view, nothing can be said about what lies
    beyond.
    """
    if not eyes.focus:
        return False
    centre, radius = eyes.focus
    at = j.point if j.kind == "hinge" else np.median(eyes.cloud[j.moved], 0)
    d = at - centre
    b = d @ j.axis
    inside = b * b - (d @ d - radius * radius)
    if inside <= 0:
        return False
    out = eyes.cloud - centre
    far = np.linalg.norm(out, axis=1)
    rim = far > 0.85 * radius  # what is seen right at the edge of the view
    for t in (-b + np.sqrt(inside), -b - np.sqrt(inside)):
        way = (at + t * j.axis - centre) / radius
        if (rim & (out @ way > 0.8 * far)).sum() >= 20:  # and on the side the line leaves by
            return True
    return False


def _clump(pts, reach):
    """The biggest clump among some points. Stray ones, alone in their corner, must not decide where to look."""
    if len(pts) < 3:
        return pts
    tree = cKDTree(pts)
    _, label = connected_components(tree.sparse_distance_matrix(tree, reach), directed=False)
    return pts[label == np.argmax(np.bincount(label))]


def _target(eyes: _Eyes, best, hint):
    """Where to look next, or None when the current view is good enough."""
    pts = eyes.cloud[best["moved"] | best["also"][1] if best.get("also") else best["moved"]] if best else _clump(hint, 3 * eyes.near)
    if best and not eyes.focus and len(pts) < 500 and best["far"] < 2 * SURE * eyes.near:
        # From afar a few dozen points of a finger and as many stray ones all over the robot can
        # pass for one part, and a wide one: a motion hardly larger than the scatter between two
        # looks lands a stray point on the surface next to it. Then how big the part is, is how
        # big what hangs together is. A part that really is that wide shows many more points, or
        # goes further, and may well show in patches, the faces of it that left their place:
        # that one is left as it is.
        pts = _clump(pts, 3 * eyes.near)
    if len(pts) < 3:
        return None
    centre = np.median(pts, 0)
    size = float(np.percentile(np.linalg.norm(pts - centre, axis=1), 95))
    cut = bool(best) and _cut(eyes, best["moved"])
    if best and not cut and size > ENOUGH * eyes.grain:
        return None
    if best:  # the view has to hold the part before and after it moves
        pts = pts[np.linalg.norm(pts - centre, axis=1) <= size]  # a few stray points must not widen it
        pts = np.vstack([pts, apply(best["T"], pts)])
        centre = (pts.min(0) + pts.max(0)) / 2
        radius = 1.4 * np.linalg.norm(pts - centre, axis=1).max()
    else:
        # A few dozen points that left their place only say roughly where. Hundreds of them are
        # the part itself, as it lay: the view can be drawn close around that.
        radius = (1.6 if len(pts) >= 500 else 3.0) * size
    radius = max(radius, 8 * eyes.grain)
    if cut:  # step back until the whole part is in
        return centre, max(radius, 1.8 * eyes.focus[1])
    if eyes.focus and radius > 0.7 * eyes.focus[1]:
        return None
    return centre, radius


def _both_ways(eyes: _Eyes, motor: int):
    best, hint = None, np.zeros((0, 3))
    for sign in (1, -1):
        got, gone = _grow(eyes, motor, sign)
        if got and (best is None or got["size"] > best["size"]):
            best = got
        if len(gone) > len(hint):
            hint = gone
        if best and best["size"] >= 1:
            break
    return best, hint


def _size(fit, eyes) -> float:
    """1 means plenty: a third of a radian, or a slide of a dozen grains."""
    T = fit["T"]
    return np.linalg.norm(T[:3, 3]) / (12 * eyes.grain) if fit["slides"] else screw(T)[0] / 0.3


def _refine(eyes: _Eyes, motor: int, rough, slack):
    """Repeat a rough measurement in a closer view, starting from its answer."""
    got = eyes.go({motor: rough["ticks"]})[motor]
    cloud = eyes.see()
    eyes.go({})
    if len(cloud) < 50 or abs(got - rough["ticks"]) > 2 + eyes.slack:
        return None, np.zeros((0, 3))
    fit, gone = _fit(eyes, cloud, cKDTree(cloud), rough["T"], 3 * eyes.near + 2 * slack, rough["also"][0] if rough.get("also") else None)
    if fit:
        fit["ticks"], fit["size"] = got, max(1.0, rough["size"])
        if not (fit["big"] and _holds(eyes, motor, fit)):
            fit = None
    return fit, gone


def _holds(eyes: _Eyes, motor: int, fit) -> bool:
    """Does the joint read out of this fit also explain a look at half the step?

    Nothing is fitted here. The motion is scaled to where the encoder says
    the motor went, and the points it should have carried either land on the
    new surface or they do not. A fit that came out of noise fails this.
    """
    got = eyes.go({motor: fit["ticks"] / 2})[motor]
    cloud = eyes.see()
    eyes.go({})
    if len(cloud) < 50 or abs(got) < 1:
        return False
    k = got / fit["ticks"]
    angle, axis, point, along = screw(fit["T"])
    half = slide(fit["T"][:3, 3], k) if fit["slides"] else turn(axis, point, angle * k)
    pts, tree = eyes.cloud[fit["moved"]], cKDTree(cloud)
    far = np.linalg.norm(apply(half, pts) - pts, axis=1) > 2 * eyes.near
    if far.sum() < 20:
        # A slim part turning about its own length carries nothing far at half the step. What
        # shows is its edges and corners leaving their places, and those have to be explained.
        far = tree.query(pts)[0] > eyes.near
    pts = pts[far]
    if len(pts) < 20:
        return False
    fit["looks"] = fit.get("looks", []) + [(got, tree)]
    return bool((tree.query(apply(half, pts))[0] < eyes.near).mean() > 0.8)


def _rate(fit):
    """Turn or travel per tick, and the direction, as one fit saw it."""
    angle, axis, _, _ = screw(fit["T"])
    if fit["slides"]:
        travel = np.linalg.norm(fit["T"][:3, 3])
        return travel / abs(fit["ticks"]), fit["T"][:3, 3] / travel
    return angle / abs(fit["ticks"]), axis


def _agree(a, b) -> bool:
    """Do two fits of one joint, at different steps, tell the same story?

    A fit on a handful of noisy points can come out as anything. It will not
    come out the same twice.
    """
    if a["slides"] != b["slides"]:
        return False
    (ra, xa), (rb, xb) = _rate(a), _rate(b)
    return bool(abs(ra / rb - 1) < 0.2 and xa @ xb > np.cos(np.radians(8)))


def _fit(eyes, cloud, tree, guess, reach, other=None):
    """Rigid motion of whatever left its place, and which points went with it.

    other: if the last look showed a second part going its own way, where
    that one should be by now.
    """
    fit, gone = _motion(eyes, cloud, tree, guess, reach)
    return (_ends(eyes, cloud, tree, fit, guess, reach, other) if fit else None), gone


def _ends(eyes, cloud, tree, fit, guess, reach, other=None):
    """If what left its place is two parts, each going its own way: the fit for one of them, with the other noted.

    A finger whose second knuckle is geared to its first bends in two places
    at once. One motion fitted to all of it lays the slim thing along itself
    well enough to pass, and at the next step lays it along itself some other
    way. Each end fitted alone tells its own story though, and the two stories
    put the finger in different places. The end to go on with is the one that
    was being followed, if it was one of them. Otherwise it is the one that
    turned less: the plainer story, and as a rule the part nearer the body,
    which turns about a line that stays where it is. The other end stays with
    the fit, to be made a part of its own once this one is measured. Further
    on the two come apart for good and one motion fits only the one, so the
    other is followed from where it was last seen.
    """
    near, home = eyes.near, eyes.cloud
    pts = home[fit["moved"]]
    if not fit["big"] or len(pts) < BOTH:
        return fit
    went = lambda T, p: float(np.percentile(np.linalg.norm(apply(T, p) - p, axis=1), 90))
    left = tree.query(home)[0] > near
    pairs = []  # two motions that may be the two parts', and whether the second is the one that was being followed
    if other is not None:
        seeds = home[left & (tree.query(apply(other, home))[0] < reach)]
        if len(seeds) >= 50:
            T, miss = other, np.inf
            for _ in range(2):
                T, miss = align(seeds, cloud, tree, T, reach=reach, keep=0.9)
            if miss <= near:
                pairs.append(((fit["T"], T), True))
    mid = pts.mean(0)
    at = (pts - mid) @ np.linalg.svd(pts - mid, full_matrices=False)[2][0]  # how far along the part each point lies, the way it is longest
    ends = []
    for end in (at <= np.percentile(at, 20), at >= np.percentile(at, 80)):
        T = fit["T"]
        for _ in range(3):
            T, miss = align(pts[end], cloud, tree, T, reach=2 * near, keep=0.95)
        if miss <= near:
            ends.append((T, pts[end]))
    if len(ends) == 2:
        (Ta, a), (Tb, b) = ends
        gap = lambda p: float(np.percentile(np.linalg.norm(apply(Ta, p) - apply(Tb, p), axis=1), 90))
        if min(gap(a) / (near + 0.05 * went(Ta, a)), gap(b) / (near + 0.05 * went(Tb, b))) >= 1.5:
            pairs.append(((Ta, Tb), False))

    def apiece(pair):
        """The two motions, each fitted to what only it takes along. None if either takes too little for a part of its own.

        Each of the two has to take a fair share along that the other's motion
        would not: that is what two parts are. Each is fitted again to that
        share a few times over, since the first guess at either had some of
        the other in it.
        """
        pair = list(pair)
        for last in (False, False, True):
            with_a, with_b = (left & (tree.query(apply(T, home))[0] < near) for T in pair)
            only = [with_a & ~with_b, with_b & ~with_a]
            if min(o.sum() for o in only) < max(50, 0.1 * (with_a | with_b).sum()):
                return None
            if last:
                return pair, only, with_a & with_b
            for k in (0, 1):
                pair[k], miss = align(home[only[k]], cloud, tree, pair[k], reach=2 * near, keep=0.95)
                if miss > near:
                    return None

    # A part that was being followed is asked first: the two ends of one bone can be told apart
    # by a hair as well, and those are not two parts.
    for pair, mine in pairs:
        got = apiece(pair)
        if got:
            break
    else:
        return fit
    pair, only, both = got
    # What would land either way lies between them, and goes with whichever is nearer to it.
    both = np.flatnonzero(both)
    first = cKDTree(home[only[0]]).query(home[both])[0] <= cKDTree(home[only[1]]).query(home[both])[0] if len(both) else np.zeros(0, bool)
    two = []
    for share, theirs, T in ((only[0], first, pair[0]), (only[1], ~first, pair[1])):
        share = share.copy()
        share[both[theirs]] = True
        two.append((T, share))
    if not mine:
        two.sort(key=lambda e: (round(screw(e[0])[0] / 0.05), went(e[0], home[e[1]])))
        off = [float(np.median(np.linalg.norm(apply(T, home[m]) - apply(guess, home[m]), axis=1))) for T, m in two]
        if not np.allclose(guess, np.eye(4)) and off[1] < 0.5 * off[0]:
            two.reverse()  # the one that turned more is the one that was being followed
    (T, moved), rest = two
    T, slides = _plain(eyes, home[moved], cloud, tree, T)
    far = went(T, home[moved])
    return {**fit, "T": T, "moved": moved, "slides": slides, "far": far, "big": bool(far >= SURE * near), "also": rest}


def _motion(eyes, cloud, tree, guess, reach):
    """One rigid motion for what left its place, taken as all one part or as the plainest of several."""
    stays = tree.query(eyes.cloud)[0] < eyes.near
    gone = eyes.cloud[~stays]
    if len(gone) < 20 + 3 * eyes.floor:
        return None, gone
    # With nothing known yet, a part was looked for within reach of where it lay. A fit that has it
    # further off than that found something else: two fingers closing on each other, taken for one
    # that jumped across.
    fresh = np.allclose(guess, np.eye(4))
    sound = lambda f: f is not None and not (fresh and f["far"] > reach)
    fit = _one(eyes, cloud, tree, stays, gone, guess, reach)
    if len(gone) < 60 or (sound(fit) and not fit["part"]):
        return fit if sound(fit) else None, gone
    # A motor can move two parts at once, each its own way, and no one motion fits both. Start from
    # patches of what left, each small enough to be all one part, and see how much goes with each.
    found = [f for f in [fit] + [_one(eyes, cloud, tree, stays, patch, guess, reach) for patch in _patches(gone)] if sound(f)]
    if not found:
        return None, gone
    count = lambda f: int(f["moved"].sum())
    if fresh:
        # Two fingers alike, moving apart: one of them turned right round lands on the other, and
        # that fits as well as each going its own short way. The plainest story is the one to
        # start from: the least turned, among those that take a fair share along, and then the most.
        fair = [f for f in found if count(f) >= 0.5 * max(count(f) for f in found)]
        return min(fair, key=lambda f: (round(screw(f["T"])[0] / 0.35), -count(f))), gone
    # after that, the one that was being followed
    off = lambda f: float(np.median(np.linalg.norm(apply(f["T"], eyes.cloud[f["moved"]]) - apply(guess, eyes.cloud[f["moved"]]), axis=1)))
    return min(found, key=off), gone


def _patches(gone, count=6) -> list:
    """Bits of what left its place, spread out over it, each about a quarter of the whole across."""
    centre = gone.mean(0)
    size = float(np.percentile(np.linalg.norm(gone - centre, axis=1), 90))
    tree, seeds = cKDTree(gone), [int(np.argmax(np.linalg.norm(gone - centre, axis=1)))]
    far = np.linalg.norm(gone - gone[seeds[0]], axis=1)
    while len(seeds) < count:
        seeds.append(int(np.argmax(far)))
        far = np.minimum(far, np.linalg.norm(gone - gone[seeds[-1]], axis=1))
    out = [gone[tree.query_ball_point(gone[k], 0.5 * size)] for k in seeds]
    return [pts for pts in out if 20 <= len(pts) < len(gone)]


def _one(eyes, cloud, tree, stays, start, guess, reach):
    """One rigid motion, begun from some of the points that left, and everything that goes with it."""
    T, miss = align(start, cloud, tree, guess, reach=reach)
    for _ in range(2):
        lands = tree.query(apply(T, eyes.cloud))[0] < eyes.near
        if (lands & ~stays).sum() < 20:
            return None
        T, miss = align(eyes.cloud[lands & ~stays], cloud, tree, T, reach=2 * eyes.near, keep=0.95)
    if miss > eyes.near:
        return None
    lands = tree.query(apply(T, eyes.cloud))[0] < eyes.near
    moved = lands & ~stays
    part = bool(moved.sum() < 0.7 * (~stays).sum())
    if part:
        # A good part of what left did not go this way. If that was another part moving, it pulled
        # on the fit to begin with: go on from only what does land until that pull is gone.
        for _ in range(6):
            if moved.sum() < 20:
                return None
            T, miss = align(eyes.cloud[moved], cloud, tree, T, reach=2 * eyes.near, keep=0.95)
            lands = tree.query(apply(T, eyes.cloud))[0] < eyes.near
            moved = lands & ~stays
        if miss > eyes.near:
            return None
    src = eyes.cloud[moved]
    if len(src) < 20:
        return None
    # a motion barely above what two still looks differ by is good for following
    # the part to the next step, but it is not a measurement
    far = float(np.percentile(np.linalg.norm(apply(T, src) - src, axis=1), 90))
    big = bool(far >= SURE * eyes.near)
    T, slides = _plain(eyes, src, cloud, tree, T)
    return {"T": T, "moved": moved, "slides": slides, "after": tree, "big": big, "far": far, "part": part}


def _plain(eyes, src, cloud, tree, T):
    """Would a plain slide explain a motion just as well? Returns the motion to keep, and whether it is a slide."""
    shift = np.eye(4)
    shift[:3, 3] = apply(T, src).mean(0) - src.mean(0)
    S, _ = align(src, cloud, tree, shift, reach=2 * eyes.near, keep=0.95, only_shift=True)
    err = lambda X: float(np.mean(np.sort(tree.query(apply(X, src))[0])[: int(0.95 * len(src))]))
    # only if the fitted turn is too small to tell apart from none across the part
    spread = float(np.percentile(np.linalg.norm(src - src.mean(0), axis=1), 95))
    slides = screw(T)[0] * spread < eyes.near and err(S) < 1.15 * err(T) + 0.02 * eyes.grain
    return (S if slides else T), slides


def _grow(eyes: _Eyes, motor: int, sign: int):
    """Step further and further one way until the motion is easy to measure."""
    found, hint, step, looks, sure = None, np.zeros((0, 3)), 2.0, [], False
    plain = lambda f: (-1 if f["slides"] else round(screw(f["T"])[0] / 0.35), -int(f["moved"].sum()) // 1.2)  # a slide before a turn, a small turn before a big one, then what takes clearly more along
    slack = eyes.slack
    for _ in range(20):
        got = eyes.go({motor: sign * step})[motor]
        stuck = abs(got) < 0.9 * step - slack
        if abs(got) < 1 and step <= 2 * slack:
            step *= 2  # a real servo does not answer a step inside its own dead band: that is not an end stop
            continue
        if abs(got) < 1 or (found and abs(got) <= abs(found["ticks"])):
            break
        cloud = eyes.see()
        if len(cloud) < 50:
            break
        tree = cKDTree(cloud)
        if not eyes.focus and abs(got) > abs(eyes.widest.get(motor, (0,))[0]):
            eyes.widest[motor] = (got, tree, eyes.near)
        guess, reach, other = np.eye(4), 6 * eyes.near, None
        if found:  # carry the last fit forward to the new step
            guess, reach = _scaled(found["T"], got / found["ticks"]), 3 * eyes.near
            if found.get("also"):
                other = _scaled(found["also"][0], got / found["ticks"])
        fit, gone = _fit(eyes, cloud, tree, guess, reach, other)
        follows = found is not None
        if found and not sure:
            # What is being followed has not been seen the same way twice yet, and a first reading
            # taken from a part that had barely moved can be anything. Until two looks agree, each
            # is also read as if it were the first, and the plainer reading of the two is kept.
            # Plainer is no use if it leaves most of what moved unexplained, though: of what the
            # reading being followed takes along, the other has to take a fair share too.
            anew, _ = _fit(eyes, cloud, tree, np.eye(4), 6 * eyes.near)
            takes = lambda f: int(f["moved"].sum()) + (int(f["also"][1].sum()) if f.get("also") else 0)
            if anew and (fit is None or (plain(anew) < plain(fit) and takes(anew) >= 0.4 * takes(fit))):
                fit, follows = anew, False
        hint = gone if len(gone) else hint
        if fit:
            fit["ticks"], fit["size"], fit["looks"] = got, _size(fit, eyes), looks[-2:]
            agreed = follows and fit["big"] and _agree(found, fit)
            sure = sure or agreed
            found = fit
            if fit["size"] >= 1 and agreed:
                break
        looks.append((got, tree))
        if stuck:
            break
        if found and not found["slides"] and screw(found["T"])[0] > 1.2:
            break  # nothing is measured better by turning it further, and past half a turn it reads as the other way round
        step *= 2
    eyes.go({})
    if found and found["big"] and _holds(eyes, motor, found):
        if not sure:
            # No two looks told the same story: the joint was stopped before a second one could.
            # That may be all there is this way, but it is never plenty. The other way gets its turn.
            found["size"] = min(found["size"], 0.99)
        return found, hint
    return None, hint


def _scaled(T, k) -> np.ndarray:
    """A motion carried on to k times as far, the way one joint would take it."""
    angle, axis, point, along = screw(T)
    out = turn(axis, point, angle * k)
    out[:3, 3] += axis * along * k
    return out


def _order(eyes: _Eyes, joints: list, say) -> None:
    seen = [j for j in joints if j.seen and j.moved.sum() >= 12]
    n = len(seen)
    over = np.zeros((n, n), bool)  # over[a, b]: a is somewhere above b
    part = np.full((n, n), np.nan)  # part[a, b]: of what b carries, the share a was seen to carry too. Not a number where a could not say
    unsure = []
    for a in range(n):
        for b in range(a + 1, n):
            if _drive(seen[a]) == _drive(seen[b]):
                # Two parts on one motor: neither can be moved without the other, so nothing here can
                # say that one carries the other. Sending the motor further did, when they were found.
                if seen[b].on is seen[a] or seen[a].on is seen[b]:
                    over[(a, b) if seen[b].on is seen[a] else (b, a)] = True
                continue
            ab = _share(seen[b], seen[a])  # share of what b carries that a carries too
            ba = _share(seen[a], seen[b])
            part[a, b], part[b, a] = (np.nan if ab is None else ab), (np.nan if ba is None else ba)
            if ab is None or ba is None:
                unsure.append((a, b, 0.0, 0.0))
            elif max(ab, ba) >= 0.9 and min(ab, ba) < 0.9:
                # everything the lower joint carries, the upper one carries too
                over[(a, b) if ab > ba else (b, a)] = True
            elif max(ab, ba) >= 0.3:
                unsure.append((a, b, ab, ba))
    say(f"{len(unsure)} pairs need a second look")
    shared = lambda j: bool(_mates(joints, j))

    def above(a, b) -> None:
        """a is over b, and so is all that is over a, over b and over all that b is over."""
        if over[b, a]:
            return  # what is settled already says the opposite: a ring is no skeleton
        ups, downs = np.append(np.flatnonzero(over[:, a]), a), np.append(np.flatnonzero(over[b]), b)
        over[np.ix_(ups, downs)] = True

    plain, over = np.argwhere(over), np.zeros((n, n), bool)
    for a, b in plain:
        above(a, b)
    apart = (part < 0.3) & (part.T < 0.3)  # each was seen to leave the other's part alone

    def could(a, b) -> bool:
        """Going by what is settled, can a still be over b?

        Not if a was seen to leave b's part where it was. And not if a has
        nothing to do with something that is over b: all that is over one part
        is one chain, so a would be over that one or under it.
        """
        return not part[a, b] < 0.3 and not apart[a, over[:, b]].any()

    # The pairs most alike in what they carry are next to each other in a chain. With those
    # settled first, the ones further apart follow from them and need no look at all.
    for a, b, ab, ba in sorted(unsure, key=lambda u: -min(u[2], u[3])):
        if over[a, b] or over[b, a]:
            continue
        if ab < ba:
            a, b, ab, ba = b, a, ba, ab  # a is the one that carries more, if either does
        same = min(ab, ba) >= 0.9  # they carry the same parts, so one is above the other
        up = could(a, b) and _drags(eyes, seen[a], seen[b], shared(seen[b]))
        # The one that carries more is seen to take the other's axis along: two things that say
        # the same. Only where they do not is the pair tried the other way round as well.
        down = False if up and ab - ba >= 0.01 else could(b, a) and _drags(eyes, seen[b], seen[a], shared(seen[a]))
        if (up and not down) or (same and up is None and down is False):
            above(a, b)
        elif (down and not up) or (same and down is None and up is False):
            above(b, a)
        elif max(ab, ba) >= 0.9 and abs(ab - ba) >= 0.01:
            # moving both could not tell; the one that carries a bit more is above
            above(a, b)
    place = {id(j): k for k, j in enumerate(seen)}
    for b in sorted(range(n), key=lambda b: len(_up(seen[b]))):
        if id(seen[b].on) in place:
            over[:, b] |= over[:, place[id(seen[b].on)]]  # whatever carries its mate carries it
    depth = over.sum(0)
    for b in range(n):
        above = np.flatnonzero(over[:, b])
        if len(above):
            seen[b].parent = seen[above[np.argmax(depth[above])]].motor
    for j in joints:
        if j.on is not None:
            j.parent = j.on.motor


def _verdict(joint: Joint, pts: np.ndarray):
    """For each point: does this joint clearly carry it, clearly not, or neither."""
    view, near = joint.eyes, joint.eyes.near
    inside = np.ones(len(pts), bool)
    if view.focus:
        inside = np.linalg.norm(pts - view.focus[0], axis=1) < 0.98 * view.focus[1]
    yes, no = np.zeros(len(pts), bool), np.zeros(len(pts), bool)
    if inside.any():
        stays = joint.after.query(pts[inside])[0] < near
        lands = joint.after.query(apply(joint.T, pts[inside]))[0] < near
        yes[inside], no[inside] = lands & ~stays, stays & ~lands
        if joint.stayed is not None:
            yes[inside] &= joint.stayed.query(pts[inside])[0] > 0.5 * near
    if joint.whole:  # nothing outside its view moves with it
        no[~inside] = True
    elif not inside.all():
        # Its part may run on out of its view. But the whole robot was looked at with this motor at
        # its furthest, and what is still in its place there, with nothing where this joint would
        # have put it, was not carried. That look is too coarse to say that anything was.
        got, tree, coarse = view.top.widest.get(_drive(joint), (0, None, 0))
        if tree is not None:
            out = pts[~inside]
            no[~inside] = (tree.query(out)[0] < coarse) & (tree.query(apply(joint.alone(got), out))[0] > coarse)
    if joint.pose:
        # It was measured with other parts held aside. What was not in its view to begin with
        # is one of those, or was hidden behind one: it has nothing to say about either. Out of
        # its view that goes by the look at the whole robot its measurement began with.
        if joint.before is None:
            joint.before = cKDTree(view.cloud)
        absent = joint.before.query(pts)[0] > near
        if view.focus and not view.top.focus and not inside.all():
            top = view.top
            if getattr(top, "first", None) is None:
                top.first = cKDTree(top.cloud)
            absent[~inside] = top.first.query(pts[~inside])[0] > top.near
        yes[absent], no[absent] = False, False
    return yes, no


def _share(child: Joint, parent: Joint):
    """Of the points child carries, the share that parent carries as well.

    Only points where parent's motion gave a clear answer count. Points near
    parent's axis, or on a surface that slides along itself, say nothing.
    """
    pts = child.eyes.cloud[child.moved]
    if len(pts) > 3000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 3000, replace=False)]
    yes, no = (int(v.sum()) for v in _verdict(parent, pts))
    return yes / (yes + no) if yes + no >= 12 else None


def _drags(eyes: _Eyes, a: Joint, b: Joint, shared=False):
    """Does moving a carry b's axis with it? None when the test can't say.

    a goes to the step it was measured at. Then b is pushed as far as a
    third of a radian if it will go, and we see which story fits what moved:
    b turning about its own axis where it always was, or about that axis
    after a took it along.
    """
    want = abs(b.step) if b.kind == "slider" else max(abs(b.step), 0.35 / b.per_tick)
    part = b.eyes.cloud[b.moved]
    part = part[:: max(1, len(part) // 400)]
    aside = {**a.pose, **b.pose}
    for sign in (np.sign(b.step), -np.sign(b.step)):
        got = eyes.go({**aside, a.motor: a.step, b.motor: sign * want})
        if abs(got[a.motor] - a.step) > max(2 + eyes.slack, 0.05 * abs(a.step)) or got[b.motor] * sign < 0.9 * abs(b.step) - eyes.slack:
            continue
        Tb = b.alone(got[b.motor])
        carried = a.T @ Tb @ inverse(a.T)
        focus, near = None, eyes.near
        if b.eyes.focus:  # look where b's parts are in either story
            spots = np.vstack([part, apply(a.T, part), apply(Tb, part), apply(carried @ a.T, part)])
            centre = (spots.min(0) + spots.max(0)) / 2
            radius = 1.2 * np.linalg.norm(spots - centre, axis=1).max()
            focus, near = (centre, radius), b.eyes.near * max(1.0, radius / b.eyes.focus[1])
        second = eyes.see(focus)
        eyes.go({**aside, a.motor: a.step})
        first = eyes.see(focus)
        if min(len(first), len(second)) < 50:
            continue
        tree = cKDTree(second)
        pts = first[tree.query(first)[0] > near]
        if shared and len(pts):
            # b's motor moves other parts as well, and they have left their places too. Only b's own are asked
            own = b.eyes.cloud[b.moved]
            pts = pts[cKDTree(np.vstack([own, apply(a.T, own)])).query(pts)[0] < 2 * near]
        if len(pts):
            pts = pts[np.linalg.norm(apply(carried, pts) - apply(Tb, pts), axis=1) > near]  # where the stories differ
        if len(pts) < 12:
            continue
        with_a = np.median(tree.query(apply(carried, pts))[0])
        alone = np.median(tree.query(apply(Tb, pts))[0])
        if min(with_a, alone) < near and min(with_a, alone) < 0.7 * max(with_a, alone):
            eyes.go({})
            return bool(with_a < alone)
    eyes.go({})
    return None
