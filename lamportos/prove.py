"""Check a skeleton in poses it was not measured in, and mend what does not hold.

Every joint was measured from the start pose, one motor at a time. Here the
whole robot is put in some other pose and each motor is stepped again. If the
skeleton is right it says how the parts will move, and they either land where
it says or they do not. A joint that fails is measured afresh in that pose and
in the next. Carried back to the start pose, two measurements of one joint
only tell the same story if it is hung on the right parent, so that is how the
parent is found. A joint nothing can be made to agree on is left out and kept
still from then on.
"""
import numpy as np
from scipy.spatial import cKDTree

from .discover import Joint, Skeleton, _down, _drive, _Eyes, _frames, _keep, _mates, _probe, _refine, _unseen, _up, _verdict
from .geometry import align, apply, inverse, screw, turn

ROUNDS = 4


def prove(eyes: _Eyes, joints: list, say) -> None:
    rng = np.random.default_rng(1)
    part = {}  # some of what each joint carries, as it lay in the start pose
    for j in joints:
        if j.seen:
            pts = j.eyes.cloud[j.moved]
            part[j.motor] = pts[:: max(1, len(pts) // 300)]
    mid = (eyes.cloud.min(0) + eyes.cloud.max(0)) / 2
    whole = float(np.linalg.norm(eyes.cloud - mid, axis=1).max())
    tests, fresh = {m: [] for m in part}, {m: [] for m in part}
    part["not on"] = _strangers(joints, part)
    state, views = _settle(joints, tests, fresh, part), []
    for turn in range(ROUNDS):
        pose = _pose(eyes, joints, rng, turn)  # every round, even with nothing left in doubt: each pose is one more look at where the parts are
        hold = dict(enumerate(pose))
        wide = _Eyes(eyes.body, None, eyes.top)
        views.append((pose, cKDTree(wide.cloud), wide.near))
        there = None
        for j in _down(joints):
            if state[j.motor] == "holds":
                continue
            eyes.body.joints, eyes.body.hide = joints, _mates(joints, j)  # what its motor moves besides it is left out of the looks
            test = _step(wide, joints, j, pose, part[j.motor], whole)
            if test:
                tests[j.motor].append(test)
                if _check(joints, j, test) is not False or j.on is not None:
                    state = _settle(joints, tests, fresh, part)
                    continue
                again = _read(j, test)  # the same step, read as a measurement of its own
                if again is not None:
                    fresh[j.motor].append((pose, again, False))
                    state = _mend(joints, tests, fresh, part, say)
                    if state[j.motor] == "holds":
                        continue
            if j.on is not None:
                continue  # what it rides on was settled when it was found, and what it does there is all it is: there is nothing to hang elsewhere
            # it went somewhere else, or could not be tried here at all: measure it from scratch in this pose
            if there is None:
                eyes.go(hold)
                there = _Eyes(eyes.body)  # this pose is the start pose for a fresh measurement
                eyes.top.looks += there.looks
            before = there.looks
            again = _probe(there, j.motor)
            eyes.top.looks += there.looks - before
            if again.seen:
                fresh[j.motor].append((pose, again, True))
            state = _mend(joints, tests, fresh, part, say)
        eyes.body.hide = []
    state = _mend(joints, tests, fresh, part, say, last=True)
    _seat(joints, part, views, {m for m, v in state.items() if v == "holds"}, say)
    eyes.go({})
    for j in _down(joints):
        if j.shown is not None and state[j.motor] == "holds":
            _again(eyes, joints, j, say)
        j.shown = None
    for j in _down(joints):
        j.proved = state[j.motor] == "holds"
        if state[j.motor] == "fails":
            # it will be kept still from now on, so what rides on it rides on whatever it rode on
            j.seen, j.why = False, "did not hold in other poses"
            for other in joints:
                if other.parent == j.motor:
                    other.parent = j.parent
            say(f"motor {j.motor}: left out, it did not hold in other poses")
            for other in _down(joints):
                if any(q is j for q in _up(other)):  # what was written as riding on it has nothing to ride on
                    other.seen, other.proved, other.why = False, False, "the part that carries it did not hold in other poses"
                    for q in joints:
                        if q.parent == other.motor:
                            q.parent = j.parent
                    say(f"motor {other.motor}: left out with it")


def _chain(joints: list, motor) -> list:
    by_motor, out = {j.motor: j for j in joints}, []
    while motor is not None and motor not in out:
        out.append(motor)
        motor = by_motor[motor].parent
    return out


def _strangers(joints: list, part: dict) -> dict:
    """For each joint, the joints that plainly do not carry it: moving them left its part where it was.

    Nothing can ride on a joint that does not move it, however well two
    measurements happen to agree under it. Plainly is the word. A round part
    turned about its own middle looks the same before and after, and that is
    no proof it was not turned.
    """
    out = {}
    for j in joints:
        if j.motor not in part or j.pose:
            continue
        out[j.motor] = set()
        for p in joints:
            if p.motor in part and p.motor != j.motor and p.whole and not p.pose:
                yes, no = (int(v.sum()) for v in _verdict(p, part[j.motor]))
                if yes + no >= 12 and yes < 0.3 * (yes + no):
                    out[j.motor].add(p.motor)
    for j in joints:  # nor on another part of its own motor: the two never move apart, so nothing could show it
        if j.motor in part and _mates(joints, j):
            out.setdefault(j.motor, set()).update(q.motor for q in _mates(joints, j))
    return out


def _pose(eyes: _Eyes, joints: list, rng, turn=0) -> np.ndarray:
    """Send every joint somewhere else. Returns where the motors really ended up, from the start pose.

    Each joint goes a different share of its way every time, so that no two
    poses have it in the same place: what rides on it has to show that.
    """
    want = {}
    for j in joints:
        if not j.seen:
            continue
        lo, hi = sorted((j.lo, j.hi))
        side, other = (hi, lo) if rng.random() < 0.5 else (lo, hi)
        if abs(side) < 0.25 * abs(other):
            side = other
        most = abs(side)
        if j.kind == "hinge":
            most = min(most, 1.3 / j.per_tick)  # far enough to tell, not so far that everything is folded up
        share = (0.25, 0.65, 0.45, 0.85)[(turn + j.motor) % 4] + rng.uniform(-0.05, 0.05)
        want[j.motor] = np.sign(side) * most * share
    for share in (0.25, 0.5, 0.75, 1.0):  # a little at a time, so fewer parts get in each other's way
        got = eyes.go({m: t * share for m, t in want.items()})
    return got


def _step(wide: _Eyes, joints: list, j, pose, pts, whole):
    """Step one motor in this pose and keep what the cameras saw leave its place."""
    frames, hold = _frames(joints, pose), dict(enumerate(pose))
    link = Skeleton(joints, None, 0.0).links(pts)
    mine = {j.motor} | {q.motor for q in joints if q.seen and j.motor in _chain(joints, q.motor)}
    was = [pts[link == k] for k in np.unique(link) if int(k) in mine]
    now = [apply(frames[int(k)], pts[link == k]) for k in np.unique(link) if int(k) in mine]
    if not now:
        return None
    now, size, at = np.vstack(now), abs(_dose(j)), pose[j.motor]
    travel = float(np.percentile(np.linalg.norm(now - np.vstack(was), axis=1), 90))  # how far this pose has carried the part
    first = -np.sign(at) or 1.0  # back towards the start pose first: that way was free a moment ago
    for sign in (first, -first):
        spots = np.vstack([now, apply(_swing(joints, j, pose, sign * size), now)])
        centre = (spots.min(0) + spots.max(0)) / 2
        radius = max(1.3 * np.linalg.norm(spots - centre, axis=1).max(), 8 * wide.grain)
        view = wide if radius > 0.6 * whole else _Eyes(wide.body, (centre, radius), wide.top)
        if len(view.cloud) < 200:
            continue
        got = view.go({**hold, j.motor: at + sign * size})[j.motor] - at
        after = view.see()
        view.go(hold)
        if abs(got) < 0.3 * size or len(after) < 50:
            continue
        tree = cKDTree(after)
        before = view.cloud
        if view is wide and view.body.hide:
            before = _unseen(view.body, before, view.near)  # that look was taken before anything was left out: leave the same parts out of it
        gone = before[tree.query(before)[0] > view.near]
        if len(gone) < 20 + 3 * view.floor:
            continue
        return dict(pose=pose, got=got, gone=gone[:: max(1, len(gone) // 2000)], after=tree, near=view.near, floor=view.floor, wide=view is wide, travel=travel)
    return None


def _swing(joints: list, j, pose, ticks) -> np.ndarray:
    """How a joint's part moves, with the robot in this pose, when its motor goes so many ticks further.

    For most joints that is the joint's own turn, carried to where the pose
    has put it. A part that rides on another part of its motor goes with that
    one as well.
    """
    then = np.array(pose, float)
    then[[q.motor for q in joints if _drive(q) == _drive(j)]] += ticks
    return _frames(joints, then)[j.motor] @ inverse(_frames(joints, pose)[j.motor])


def _check(joints: list, j, test):
    """Does the skeleton as it stands say where the parts went in this test?

    True if it does, False if they were seen to go somewhere else, None if
    too little was seen to tell. Parts get hidden behind each other in a pose
    like this, so it is not asked that everything shows up again. What does
    show up where the skeleton said is fitted once more, freely, and has to
    want to stay there. And if hardly anything shows up there, that only
    counts against the skeleton when the parts are found somewhere else.
    Where they did what the joint says, only a little to one side of where
    the chain above has put it in this pose, that tells nothing either way.
    """
    said = _swing(joints, j, test["pose"], test["got"])
    gone, tree, near = test["gone"], test["after"], test["near"]
    test.pop("fit", None)
    lands = tree.query(apply(said, gone))[0] < near
    if lands.sum() < 20 or lands.mean() < 0.4:
        if len(gone) < 100:
            return None
        moved = np.percentile(np.linalg.norm(apply(said, gone) - gone, axis=1), 90)
        for T in (said, np.eye(4)):  # look for them from where they should be, and from where they were
            for reach in (max(6 * near, 0.5 * moved), 3 * near, 1.5 * near):
                T, _ = align(gone, tree.data, tree, T, reach=reach, keep=0.9)
            found = tree.query(apply(T, gone))[0] < near
            if found.mean() >= 0.7 and _apart(said, T, gone[found], near, tight=True) >= 1:
                test["fit"], test["fits"] = T, gone[found]
                return None if _aside(said, T, gone[found], near, test.get("travel", 0.0)) else False
        return None
    T = said
    for _ in range(2):
        T, _ = align(gone[lands], tree.data, tree, T, reach=2 * near, keep=0.95)
        lands = tree.query(apply(T, gone))[0] < near
        if lands.sum() < 20:
            return None
    test["fit"], test["fits"] = T, gone[lands]
    if _apart(said, T, gone[lands], near, tight=True) < 1:
        return True
    return None if _aside(said, T, gone[lands], near, test.get("travel", 0.0)) else False


def _aside(said, T, pts, near, travel) -> bool:
    """Is the motion that was seen the one the skeleton said, only about a line a little to one side?

    A joint far down a chain is wherever everything above it has put it. Each
    of those was measured with a small error of its own, and in a pose that
    turns them all the errors add up at the far end: the part is some
    millimetres from where the skeleton has it, and so is the line it turns
    about. That is no fault of this joint's. The line may be off by what two
    things measured apart may differ by, going by how far the pose has carried
    the part. Brought onto the line that was seen, the motion has to be the
    same as closely as it is asked anywhere.
    """
    a, axis, at, _ = screw(said)
    b, seen, there, _ = screw(T)
    tilt = float(np.arccos(np.clip(axis @ seen, -1, 1)))
    if tilt > 0.05 or (a < 1e-6) != (b < 1e-6):
        return False
    mid = pts.mean(0)
    cross = np.cross(axis, seen)
    S = turn(cross / np.linalg.norm(cross), mid, tilt) if np.linalg.norm(cross) > 1e-9 else np.eye(4)
    if a >= 1e-6:
        # a hinge: both lines go by the part, each at the place nearest its middle
        foot = lambda point, line: point + ((mid - point) @ line) * line
        S[:3, 3] += foot(there, seen) - apply(S, foot(at, axis)[None])[0]
        if np.percentile(np.linalg.norm(apply(S, pts) - pts, axis=1), 90) > near + 0.05 * travel:
            return False
    return _apart(S @ said @ inverse(S), T, pts, near, tight=True) < 1


def _read(j, test):
    """The motion fitted in a test, as a joint measured in that pose. None if the test saw too little."""
    if "fit" not in test:
        return None
    T, got = test["fit"], test["got"]
    angle, axis, point, _ = screw(T)
    out = Joint(j.motor, seen=True, kind=j.kind, step=got, T=T)
    if j.kind == "hinge":
        if angle < 1e-6:
            return None
        out.axis, out.point, out.per_tick = axis, point, angle / abs(got)
    else:
        travel = np.linalg.norm(T[:3, 3])
        if travel < 1e-9:
            return None
        out.axis, out.point, out.per_tick = T[:3, 3] / travel, np.zeros(3), travel / abs(got)
    if got < 0:
        out.axis = -out.axis
    out.eyes = _Near(test["near"])
    return out


class _Near:
    def __init__(self, near):
        self.near = near


def _dose(j) -> float:
    """Ticks to compare two accounts of a joint at: a third of a radian, or the step it was measured with."""
    if j.kind != "hinge":
        return j.step
    return np.sign(j.step) * max(abs(j.step), 0.3 / j.per_tick)


def _apart(a, b, pts, near, tight=False) -> float:
    """How far apart two motions put the same part, against how far it moves at all. Under 1 they agree.

    tight is for two accounts of one and the same step. Otherwise the two
    were measured apart, each with its own error.
    """
    pa, pb = apply(a, pts), apply(b, pts)
    gap = np.percentile(np.linalg.norm(pa - pb, axis=1), 90)
    moved = np.percentile(np.linalg.norm(pa - pts, axis=1), 90)
    return float(gap / (0.5 * near + 0.06 * moved if tight else near + 0.05 * moved))


LEAN, RATE = 0.1, 0.05  # how far two readings of one joint may lean apart, in radians, and differ in how far a tick takes it


def _same(a, b, pts, near) -> float:
    """How far two readings of a joint, taken apart, are from telling one story. Under 1 they agree.

    Where they put the joint's own part is not all of it. A part that lies
    along the line it turns about lands in nearly the same place under two
    hinges that lean well apart, and whatever hangs further out on it would
    not. So the two lines may also lean apart only so far, and a tick may
    take the part only so much further in one reading than in the other.
    """
    gap = _apart(a, b, pts, near)
    (ta, la, _, sa), (tb, lb, _, sb) = screw(a), screw(b)
    if (ta < 1e-6) != (tb < 1e-6):
        return max(gap, 2.0)  # one turns and the other slides
    far = (ta, tb) if ta >= 1e-6 else (sa, sb)
    if min(far) < 1e-9:
        return gap
    lean = float(np.arccos(np.clip(la @ lb, -1, 1)))
    if not np.isfinite(lean):
        return gap  # half a turn has no one line to compare
    return max(gap, lean / LEAN, abs(far[1] / far[0] - 1) / RATE)


def _back(F, again, ticks):
    """A motion measured in another pose, as it would be in the start pose if F is what carried the joint there."""
    return inverse(F) @ again.motion(ticks) @ F


def _settle(joints: list, tests: dict, fresh: dict, part: dict) -> dict:
    """Where every seen joint stands: "holds", "fails", or "open" while nothing has been able to tell.

    A joint holds if every fresh measurement of it agrees with the first, or
    if it passed in the poses it was tried in. It fails if it was seen to go
    somewhere else and never passed, or went somewhere else twice. One pass
    and one fail is one too few of either. A measurement made from scratch in
    another pose that tells another story than the first is a fail of that
    kind too, while nothing has spoken for the joint.

    A part that rides on another part of its motor is tried with that other
    part left out of the looks, and it is left out by where the skeleton has
    it in the pose. A little of it shows through wherever that is a hair off,
    and what shows through goes its own way. So for such a part one pass
    stands, whatever the other tries came to: nothing but the part itself
    lands where two joints together were said to put it.
    """
    state = {}
    for j in _down(joints):
        t, seen = _dose(j), fresh[j.motor]
        agrees = [
            _same(j.motion(t), _back(_frames(joints, pose).get(j.parent, np.eye(4)), f, t), part[j.motor], max(j.eyes.near, f.eyes.near)) < 1
            for pose, f, _ in seen
        ]
        if seen and all(agrees):
            state[j.motor] = "holds"
            continue
        marks = [_check(joints, j, test) for test in tests[j.motor]]
        good, bad = marks.count(True), marks.count(False)
        other = any(scratch and not ok for ok, (_, _, scratch) in zip(agrees, seen))
        if j.on is not None and good:
            state[j.motor] = "holds"
        elif bad >= 2 or ((bad or other) and not good):
            state[j.motor] = "fails"
        elif good and (not bad or good >= 2):
            state[j.motor] = "holds"
        else:
            state[j.motor] = "open"
    return state


def _mend(joints: list, tests: dict, fresh: dict, part: dict, say, last=False) -> dict:
    """Hang doubtful joints where their fresh measurements agree, until nothing changes."""
    state, fixed = _settle(joints, tests, fresh, part), set()
    for _ in range(len(joints)):
        changed = False
        for j in _down(joints):
            if state[j.motor] == "holds" or not fresh[j.motor]:
                continue
            if any(state.get(up) != "holds" for up in _chain(joints, j.parent)) and not last:
                continue  # something it rides on is still in doubt: wait for that first
            sure = {m for m, v in state.items() if v == "holds"} - part["not on"].get(j.motor, set())
            found = _place(joints, j, fresh[j.motor], part[j.motor], sure)
            if found is None:
                continue
            parent, new, shown = found
            if parent == j.parent and (new is None or j.motor in fixed):
                continue
            fixed.add(j.motor)
            what = []
            was = j.parent
            if new is not None:
                j.kind, j.axis, j.point, j.per_tick = new
                j.shown = shown
                what.append("axis taken from another pose")
            if parent != was:
                what.insert(0, f"rides on {'the base' if parent is None else parent}, not {'the base' if was is None else was}")
            say(f"motor {j.motor}: " + ", ".join(what))
            if parent != was:
                _hang(joints, j, parent, part, say, shown)
            changed = True
            state = _settle(joints, tests, fresh, part)
        if not changed:
            break
    return state


def _again(eyes: _Eyes, joints: list, j, say) -> None:
    """Measure again, in the start pose, what a joint carries whose axis had to come from another pose.

    The first measurement was a poor one, or the axis would have stood, and
    what it took for the joint's part is what the model would file under it.
    By now it is known how the joint moves, and the other pose showed its
    part. So the look can go straight to where that part lies, close up.
    """
    pose, f = j.shown
    if not hasattr(f.eyes, "cloud") or f.moved is None or f.moved.sum() < 20:
        return
    pts = apply(inverse(_frames(joints, pose)[j.motor]), f.eyes.cloud[f.moved])  # that part, as it lies in the start pose
    lo, hi = sorted((j.lo, j.hi))
    side = hi if abs(hi) >= abs(lo) else lo
    ticks = float(np.sign(side) * min(abs(side), 0.35 / abs(j.per_tick))) if j.kind == "hinge" else float(side)
    if abs(ticks) < 1:
        return
    both = np.vstack([pts, apply(j.motion(ticks), pts)])  # the view has to hold the part before and after it moves
    centre = (both.min(0) + both.max(0)) / 2
    near = eyes.closer(centre, max(1.4 * float(np.linalg.norm(both - centre, axis=1).max()), 8 * eyes.grain))
    if len(near.cloud) < 200:
        return
    fit, _ = _refine(near, j.motor, dict(T=j.motion(ticks), ticks=ticks, size=1.0), eyes.near)
    if fit is None:
        return
    new = _keep(near, Joint(j.motor), fit)
    eyes.go({})
    if new.kind != j.kind or new.axis @ j.axis < np.cos(np.radians(3)):
        return  # it tells another story than the one that held in every pose: that one stands
    j.step, j.T, j.eyes, j.moved, j.after, j.stayed, j.whole = new.step, new.T, new.eyes, new.moved, new.after, new.stayed, new.whole
    say(f"motor {j.motor}: what it carries measured again, close up")


def _seat(joints: list, part: dict, views: list, sure: set, say) -> None:
    """Hang a joint elsewhere if that is where its part was seen to be, in two poses or more.

    How a joint moves does not always say what it rides on: a slider on a
    slider goes the same way whichever of the two carries it. Where its part
    is once they have moved does. Every pose the robot was put in was looked
    at whole, so each of them says where every part was.
    """
    by_motor = {j.motor: j for j in joints}
    for j in _down(joints):
        if j.motor not in part or j.motor not in sure or j.on is not None:
            continue
        pts = part[j.motor]
        pts = pts[Skeleton(joints, None, 0.0).links(pts) == j.motor]  # its own part, not what rides on it
        if len(pts) < 30:
            continue
        up = set(_chain(joints, j.parent))
        others = [p for p in [None] + sorted(sure) if p != j.parent and p != j.motor and (p is None or j.motor not in _chain(joints, p))]
        others = [p for p in others if p not in {q.motor for q in _mates(joints, j)}]
        votes = {p: 0 for p in others}
        for pose, tree, near in views:
            frames = _frames(joints, pose)
            there = lambda p: float((tree.query(apply(frames.get(p, np.eye(4)) @ j.motion(pose[j.motor]), pts))[0] < max(near, j.eyes.near)).mean())  # noqa: B023
            here = there(j.parent)
            for p in others:
                share = there(p)
                # A part moved along itself still lies on its own sides, all but its ends. So it is
                # not asked that one place fails outright: all of it is seen in one, and not in the other.
                if share >= 0.97 and here <= share - 0.08:
                    votes[p] += 1
                elif here >= 0.97 and share <= here - 0.08:
                    votes[p] -= len(views)  # seen once where it hangs now and not there: that settles it
        best = max(votes, key=votes.get, default=None)
        if best is None or votes[best] < 2:
            continue
        # where two would do, the one nearest to where it hangs now
        best = next((p for p in others if votes[p] == votes[best] and (p in up or by_motor.get(p) and by_motor[p].parent in up | {j.parent})), best)
        say(f"motor {j.motor}: rides on {'the base' if best is None else best}, not {'the base' if j.parent is None else j.parent}: that is where its part was in other poses")
        j.parent = best


def _hang(joints: list, j, parent, part: dict, say, shown) -> None:
    """Give a joint a new parent.

    If that lifts it over joints it used to ride on, and it carries all that
    they carry, the first measurement could not tell which of them comes
    first. Now it is known: they ride on it, and what rode on it rides on the
    last of them. shown is the measurement that settled it, and the pose it
    was made in: what moved there is what it carries.
    """
    by_motor = {q.motor: q for q in joints}
    over = _chain(joints, j.parent)
    over = over[: over.index(parent)] if parent in over else []  # the joints it is lifted over, nearest first
    old, j.parent = j.parent, parent
    pose, f = shown
    if not over or not hasattr(f.eyes, "cloud"):
        return
    top = by_motor[over[-1]]
    if top.on is not None:
        return  # that one rides on its mate, wherever its mate is
    rest = [q for q in joints if q.parent == j.motor and q.seen and q.on is None]
    top.parent = j.motor
    for q in rest:
        q.parent = old
    # with the order turned round, is the other's part where this joint's measurement saw things move?
    frames, pts = _frames(joints, pose), part[top.motor]
    link = Skeleton(joints, None, 0.0).links(pts)
    theirs = np.vstack([apply(frames.get(int(k), np.eye(4)), pts[link == k]) for k in np.unique(link)])
    mine = f.eyes.cloud[f.moved]
    if len(mine) >= 20 and (cKDTree(mine).query(theirs)[0] < 2 * f.eyes.near).mean() >= 0.7:
        say(f"motor {top.motor}: rides on {j.motor}, the other way round")
        return
    top.parent = parent  # it does not carry them after all
    for q in rest:
        q.parent = j.motor


def _place(joints: list, j, seen: list, pts, sure: set):
    """The parent under which this joint's measurements agree, and a new axis if the first one was off.

    Tried against every joint that already holds. The start pose measurement is
    kept when the fresh ones agree with it. If they only agree with each other,
    they replace it, but only measurements made from scratch count for that:
    one read off a test started from what the skeleton expected.
    """
    t = _dose(j)
    here = [j.parent] if j.parent is None or j.parent in sure else []  # sure: joints that hold and could carry this one
    others = [p for p in [None] + sorted(sure) if p != j.parent and (p is None or j.motor not in _chain(joints, p))]
    full = [k for k, (_, _, scratch) in enumerate(seen) if scratch]
    kept, pair, back = {}, {}, {}
    for parent in here + others:
        b = back[parent] = [(_frames(joints, pose).get(parent, np.eye(4)), f, max(j.eyes.near, f.eyes.near)) for pose, f, _ in seen]
        kept[parent] = max(_same(j.motion(t), _back(F, f, t), pts, near) for F, f, near in b)
        if len(full) >= 2:
            F0, f0, n0 = b[full[0]]
            pair[parent] = max(_same(_back(F0, f0, t), _back(F, f, t), pts, max(n0, near)) for F, f, near in [b[k] for k in full[1:]])

    def fresh(parent):
        pool = full or range(len(seen))
        k = max(pool, key=lambda k: abs(seen[k][1].step * seen[k][1].per_tick))  # the one that swung it furthest
        F, f, _ = back[parent][k]
        return f, (f.kind, F[:3, :3].T @ f.axis, apply(inverse(F), f.point), f.per_tick), seen[k][:2]

    # the strongest case: the first measurement and every fresh one tell the same story
    # where there is a choice, stay on the limb it already hangs on: the first look got the limb right more often than the order
    up = _chain(joints, j.parent) + [None]
    agree = {p: v for p, v in kept.items() if v < 1}
    if agree:
        parent = next((p for p in up if p in agree), min(agree, key=agree.get))
        if parent != j.parent and j.parent in kept and kept[parent] > 0.5 * kept[j.parent]:
            return None  # another parent only does a little better: not enough to move it
        f, new, shown = fresh(parent)
        # the first measurement stands unless a fresh one swung the joint much further
        return parent, new if abs(f.step * f.per_tick) > 2 * abs(j.step * j.per_tick) else None, shown
    # otherwise the fresh ones may agree among themselves, and then the first measurement was off
    if pair:
        best = min(pair, key=pair.get)
        if pair[best] < 1:
            kin = [p for p in up if p in pair and pair[p] <= max(2.5 * pair[best], 0.25)]
            if kin:
                best = kin[0]  # where it hangs now, or the nearest joint up the same limb, does about as well
            elif len(pair) > 1 and pair[best] > 0.4 * min(v for p, v in pair.items() if p != best):
                return None  # two poses can agree by chance under more than one parent
            return (best, *fresh(best)[1:])
    return None
