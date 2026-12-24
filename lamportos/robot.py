"""What a brain gets to drive.

Everything here is in metres and radians, in the frame the cameras report in.
None of it was told to the system. The joints, the limbs and the hands are
what it worked out by moving and watching, and a brain that has never seen
this robot can ask what they are and use them.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .body import Body
from .discover import discover
from .geometry import turn as spin
from .hands import Hand, hands
from .model import Model, _rotvec
from .reach import go, reach

ASIDE = 0.008  # a hand with one jaw comes down this far clear of the thing


@dataclass
class Limb:
    name: str
    link: int  # the part the point rides on
    point: np.ndarray  # the point a brain moves about, as it lay in the start pose
    joints: list  # the motors between the base and that part, base first
    hand: Hand | None = None  # set if this limb ends in something that closes


class Robot:
    def __init__(self, body: Body, model: Model):
        if model.eye is not None and hasattr(body, "knows"):
            body.knows(model)
        self.body, self.model = model.wire(body), model
        self.hands = hands(model)
        self.limbs, fingers = [], set()
        self.holding = {}  # the limbs whose hand shut on something, by name: where in the hand the thing sits, off the spot the fingers meet at
        self.settled = {}  # and the ones among them that had to feel for the middle of it
        for h in self.hands:
            if h.palm >= 0:  # a hand on the end of something: the spot between its fingers is what gets moved about
                self.limbs.append(Limb(f"hand{len(self.limbs)}", h.palm, h.centre, model.motors(h.palm), h))
                fingers |= set(h.fingers)
        ends = model.tips()
        for link, point in ends:
            if link not in fingers:
                self.limbs.append(Limb(f"limb{len(self.limbs)}", link, point, model.motors(link)))
        for link, point in ends:  # fingers can be told where to go one by one as well
            if link in fingers:
                self.limbs.append(Limb(f"finger{len(self.limbs)}", link, point, model.motors(link)))
        if model.eye is not None:  # the camera it carries can be sent places like the end of any limb
            link = int(model.eye["link"])
            self.limbs.append(Limb("camera", link, np.array(model.eye["at"][:3, 3]), model.motors(link)))

    @classmethod
    def learn(cls, body: Body, say=None) -> "Robot":
        """Find out what this body is, from nothing."""
        if hasattr(body, "learn"):  # its eyes ride on it, and that is learned another way: aboard.py
            return cls(body, body.learn(say))
        return cls(body, Model(discover(body, say=say)))

    @classmethod
    def load(cls, body: Body, path) -> "Robot":
        return cls(body, Model.load(path))

    def save(self, path) -> None:
        self.model.save(path)

    def limb(self, which) -> Limb:
        if isinstance(which, Limb):
            return which
        if isinstance(which, str):
            return next(x for x in self.limbs if x.name == which)
        return self.limbs[which]

    # what it is

    def describe(self) -> dict:
        """The body in plain numbers, for a brain that has never seen it."""
        m, ticks = self.model, self.model.home if self.body is None else self.body.read()  # with no body to ask: as it was when it was learned
        unit, now = np.abs(m.per_tick), (ticks - m.home)[m.drive] * m.per_tick
        joints = [
            dict(
                id=int(j), kind="hinge" if m.hinge[j] else "slider", unit="rad" if m.hinge[j] else "m",
                rides_on=int(m.parent[j]) if m.parent[j] >= 0 else None, now=_round(now[j]),
                **dict(zip(("lowest", "highest"), _round(sorted((m.lo[j] * m.per_tick[j], m.hi[j] * m.per_tick[j]))), strict=True)),
                finest_step=_round(unit[j]),
                **({} if m.drive[j] == j else {"moves_with": int(m.drive[j])}),  # no motor of its own: it goes when that joint goes
            )
            for j in m._order
        ]
        limbs = []
        for x in self.limbs:
            at, R = self.where(x, ticks)
            low, high = self._span(x)
            one = dict(name=x.name, joints=[int(j) for j in x.joints], at=_round(at), gets_from=_round(low), gets_to=_round(high))
            if x.hand:
                h = x.hand
                one["hand"] = dict(
                    opens_to=_round(h.width), fingers=len(h.fingers) + (len(h.fingers) == 1),
                    closes_along=_round(R @ h.across), points_along=_round(R @ h.along),
                )
            if x.name == "camera":
                one["looks_along"] = _round(R @ m.eye["at"][:3, 2])
            limbs.append(one)
        return dict(
            frame="metres, in the frame of the camera rig. Angles in radians. Joint values count from the pose it was switched on in.",
            joints=joints, limbs=limbs, unknown_motors=[int(j) for j in np.flatnonzero(~m.known)],
            size=_round(self._size()),
            use="look lists what is around the robot. take picks a thing up with a hand, by the top that look reports for it, and put sets it down "
            "somewhere. reach and nudge move the end of a limb and leave its hand as it is. close shuts or opens a hand where it is.",
        )

    def _size(self) -> float:
        """How big it is across. A robot that only has a camera on itself has not seen itself, and then it is how far the camera gets about."""
        if self.model.eye is None:
            return float(np.ptp(self.model.cloud, 0).max())
        low, high = self._span(self.limb("camera"))
        return float((high - low).max())

    def _span(self, limb: Limb):
        """The box a limb's point stays in, give or take: two corners."""
        if not hasattr(limb, "_box"):
            m, rng = self.model, np.random.default_rng(0)
            ticks = np.repeat(m.home[None], 1000, 0)
            ticks[:, limb.joints] += rng.uniform(np.ceil(m.lo[limb.joints]), np.floor(m.hi[limb.joints]), (1000, len(limb.joints)))
            at = np.array([m.where(limb.link, limb.point, t) for t in ticks])
            limb._box = at.min(0), at.max(0)  # the furthest it got in a thousand poses: it gets a little past that, and not to every corner
        return limb._box

    # where it is

    def joints(self, ticks=None) -> np.ndarray:
        """Every joint, in radians or metres from the pose it was switched on in."""
        ticks = self.body.read() if ticks is None else np.asarray(ticks, float)
        return (ticks - self.model.home)[self.model.drive] * self.model.per_tick

    def where(self, limb, ticks=None):
        """Where a limb's point is and how its part is turned since the start, going by the motors."""
        limb, ticks = self.limb(limb), self.body.read() if ticks is None else ticks
        return self.model.where(limb.link, limb.point, ticks), self.model.frames(ticks)[limb.link][:3, :3]

    def grip(self, limb) -> float:
        """How far shut a hand is: 0 open, 1 shut."""
        h = self.limb(limb).hand
        span = h.shut - h.open
        return float(np.clip(np.mean((self.body.read()[h.joints] - h.open)[span != 0] / span[span != 0]), 0, 1))

    # moving it

    def reach(self, limb, to, point_along=None, close_along=None, turn=None, looks=1):
        """Bring a limb's point to a place, around whatever the cameras see in the way, then look and correct.

        point_along, for a hand, is the direction it should point in, and
        close_along the direction its fingers should close along. With only
        the first, how the hand is turned about it is left open. turn is for
        any limb: how its part should be turned compared with the start.
        """
        limb = self.limb(limb)
        turn = self._aim(limb, point_along, close_along, turn)
        skip = 1.5 * limb.hand.width if limb.name in self.holding else 0.0  # what it carries is not in its way
        return reach(self.body, self.model, limb.link, limb.point, np.asarray(to, float), turn=turn, looks=looks, skip=skip)

    def _aim(self, limb: Limb, point_along, close_along, turn):
        if turn is not None or point_along is None:
            return turn
        h, z = limb.hand, np.asarray(point_along, float)
        if h is None:
            raise ValueError(f"{limb.name} has no hand to point. Leave point_along out")
        if not np.linalg.norm(z) > 1e-9:
            raise ValueError("point_along has no length")
        z = _unit(z)
        if close_along is None:
            return (h.along, z)
        x = np.asarray(close_along, float)
        x = x - (x @ z) * z
        if not np.linalg.norm(x) > 1e-6:
            raise ValueError("close_along is the same direction as point_along. Fingers close across the way a hand points: give one at an angle to it, or leave it out")
        x = _unit(x)
        to, was = np.c_[x, np.cross(z, x), z], np.c_[h.across, np.cross(h.along, h.across), h.along]
        return to @ was.T

    def nudge(self, limb, by=(0, 0, 0), rot=None, hold=None) -> bool:
        """A small straight move from here, for a brain that steers step by step.

        by is metres in the camera frame, rot a small turn as a rotation
        vector in radians. With hold, the part keeps the way it is turned;
        by default a limb with six joints or more does. Nothing is looked at
        and nothing is planned: it stops where something stops it, and says
        whether it got there.
        """
        limb, here = self.limb(limb), self.body.read()
        at, R = self.where(limb, here)
        hold = len(limb.joints) >= 6 if hold is None else hold
        turn = None
        if rot is not None and np.any(rot):
            angle = np.linalg.norm(rot)
            turn = spin(np.asarray(rot, float) / angle, np.zeros(3), angle)[:3, :3] @ R
        elif hold or rot is not None:
            turn = R
        return self._to(limb, at + np.asarray(by, float), turn, loose=rot is None)

    def _to(self, limb: Limb, to, turn, loose=True) -> bool:
        """Straight to a place close by, turned a given way. Says whether it got there."""
        here = self.body.read()
        ticks, miss = self.model.ways(limb.link, limb.point, to, here, tries=1, turn=turn)[0]
        if miss > 5e-4 and turn is not None and limb.hand and loose:
            # it cannot keep the whole of the way it is turned and get there. Keep where the hand points
            # and let it turn about that
            along = turn @ limb.hand.along if not isinstance(turn, tuple) else turn[1]
            ticks, miss = self.model.ways(limb.link, limb.point, to, here, tries=1, turn=(limb.hand.along, along))[0]
        return go(self.body, self.model, ticks, fine=0.02, halt=True) and miss < 2e-3

    def _tops(self, limb: Limb, top, bottom, turn) -> list:
        """Motor positions to be in at one place, from which the limb can go straight to another.

        A straight move is only any use if the joints can follow it all the
        way. So it is worked out from the far end back, for every way the limb
        could be at that end, and the ones that can be backed out of without
        a jump are kept: where each of them starts is a good place to begin.
        """
        m, out = self.model, []
        here = m.home if self.body is None else self.body.read()
        steps = max(2, int(np.ceil(np.linalg.norm(top - bottom) / 0.01)))
        for ticks, miss in m.ways(limb.link, limb.point, bottom, here, tries=12, turn=turn):
            ok = miss < 5e-4
            for s in range(1, steps + 1):
                if not ok:
                    break
                last = ticks
                ticks, miss = m.ways(limb.link, limb.point, bottom + (top - bottom) * s / steps, last, tries=1, turn=turn)[0]
                ok = miss < 5e-4 and np.abs((ticks - last) * m.per_tick).max() < 0.3
            if ok:
                out.append(ticks)
        return out

    def _over(self, limb: Limb, at, down: float, up) -> bool:
        """Get a hand over a place, pointing down, the way it will be able to come straight down from."""
        turn = (limb.hand.along, -up)
        skip = 1.5 * limb.hand.width if limb.name in self.holding else 0.0
        tops = self._tops(limb, at, at - down * up, turn)
        return reach(self.body, self.model, limb.link, limb.point, at, turn=turn, looks=1, skip=skip, poses=tops or None).arrived

    def close(self, limb, shut=1.0) -> dict:
        """Shut a hand, or open it with 0. The fingers stop on whatever is between them.

        Fingers that go by one motor stop together, when the first of them
        touches. The hand then feels for the middle of the thing: a little to
        each side, to where it shuts furthest.
        """
        limb = self.limb(limb)
        had, got = limb.name in self.holding, self._shut(limb, shut)
        if shut > 0 and got < shut - 0.05:
            if not had and len(limb.hand.joints) < len(limb.hand.fingers):
                got = self._settle(limb, shut, got)
            self.holding.setdefault(limb.name, np.zeros(3))
        else:
            self.holding.pop(limb.name, None)
            self.settled.pop(limb.name, None)
        return dict(shut=got, stopped_early=bool(got < shut - 0.05))

    def _shut(self, limb: Limb, shut: float) -> float:
        h, ticks = limb.hand, self.body.read()
        ticks[h.joints] = np.round(h.open + float(np.clip(shut, 0, 1)) * (h.shut - h.open))
        go(self.body, self.model, ticks, fine=0.02)
        # Fingers with motors of their own: the first one to touch need not hold the rest off. Each
        # goes on alone until it is stopped too, and that is how a hand of many joints gets round a thing.
        for _ in range(2):
            went = False
            for own in self._fingers(limb):
                now = self.body.read()
                if np.abs(now[own] - ticks[own]).max() > 1:
                    goal = now.copy()
                    goal[own] = ticks[own]
                    go(self.body, self.model, goal, fine=0.02)
                    went = went or np.abs(self.body.read()[own] - now[own]).max() > 1
            if not went:
                break
        return self.grip(limb)

    def _fingers(self, limb: Limb) -> list:
        """The motors of a hand, finger by finger. Nothing, if the fingers all go by the same ones."""
        h, sets = limb.hand, []
        for finger in h.fingers:
            own = [j for j in self.model.motors(finger) if j in h.joints]  # from the palm out
            for other in [o for o in sets if set(o) & set(own)]:
                own = other + [j for j in own if j not in other]
                sets.remove(other)
            if own:
                sets.append(own)
        return sets if len(sets) > 1 else []

    def _settle(self, limb: Limb, shut: float, best: float, step=0.002) -> float:
        """Get both of two fingers that go together onto the thing between them.

        The one that touched first holds the other off by twice what the hand
        is out of the middle. Nothing says which side that is. So: open enough
        for neither to drag, move the hand a step across, shut again. Shutting
        further is the right way, and it goes on that way until it stops
        getting better. A thing light enough to be pushed is in the middle
        after the first shut, and then neither side is better and nothing moves.
        """
        h = limb.hand
        ease, gain = 2 * (step + 0.002) / max(h.width, 1e-6), 0.5 * step / max(h.width, 1e-6)
        for side in (1.0, -1.0):
            went = False
            for _ in range(6):
                here, R = self.where(limb)
                self._shut(limb, max(0.0, best - ease))
                ok = self._to(limb, here + side * step * (R @ h.across), R)
                now = self._shut(limb, shut)
                if ok and now > best + gain:
                    best, went = now, True
                    continue
                self._shut(limb, max(0.0, best - ease))  # no better there: back to where it was
                self._to(limb, here, R)
                best = max(best, self._shut(limb, shut))
                break
            if went:
                self.settled[limb.name] = True
                break
        return best

    def take(self, limb, at, wide=0.0, up=(0, 0, 1), clear=0.08, deep=0.015) -> bool:
        """Close a hand on the thing whose top is at a place: over it, straight down, shut, back up.

        wide is how wide the thing is there, up which way is up in the camera
        frame. Says whether the hand stopped on something before it was shut,
        which is all it can know.
        """
        limb, at, up = self.limb(limb), np.asarray(at, float), _unit(up)
        hand = limb.hand
        self.close(limb, 0)
        if not self._over(limb, at + clear * up, clear + deep, up):
            return False
        if len(hand.fingers) == 1:
            # One jaw moves and the other is part of the hand, and where they meet is on that one.
            # Come down with it beside the thing, then move over until it touches.
            side = self.where(limb)[1] @ hand.across  # from the jaw that moves to the one that does not
            side = _unit(side - (side @ up) * up)
            self._lower(limb, -(wide / 2 + ASIDE), side)
            self._lower(limb, clear + deep, up)
            for _ in range(3):
                before = self.where(limb)[0]
                self._lower(limb, wide + 0.03, side, step=0.002)
                if np.linalg.norm(self.where(limb)[0] - before) > 0.003:
                    break
                self._lower(limb, -0.004, up)  # it cannot move over at all: the hand is resting on the thing. Up a little, and again
        else:
            self._lower(limb, clear + deep, up)
        held = self.close(limb, 1)["stopped_early"]
        if held:  # where the thing sits in the hand, as the hand would say it: needed again to put it down in the right place
            here, R = self.where(limb)
            off = at - here
            if self.settled.get(limb.name):  # it felt for the middle of the thing, and that is better than what was seen of it
                off -= (off @ (R @ hand.across)) * (R @ hand.across)
            self.holding[limb.name] = R.T @ (off - (off @ up) * up)
        self._lower(limb, -clear, up)
        return held

    def put(self, limb, at, up=(0, 0, 1), clear=0.08) -> bool:
        """Set down what a hand holds: over the place, down until something stops it, open, back up."""
        limb, at, up = self.limb(limb), np.asarray(at, float), _unit(up)
        if not self._over(limb, at + clear * up, clear, up):
            return False
        here, R = self.where(limb)
        off = R @ self.holding.get(limb.name, np.zeros(3))
        off -= (off @ up) * up
        if np.linalg.norm(off) > 1e-3:  # it is the thing that goes over the place, not the hand
            self._to(limb, here - off, R)
        self._lower(limb, 1.5 * clear, up, step=0.004)
        self.close(limb, 0)
        self._lower(limb, -clear, up)
        return True

    def _lower(self, limb: Limb, by: float, up, step=0.01) -> None:
        """Straight down by so much, or up with less than nothing, in small moves, until something stops it."""
        start, R = self.where(limb)
        stops = [min(k * step, abs(by)) for k in range(1, int(np.ceil(abs(by) / step)) + 1)]
        if by < 0:
            # Coming away from something it rests on, the first moves are the ones that matter: a joint
            # that swings the hand a hair down before up is stopped by what is under it. Start small,
            # and if one stop cannot be had, the next one up may be.
            stops = [s for s in (0.002, 0.005) if s < stops[0]] + stops
        missed, got = 0, 0.0
        for far in stops:
            # each stop is counted from where it began, so being a little off at one is not carried into the next
            if self._to(limb, start - np.sign(by) * far * up, R):
                missed, got = 0, far
            elif by > 0:
                # stopped by something: it is somewhere in this last step. Half of it, then half again
                for share in (0.5, 0.25):
                    if self._to(limb, start - (got + share * (far - got)) * up, R):
                        got += share * (far - got)
                break
            elif (missed := missed + 1) >= 3:
                break

    def move(self, joints) -> bool:
        """Send joints to values in radians or metres: all of them as a list, or some as {id: value}."""
        ticks = self.body.read()
        if isinstance(joints, dict):
            for j, value in joints.items():
                motor = int(self.model.drive[int(j)])
                ticks[motor] = self.model.home[motor] + value / self.model.per_tick[int(j)]
        else:
            known = self.model.known & (self.model.drive == np.arange(len(self.model.drive)))  # the ones with a motor of their own
            ticks[known] = (self.model.home + np.asarray(joints, float) / np.where(known, self.model.per_tick, 1))[known]
        return go(self.body, self.model, np.round(ticks))

    def home(self) -> bool:
        """Back to the pose it was switched on in."""
        return go(self.body, self.model, self.model.home)

    # what is around it

    def look(self) -> list:
        """What the cameras see that is not the robot, as separate things: what stands free first, the biggest first."""
        m, cloud = self.model, self.body.see()
        if len(cloud) < 20:
            return []
        own = cKDTree(m.shape(self.body.read()))
        away = own.query(cloud)[0]
        far = away > 4 * m.grain
        other, away = cloud[far], away[far]
        if len(other) < 6:
            return []
        tree = cKDTree(other)
        thick = tree.query_ball_point(other, 2 * m.grain, return_length=True) >= 6  # a stray point is noise, not a thing
        other, away = other[thick], away[thick]
        if not len(other):
            return []
        tree = cKDTree(other)
        count, blob = connected_components(tree.sparse_distance_matrix(tree, 3 * m.grain), directed=False)
        out = []
        for k in range(count):
            pts = other[blob == k]
            if len(pts) >= 12:
                # With no gap between it and the robot it is in a hand, or leaning on the robot, or it is the robot:
                # a side of it that faced away from every camera in the start pose is not in the model.
                # A few points of the model are filed under the wrong part and turn up where the robot is not:
                # it takes a patch of the robot's surface to touch, not one of those.
                close = pts[away[blob == k] < 5.5 * m.grain]
                touches = bool(len(close) and (own.query_ball_point(close, 5.5 * m.grain, return_length=True) >= 6).any())
                high = pts[pts[:, 2] > pts[:, 2].max() - 3 * m.grain]  # with z up, the top of it: where a hand from above would go
                peak = np.r_[(high[:, :2].min(0) + high[:, :2].max(0)) / 2, _level(high)]
                wide = float(np.ptp(high[:, :2], 0).max())
                flat = bool(wide > 0.7 * np.ptp(pts[:, :2], 0).max())  # the top is about as wide as the whole of it: nothing smaller stands there
                fits = [x.name for x in self.limbs if x.hand and wide < x.hand.width]  # the hands that open wide enough to close on that top
                tall = None
                if not flat:  # how far the narrow part stands up from what it stands on: going down, where it gets wider
                    for z in np.arange(peak[2] - 2 * m.grain, pts[:, 2].min(), -m.grain):
                        level = pts[np.abs(pts[:, 2] - z) < m.grain]
                        if len(level) >= 6 and np.ptp(level[:, :2], 0).max() > 1.5 * wide + 2 * m.grain:
                            # what it stands on begins here: the top of that, taken the way its own top was
                            under = pts[(pts[:, 2] < z + m.grain) & (np.abs(pts[:, :2] - peak[:2]).max(1) > wide / 2 + m.grain)]
                            if len(under) >= 6:
                                tall = float(peak[2] - _level(under[under[:, 2] > under[:, 2].max() - 3 * m.grain]))
                            break
                out.append(dict(centre=_round((pts.min(0) + pts.max(0)) / 2), size=_round(np.ptp(pts, 0)), top=_round(peak), top_wide=_round(wide), top_flat=flat, **({} if tall is None else {"top_tall": _round(tall)}), fits=fits, touches_robot=touches, points=len(pts)))
        return sorted(out, key=lambda t: (t["touches_robot"], -t["points"]))  # what stands free first


def _level(high) -> float:
    """How high the top of some points is. Not the highest of them: that one is the noisiest, and it is always too high."""
    return float(np.percentile(high[:, 2], 90))


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _round(x, digits=4):
    return np.round(np.asarray(x, float), digits).tolist()


__all__ = ["Limb", "Robot", "_rotvec"]
