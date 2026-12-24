"""The skeleton turned into something to plan with.

Given where every motor is, the model says where any point of the robot is.
Run the other way, it says where the motors have to go to put a point
somewhere. Everything is kept as discovery saw it in the start pose: the joint
axes as they lay then, the surface as it looked then. Motor positions go in
and come out in the robot's own raw ticks.
"""
import json

import numpy as np
from scipy.spatial import cKDTree

from .geometry import apply, slide, turn

_KEPT = ("known", "hinge", "axis", "point", "per_tick", "lo", "hi", "parent", "home", "cloud", "link", "firm", "fine", "grain", "drive")


class Model:
    eye = None  # for a robot learned through a camera it carries (aboard.py): the link it sits on, where, and the room it saw

    def __init__(self, skeleton):
        n = len(skeleton.joints)
        self.known = np.array([j.seen for j in skeleton.joints])
        self.hinge = np.array([j.seen and j.kind == "hinge" for j in skeleton.joints])
        self.axis, self.point = np.zeros((n, 3)), np.zeros((n, 3))
        self.per_tick, self.lo, self.hi = np.zeros(n), np.zeros(n), np.zeros(n)
        self.parent = np.full(n, -1)
        # A motor can move more than one part. The further ones are joints like any other, numbered
        # after the motors, and drive says which motor each joint goes by. Their own places in a
        # list of motor positions are never read: they are where their motor is.
        self.drive = np.array([j.motor if getattr(j, "drive", None) is None else j.drive for j in skeleton.joints])
        for j in skeleton.joints:
            if j.seen:
                self.axis[j.motor], self.point[j.motor], self.per_tick[j.motor] = j.axis, j.point, j.per_tick
                self.lo[j.motor], self.hi[j.motor] = sorted((j.lo, j.hi))
                self.parent[j.motor] = -1 if j.parent is None else j.parent
        self.home = np.asarray(skeleton.home, float)
        self.grain = float(skeleton.grain)
        self.clock = getattr(skeleton, "clock", None)  # what learning it cost
        cloud, link = skeleton.cloud, skeleton.links()  # link: the motor of the last joint carrying each point, -1 for the base
        fine = np.full(len(cloud), self.grain)  # how sharp the look was that each point comes from
        # Small parts were measured in a closer look. Wherever one was taken it replaces
        # the coarser picture, the closest look last.
        views = {id(j.eyes): j.eyes for j in skeleton.joints if j.seen and j.eyes.focus and np.isfinite(j.eyes.grain)}
        for view in sorted(views.values(), key=lambda v: -v.focus[1]):
            centre, radius = view.focus[0], 0.98 * view.focus[1]
            pts = view.cloud[np.linalg.norm(view.cloud - centre, axis=1) < radius]
            if len(pts) > 8000:
                pts = pts[np.random.default_rng(0).choice(len(pts), 8000, replace=False)]
            keep = np.linalg.norm(cloud - centre, axis=1) >= radius
            keep |= cKDTree(pts).query(cloud)[0] > 2 * self.grain  # what the closer look did not show again stays as it was
            cloud = np.concatenate([cloud[keep], pts])
            link = np.concatenate([link[keep], skeleton.links(pts)])
            fine = np.concatenate([fine[keep], np.full(len(pts), view.grain)])
        self.cloud, self.link, self.fine = cloud.astype(np.float32), link.astype(np.int16), fine.astype(np.float32)
        # Close to a joint's axis a point barely moves when the joint does, and whether the
        # joint carries it is a guess. So is a point that ends up where there was surface
        # before: a face sliding along itself looks the same as a neighbour's face that the
        # part moved over and hid. Further out, moving into what was empty, there is no doubt.
        self.firm = np.zeros(len(cloud), bool)
        for j in skeleton.joints:
            mine = link == j.motor
            if j.seen and mine.any():
                there = apply(j.T, cloud[mine])
                far = np.linalg.norm(there - cloud[mine], axis=1) > 3 * j.eyes.near
                self.firm[mine] = far & (cKDTree(j.eyes.cloud).query(there)[0] > j.eyes.near)
        self._sort()

    def _sort(self):
        depth = lambda j: 0 if self.parent[j] < 0 else 1 + depth(self.parent[j])
        self._order = sorted(np.flatnonzero(self.known), key=depth)  # parents before what rides on them

    def save(self, path):
        cost = {"clock": json.dumps(self.clock)} if self.clock else {}
        eye = {f"eye_{k}": v for k, v in (self.eye or {}).items()}
        np.savez_compressed(path, **{k: getattr(self, k) for k in _KEPT}, **cost, **eye)

    @classmethod
    def load(cls, path):
        self, data = cls.__new__(cls), np.load(path)
        for k in _KEPT:
            setattr(self, k, data[k] if k in data else np.arange(len(data["home"])))  # only drive can be missing, from before a motor could move two parts
        self.grain = float(self.grain)
        self.clock = json.loads(str(data["clock"])) if "clock" in data else None
        self.eye = {k[4:]: data[k] for k in data.files if k.startswith("eye_")} or None
        self._sort()
        return self

    def chain(self, link: int) -> list:
        """The motors between the base and a link, base first."""
        out = []
        while link >= 0:
            out.append(int(link))
            link = self.parent[link]
        return out[::-1]

    def motors(self, link: int) -> list:
        """The motors that move a link, base first, each once."""
        return list(dict.fromkeys(int(self.drive[j]) for j in self.chain(link)))

    def _lead(self, motors) -> list:
        """For each motor, the joint whose numbers stand for it: its own, or the first part it moves that was measured.

        A motor can pull on several parts, and the first of them may be one
        that could not be measured while a later one could. Then that one says
        what a tick of the motor is worth and how far it goes.
        """
        out = []
        for d in motors:
            if self.per_tick[d] == 0:
                d = next((int(j) for j in np.flatnonzero(self.drive == d) if self.per_tick[j] != 0), d)
            out.append(int(d))
        return out

    def wire(self, body):
        """A robot as the model counts it: a place for every joint, where the robot has one for every motor."""
        return body if body is None or body.motors == len(self.drive) else _Wired(body, self.drive)

    def rides(self, link: int) -> list:
        """A link and everything that rides on it."""
        return [int(j) for j in self._order if link in self.chain(j)]

    def _motion(self, j, amount):
        return turn(self.axis[j], self.point[j], amount) if self.hinge[j] else slide(self.axis[j], amount)

    def frames(self, ticks) -> dict:
        """How each link has moved from the start pose, for these motor positions."""
        amount, out = (np.asarray(ticks, float) - self.home)[self.drive] * self.per_tick, {-1: np.eye(4)}
        for j in self._order:
            out[int(j)] = out[int(self.parent[j])] @ self._motion(j, amount[j])
        return out

    def where(self, link: int, points, ticks) -> np.ndarray:
        """Where points that ride on a link are now. Points are given as they lay in the start pose."""
        return apply(self.frames(ticks)[int(link)], np.asarray(points, float))

    def shape(self, ticks, pick=None) -> np.ndarray:
        """The surface of the robot with the motors here. pick takes some of the points only."""
        pick = np.arange(len(self.cloud)) if pick is None else pick
        frames, out = self.frames(ticks), np.empty((len(pick), 3))
        for link in np.unique(self.link[pick]):
            mine = self.link[pick] == link
            out[mine] = apply(frames[int(link)], self.cloud[pick][mine].astype(float))
        return out

    def gaps(self, link: int, start, count=3000):
        """How close a limb would come to the rest of the robot on its way somewhere.

        Returns a function: give it motor positions and it says how small the
        gap gets, in metres, between parts that move against each other when
        the joints up to this link turn. Parts that lie against each other
        already, as neighbours across a joint do, are not counted.
        """
        chain = set(self.chain(link))
        pick = np.arange(len(self.cloud))
        if len(pick) > count:
            pick = np.random.default_rng(0).choice(pick, count, replace=False)
        # two points can only run into each other if some joint of the chain moves one and not the other
        rides = {int(j): len(chain & set(self.chain(j))) for j in self._order} | {-1: 0}
        level = np.array([rides[int(k)] for k in self.link[pick]])

        def apart(pts):
            dist, idx = cKDTree(pts).query(pts, k=min(16, len(pts)))
            dist[level[idx] == level[:, None]] = np.inf
            return dist.min(1)

        loose = apart(self.shape(start, pick)) > 6 * self.grain
        return lambda ticks: float(apart(self.shape(ticks, pick))[loose].min()) if loose.any() else np.inf

    def tips(self) -> list:
        """The far end of every limb: (link, point) for each joint nothing else rides on.

        Where two parts meet, a point within a camera's noise of both could
        belong to either. The end of a limb is picked away from such seams,
        among points whose neighbours all ride on the same joint.
        """
        base = self.cloud[self.link < 0]
        middle = np.median(base if len(base) else self.cloud, 0)
        everything, out = cKDTree(self.cloud), []
        for j in self._order:
            if (self.parent == j).any():
                continue
            mine = self.link == j
            mine = np.flatnonzero(mine & self.firm if (mine & self.firm).sum() >= 20 else mine)
            pts = self.cloud[mine].astype(float)
            if len(pts) < 20 or (self.eye and j == self.eye["link"] and not self.firm[mine].any()):
                continue  # nothing of it was seen. Where only the camera sits there, that is a limb of its own, see robot.py
            around = everything.query_ball_point(pts, 3 * self.fine[mine])
            alone = np.array([len(a) >= 8 and (self.link[a] == j).all() for a in around])
            pts = pts[alone] if alone.any() else pts
            out.append((int(j), pts[np.argmax(np.linalg.norm(pts - middle, axis=1))]))
        return out

    # the other way round: where do the motors have to be

    def _tip(self, chain, amount, point):
        """A point at the end of a chain: where it is, how the part is turned, and how both change with each joint."""
        chain, gear = chain if isinstance(chain, tuple) else (chain, None)
        if gear is not None:  # some joints go by the same motor: amount is per motor, and each joint takes its share
            amount = gear @ amount
        T, cols = np.eye(4), []
        for j, a in zip(chain, amount, strict=True):
            cols.append((T[:3, :3] @ self.axis[j], apply(T, self.point[j])))
            T = T @ self._motion(j, a)
        x = apply(T, point)
        J = np.array([np.cross(w, x - o) if self.hinge[j] else w for j, (w, o) in zip(chain, cols, strict=True)]).T
        W = np.array([w if self.hinge[j] else np.zeros(3) for j, (w, _) in zip(chain, cols, strict=True)]).T
        return (x, J, T[:3, :3], W) if gear is None else (x, J @ gear, T[:3, :3], W @ gear)

    def _miss(self, chain, amount, point, target, turn, arm):
        """What is left to go, as one vector, and how it changes with each joint.

        The first three numbers are the point's distance from the target. If
        a turn is asked for, three more say how far the part is from being
        turned that way, counted as the distance it leaves the rim of the
        part out of place, so both are in metres.
        """
        x, J, R, W = self._tip(chain, amount, point)
        if turn is None:
            return target - x, J
        return np.concatenate([target - x, arm * lean(turn, R)]), np.vstack([J, arm * W])

    def _descend(self, chain, point, target, amount, lo, hi, turn=None, arm=0.0):
        """Damped least squares inside the joint limits."""
        amount = amount.copy()
        for _ in range(300):
            miss, J = self._miss(chain, amount, point, target, turn, arm)
            if np.linalg.norm(miss) < 1e-7:
                break
            pull = J.T @ miss
            free = ~(((amount <= lo) & (pull < 0)) | ((amount >= hi) & (pull > 0)))  # a joint at its stop cannot help
            if not free.any():
                break
            Jf = J[:, free]
            A = Jf @ Jf.T
            step = Jf.T @ np.linalg.solve(A + (1e-4 * np.trace(A) / len(A) + 1e-14) * np.eye(len(A)), miss)
            step *= min(1.0, 0.5 / max(np.abs(step).max(), 1e-12))
            if np.abs(step).max() < 1e-9:
                break
            amount[free] = np.clip(amount[free] + step, lo[free], hi[free])
        return amount

    def arm(self, link: int, point) -> float:
        """How far the rest of a part is from a point on it: what a turn of the part is worth in metres."""
        mine = self.cloud[self.link == link].astype(float)
        return float(np.median(np.linalg.norm(mine - point, axis=1))) if len(mine) else 0.0

    def ways(self, link: int, point, target, start=None, tries=16, seed=0, turn=None) -> list:
        """Motor positions that put a point of a link on a target, best first.

        turn, if given, is how the part should be turned compared with the
        start pose, as a rotation matrix in the frame the cameras report in.
        A pair of directions instead asks for less: the first, which the part
        had in the start pose, is to point along the second, and how the part
        is turned about it is left open.
        Each entry is (ticks, miss): whole ticks for every motor, and how far
        the model expects the part to end up from where it was asked to be.
        Motors outside the chain stay where start has them. Among the ways
        that get there, the one that moves the joints least comes first.
        """
        start = self.home.copy() if start is None else np.asarray(start, float).copy()
        links = self.chain(link)
        chain = self.motors(link)  # what there is to solve for: one number a motor
        lead = self._lead(chain)
        gear = links
        if chain != links:
            share = np.zeros((len(links), len(chain)))
            for i, j in enumerate(links):
                k = chain.index(int(self.drive[j]))
                share[i, k] = self.per_tick[j] / (self.per_tick[lead[k]] or 1.0)
            gear = (links, share)
        point, target = np.asarray(point, float), np.asarray(target, float)
        if turn is not None:
            turn = tuple(np.asarray(t, float) for t in turn) if isinstance(turn, tuple) else np.asarray(turn, float)
        aim = (target, None, 0.0) if turn is None else (target, turn, self.arm(link, point))
        unit = np.where(self.per_tick[lead] == 0, 1.0, self.per_tick[lead])  # a motor nothing was measured on has no travel, and stays
        lo, hi = np.ceil(self.lo[lead]) * unit, np.floor(self.hi[lead]) * unit
        begin = np.clip((start[chain] - self.home[chain]) * unit, lo, hi)
        rng, found = np.random.default_rng(seed), []
        for k in range(tries):
            amount = self._descend(gear, point, aim[0], begin if k == 0 else rng.uniform(lo, hi), lo, hi, *aim[1:])
            ticks = np.clip(np.round(amount / unit), np.ceil(self.lo[lead]), np.floor(self.hi[lead]))
            ticks, miss = self._whole(gear, chain, point, aim, ticks)
            if not (np.isfinite(ticks).all() and np.isfinite(miss)):
                continue
            travel = float((np.abs(ticks * unit - begin) / np.maximum(hi - lo, 1e-9)).sum())
            if not any(np.abs((ticks - other) * unit).max() < 0.05 for other, _, _ in found):
                found.append((ticks, miss, travel))
        if not found:  # nothing the solver gave can be sent to a motor: staying put is the one way left, and it says how far off that is
            return [(start, float(np.linalg.norm(self.where(link, point, start) - target)))]
        close = 1.5 * min(miss for _, miss, _ in found) + 1e-5
        found.sort(key=lambda f: (f[1] > close, f[2] if f[1] <= close else f[1]))
        out = []
        for ticks, miss, _ in found:
            full = start.copy()
            full[chain] = self.home[chain] + ticks
            out.append((full, miss))
        return out

    def _whole(self, gear, chain, point, aim, ticks):
        """Motors take whole ticks. Nudge each one a tick either way while that brings the part closer."""
        lead = self._lead(chain)
        unit = np.where(self.per_tick[lead] == 0, 1.0, self.per_tick[lead])
        lo, hi = np.ceil(self.lo[lead]), np.floor(self.hi[lead])
        miss = lambda t: float(np.linalg.norm(self._miss(gear, t * unit, point, *aim)[0]))
        best = miss(ticks)
        for _ in range(4):
            better = False
            for i in range(len(chain)):
                for d in (-1, 1):
                    trial = ticks.copy()
                    trial[i] = np.clip(trial[i] + d, lo[i], hi[i])
                    m = miss(trial)
                    if m < best - 1e-9:
                        ticks, best, better = trial, m, True
            if not better:
                break
        return ticks, best

    def solve(self, link: int, point, target, start=None, turn=None):
        """The best of ways(): motor ticks, and the miss the model expects."""
        return self.ways(link, point, target, start, turn=turn)[0]


class _Wired:
    """A robot with a place for every joint of the model.

    Where one motor moves two parts the model has two joints. Both read what
    the motor reads. Only the motor's own place says where it goes.
    """

    def __init__(self, body, drive):
        self.body, self.drive, self.motors = body, np.asarray(drive), len(drive)

    def read(self) -> np.ndarray:
        return np.asarray(self.body.read(), float)[self.drive]

    def command(self, ticks) -> None:
        self.body.command(np.asarray(ticks, float)[: self.body.motors])

    def see(self, *where) -> np.ndarray:
        return self.body.see(*where)

    def __getattr__(self, name):
        got = getattr(self.body, name)
        if name in ("put", "fits"):  # what a simulated body takes motor positions for, besides command
            return lambda ticks: got(np.asarray(ticks, float)[: self.body.motors])
        return got


def lean(turn, R: np.ndarray) -> np.ndarray:
    """How far a part turned by R is from the way it was asked to be, as one rotation vector."""
    if not isinstance(turn, tuple):
        return _rotvec(turn @ R.T)
    have, want = R @ turn[0], turn[1]
    w = np.cross(have, want)
    size = np.linalg.norm(w)
    if size < 1e-9:  # along it already, or dead against it: then any turn across it will do
        if have @ want > 0:
            return np.zeros(3)
        w = np.cross(have, np.eye(3)[int(np.argmin(np.abs(have)))])
        return w / np.linalg.norm(w) * np.pi
    return w / size * np.arctan2(size, have @ want)


def _rotvec(R: np.ndarray) -> np.ndarray:
    """A rotation as one vector: its axis, scaled by the angle in radians."""
    angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-9:
        return w / 2
    if np.pi - angle < 1e-6:  # half a turn: the axis is in the diagonal
        axis = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        k = int(np.argmax(axis))
        axis = np.sign(R[k] + R[:, k] + 1e-300) * axis
        axis[k] = abs(axis[k])
        return axis / np.linalg.norm(axis) * angle
    return w / (2 * np.sin(angle)) * angle
