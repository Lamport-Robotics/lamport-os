"""One depth camera that the robot carries, on its hand or for a head.

When a motor moves the part the camera sits on, the robot sees everything
but itself go the other way. How the room went says how the camera went, and
that is the joint: the line it turns about and what a tick is worth. No
camera has to stand and look at the robot, and a round wrist that nobody
could see turning from outside turns the whole picture.

The room is kept as it is learned, in a frame that stays put, and it grows
with every look. After that the same room says where the camera really is
at the end of a move.

What it takes is a room worth looking at. One bare wall is the same
wherever the camera is along it, and learning says so and stops.
"""
import graphlib

import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.spatial import cKDTree

from .cameras import _flat, _left, _scatter
from .discover import Joint, _Counted, _Eyes
from .geometry import align, apply, inverse, normals, screw, slide, turn
from .model import Model

ANGLE = 0.35  # radians: a joint turned this far is measured well, and the camera still sees most of what it saw
KEEP = 20000  # points kept of one look
LANDED = 0.75  # share of a look that has to lie on the room before it is believed to have been placed
FIRM = 0.01  # share of a look that has to stand against its being slid the easiest way
VIEW = 0.03  # and what that share should be where learning starts from
BALL = 0.015  # metres: the camera cannot see itself, and is taken to be a ball this big


class Aboard:
    """A body whose eyes ride on it: motors with read() and command(), and look() giving (n, 3) metres in the camera's own frame."""

    still = True

    def __init__(self, motors, look):
        self._motors, self._look = motors, look
        self.read, self.command, self.slack = motors.read, motors.command, getattr(motors, "slack", 0)
        self.model = self.room = None

    @property
    def motors(self) -> int:
        return self._motors.motors

    # living with it, once it has been learned

    def knows(self, model: Model) -> None:
        """Take a model that was learned through this camera, and the room it was learned in."""
        if model.eye is None:
            raise ValueError("this robot was not learned through a camera it carries, so nothing says where on it the camera sits")
        e = model.eye
        self.model, self.room = model, Room(e["near"], float(e["cell"]))
        self.room.points, self.room.sure = e["room"].astype(float), e["sure"].astype(float)
        rides = np.flatnonzero(np.isin(model.link, model.rides(int(e["link"]))))
        self._mine = rides[model.firm[rides]]  # the hand, where one is in the picture. The ball that stands for the camera is not

    def _thinks(self, ticks) -> np.ndarray:
        """The camera's frame in the room's, going by the motors."""
        return self.model.frames(ticks)[int(self.model.eye["link"])] @ self.model.eye["at"]

    def _where(self):
        """One look: the room in it, the robot in it, where the motors say the camera is, and where the room says it is. The last is None if the room cannot say."""
        ticks = np.asarray(self.read(), float)[self.model.drive]
        pts, thought = _few(self._look()), self._thinks(ticks)
        hand = apply(inverse(thought), self.model.shape(ticks, self._mine)) if len(self._mine) else self._mine
        mine = _on(pts, hand, self.room.near)
        T, landed, firm = self.room.lay(pts[~mine], thought, 6 * self.room.cell)
        # The joints put the camera within a few millimetres. A room that says it is somewhere else altogether has been taken for another part of itself
        near = np.linalg.norm(T[:3, 3] - thought[:3, 3]) < 3 * self.room.cell
        return pts[~mine], pts[mine], thought, T if landed > LANDED and firm and near else None

    def see(self, centre=None, radius=None) -> np.ndarray:
        """The room as far as it is known, with what the camera sees now put in and what is no longer there taken out.

        What stands behind the camera is remembered from when it was last
        looked at. What the robot stands on is left out. Before the robot is
        learned there is no such frame, and this is the camera's own picture.
        """
        if self.model is None:
            cloud = np.asarray(self._look(), float)
            return cloud if centre is None else cloud[np.linalg.norm(cloud - centre, axis=1) <= radius]
        out, hand, thought, real = self._where()
        if real is not None:
            self.room.add(out, real)
        elif len(out) and self.room.covers(thought, _rays(out)) < 0.3:
            self.room.add(out, thought)  # a side of the room it has not seen yet: there the joints are all there is to go by
        cloud = np.vstack([self.room.points, apply(thought if real is None else real, hand)])
        floor = float(self.model.eye["floor"])
        if np.isfinite(floor):
            cloud = cloud[cloud[:, 2] > floor]
        return cloud if centre is None else cloud[np.linalg.norm(cloud - centre, axis=1) <= radius]

    def astray(self, link: int):
        """How far what rides with the camera is from where the motors say it is, as a rigid motion. None if it cannot be told."""
        if int(self.model.eye["link"]) not in self.model.chain(link):
            return None
        _, _, thought, real = self._where()
        if real is None:
            return None
        # One look is itself a few millimetres out, and by less than that the joints are the better guide
        small = np.linalg.norm(real[:3, 3] - thought[:3, 3]) < 0.25 * self.room.cell
        return np.eye(4) if small else real @ inverse(thought)

    # learning it

    def learn(self, say=None) -> Model:
        """Work out the joints between the base and the camera.

        The rest of the motors are left out and named. A finger that opens
        in front of the camera is seen from one side only and often runs out
        of the picture, and what was made of that was wrong when it was tried.
        """
        say = say or (lambda *_: None)
        self._body = body = _Counted(_Through(self._motors, self._look))
        self._eyes = eyes = _Eyes(body)  # for its care in getting back to where it began
        begun = np.asarray(eyes.home, float).copy()
        self._look_about(say)
        home = [_few(body.see()) for _ in range(2)]
        if min(len(h) for h in home) < 500:
            raise RuntimeError("the camera sees next to nothing from here. It has to have something in front of it, further off than the nearest it can read")
        near, loose = _nearness(*home), _scatter(*home)
        cell = 2 * float(near(np.median(np.linalg.norm(home[0], axis=1))))
        self.room, self.own = Room(near, cell, loose), np.zeros((0, 3))
        self.room.add(home[0], np.eye(4))
        self.room.add(home[1], np.eye(4))
        if self.room.holds(home[1], np.eye(4)) < FIRM:
            raise RuntimeError("wherever the camera looked it saw one flat or even thing, and where it is along that cannot be told. Put some things around the robot")
        n = body.motors
        self._shots, joints, others = [(np.zeros(n), home[0], np.eye(4))], {}, []
        looks = {}
        for motor in range(n):
            j = Joint(motor)
            others.append(j)
            looks[motor] = []
            for name, far in (("hi", 1e7), ("lo", -1e7)):
                setattr(j, name, float(eyes.go({motor: far})[motor]))
                eyes.go({motor: np.round(0.3 * getattr(j, name))})  # not at the end itself: a wrist can go right round, and then everything looks as it did
                looks[motor].append(_few(body.see()))
            eyes.go({})
        self.own = self._same(home[0], [look for pair in looks.values() for look in pair])
        if len(self.own):  # what the camera has in front of it wherever it goes is not the room, and is nearer than any of it
            self.room = Room(near, cell, loose)
            for one in home:
                self.room.add(self._bare(one), np.eye(4))
        for j in list(others):
            stays = min(float((self.room.tree.query(self._bare(e))[0] < cell).mean()) if len(e) > 200 else 0.0 for e in looks[j.motor])
            if stays < 0.9 and self._watch(j):
                joints[j.motor] = j
                others.remove(j)
                say(f"motor {j.motor}: {j.kind}, it moves the camera. Moved it {abs(j.step * j.per_tick):.3f}")
            elif any(len(_left(home[0], e, loose)) > 200 for e in looks[j.motor]):
                j.why = "in front of the camera"
        if not joints:
            raise RuntimeError("no motor moves this camera. If it stands beside the robot, it is one for lamportos.cameras.Rig")
        order = self._chain(joints, say)
        self._settle(joints, order)
        off = self._roam(joints, order)
        self._settle(joints, order)
        self._settle(joints, order)
        fits = float(np.mean([self._agrees(_pose(joints, order, got), T, pts) for got, pts, T in self._shots[1:]]))
        if len(off) < 4 or np.median(off) > self.room.cell or fits < 0.8:
            raise RuntimeError(
                f"the joints it made out do not put the camera where the room says it is: {len(off)} poses could be tried, and {fits:.0%} of all looks agree. "
                "Nothing is kept. Is anything in the room moving? Give the camera more to see, and nothing right in front of it"
            )
        if len(off):
            say(f"in {len(off)} poses it had not been in, the camera was {np.median(off) * 1e3:.1f} mm from where the joints put it, {np.max(off) * 1e3:.1f} at most")
        for up, j in zip([None] + order, order, strict=False):
            joints[j].parent = up
        self._tour(joints, order)
        model = self._model(joints, order, others, say)
        clock = body.clock([joints.get(m, Joint(m)) for m in range(n)])
        say(f"{clock['looks']} looks and {clock['moves']} moves: about {clock['minutes']:.0f} minutes on a robot that turns {clock['turn']:g} rad/s and takes {clock['look']:g} s a look")
        model.clock = clock
        _start_from(model, begun[model.drive])
        eyes.home = begun
        eyes.go({})
        self.knows(model)
        return model

    def _look_about(self, say) -> None:
        """If the camera starts out looking at next to nothing, or at a bare floor, find a pose with more to see and learn from there."""
        eyes, begun = self._eyes, self._eyes.home.copy()

        def worth() -> float:
            pts = _few(self._body.see())
            if len(pts) < 2000:
                return 0.0
            near = _Near([0.004, 0.002])
            room = Room(near, 2 * float(near(np.median(np.linalg.norm(pts, axis=1)))))
            room.add(pts, np.eye(4))
            return room.holds(pts, np.eye(4)) * min(1.0, len(pts) / 10000)

        best, here = worth(), begun.copy()
        for _ in range(2):  # one motor away from where it started, and if that is not enough one more
            if best >= VIEW:
                break
            found, eyes.home = None, here
            for motor in range(self._body.motors):
                ends = [eyes.go({motor: far})[motor] for far in (1e7, -1e7)]
                for part in (0.25, 0.5):
                    for end in ends:
                        got = eyes.go({motor: np.round(part * end)})
                        view = worth()
                        if view > 1.2 * best:
                            best, found = view, here + got
                eyes.go({})
            if found is None:
                break
            here = found
        eyes.home = eyes.out = here
        eyes.go({})
        if not np.array_equal(here, begun):
            say(f"the camera had too little to go by where it started. Learning from a pose where it sees more, with motors {np.flatnonzero(np.abs(here - begun) > 2).tolist()} moved")

    def _watch(self, j: Joint) -> bool:
        """Turn one motor further and further, both ways, and follow the room. True if the camera went with it."""
        eyes, best = self._eyes, None
        for sign in (1, -1):
            step, last = 2.0, None
            for _ in range(24):
                got = eyes.go({j.motor: sign * step})[j.motor]
                if abs(got) < 1 and step <= 2 * eyes.slack:
                    step *= 2
                    continue
                if abs(got) < 1 or (last and abs(got) <= abs(last[0])):
                    break
                pts = _few(self._body.see())
                guess = _share_of(last[1], got / last[0]) if last else np.eye(4)
                bare = self._bare(pts)
                T, landed, firm = self.room.lay(bare, guess, 6 * self.room.cell)
                if landed < LANDED or not firm:
                    break
                went = float(np.median(np.linalg.norm(apply(T, pts) - pts, axis=1)))
                if went > self.room.cell:
                    last = (got, T)
                    self._shots.append((self._offset({j.motor: got}), pts, T))
                    self.room.add(bare, T)
                    if screw(T)[0] > ANGLE or went > 0.25 * np.median(np.linalg.norm(pts, axis=1)):
                        break
                    # no further next time than the camera can be followed
                    step = abs(got) * min(2.0, 1.2 * ANGLE / max(screw(T)[0], 1e-6))
                else:
                    step *= 2
            eyes.go({})
            if last and (best is None or abs(last[0]) > abs(best[0])):
                best = last
        if best is None:
            return False
        got, T = best
        angle, axis, point, _ = screw(T)
        travel = float(np.linalg.norm(T[:3, 3]))
        if angle < 0.01 and travel > angle * 2:
            j.kind, j.axis, j.point, j.per_tick = "slider", T[:3, 3] / travel * np.sign(got), np.zeros(3), travel / abs(got)
        else:
            j.kind, j.axis, j.point, j.per_tick = "hinge", axis * np.sign(got), point, angle / abs(got)
        j.seen, j.step, j.T = True, got, T
        return True

    def _offset(self, by: dict) -> np.ndarray:
        out = np.zeros(self._body.motors)
        for motor, ticks in by.items():
            out[motor] = ticks
        return out

    def _shoot(self, by: dict, joints, order):
        """Go somewhere and look. The offsets it got to and what it saw, back in the start pose or not: whoever asked says when to go home."""
        got = self._eyes.go(by)
        return np.asarray(got, float)[: self._body.motors], _few(self._body.see())

    def _chain(self, joints: dict, say) -> list:
        """Which joint rides on which. All of them carry the camera, so they are one string from the base to it.

        Two are moved at once. If a carries b, b's line went along with a,
        and if b carries a it did not, and the camera ends up in two
        different places. Where the two stories put it in the same place
        it makes no difference which is told.
        """
        after, ids = {m: set() for m in joints}, sorted(joints)
        for k, a in enumerate(ids):
            for b in ids[k + 1 :]:
                for sa, sb in ((1, 1), (-1, 1), (1, -1)):
                    got, pts = self._shoot({a: sa * joints[a].step, b: sb * joints[b].step}, joints, ids)
                    A, B = joints[a].motion(got[a]), joints[b].motion(got[b])
                    stories, few = (A @ B, B @ A), pts[:: max(1, len(pts) // 500)]
                    gap = lambda X, Y, few=few: float(np.median(np.linalg.norm(apply(X, few) - apply(Y, few), axis=1)))
                    if gap(*stories) < 0.5 * self.room.cell:
                        continue
                    laid = max((self.room.lay(self._bare(pts), S, 6 * self.room.cell) for S in stories), key=lambda r: r[1])
                    if laid[1] < LANDED or not laid[2]:
                        continue
                    ab, ba = (gap(laid[0], S) for S in stories)
                    if min(ab, ba) < 0.5 * max(ab, ba):
                        after[b if ab < ba else a].add(a if ab < ba else b)
                        self._shots.append((got, pts, laid[0]))
                        break
        self._eyes.go({})
        try:
            order = list(graphlib.TopologicalSorter(after).static_order())
        except graphlib.CycleError:
            order = sorted(ids, key=lambda m: len(after[m]))
            say("the joints do not agree on which rides on which. The likeliest order was taken")
        return order

    def _bare(self, pts) -> np.ndarray:
        """A look without what rides along with the camera."""
        return pts[~_on(pts, self.own, self.room.near)]

    def _settle(self, joints: dict, order: list) -> None:
        """All the looks and all the joints made to agree.

        First what rides with the camera is told from the room, then the
        room is put together again from every look, then every look is laid
        on it again, and the joints are fitted to where all of them say the
        camera was.
        """
        self.own = self._rides()
        for _ in range(2):
            room = Room(self.room.near, self.room.cell, self.room.loose)
            for _, pts, T in self._shots:
                room.add(self._bare(pts), T)
            self.room, shots = room, self._shots[:1]
            for got, pts, T in self._shots[1:]:
                X, landed, firm = room.lay(self._bare(pts), T, 3 * room.cell)
                if landed > LANDED and firm:
                    shots.append((got, pts, X))
            self._shots = shots
            _fit(joints, order, shots, self._bare)
            self._shots = shots[:1] + [(got, pts, _pose(joints, order, got) if self._agrees(_pose(joints, order, got), X, pts) else X) for got, pts, X in shots[1:]]

    def _agrees(self, X, Y, pts) -> bool:
        few = pts[:: max(1, len(pts) // 500)]
        return float(np.median(np.linalg.norm(apply(X, few) - apply(Y, few), axis=1))) < self.room.cell

    def _same(self, home, looks) -> np.ndarray:
        """Before anything is known about the joints: what shows in the same place in every picture that is otherwise another one."""
        near, there = self.room.near(np.linalg.norm(home, axis=1)), []
        for look in looks:
            if len(look) > 200:
                stays = cKDTree(look).query(home)[0] < near
                if stays.mean() < 0.5:
                    there.append(stays)
        if len(there) < 4:
            return np.zeros((0, 3))
        return self._solid(home[np.mean(there, 0) > 0.9])

    def _solid(self, own) -> np.ndarray:
        if len(own) < 30:
            return np.zeros((0, 3))
        return own[cKDTree(own).query_ball_point(own, self.room.cell, return_length=True) >= 4]

    def _rides(self) -> np.ndarray:
        """What is in the same place in every picture though the camera moved: the robot's own hand."""
        home = self._shots[0][1]
        was, stayed = np.zeros(len(home), int), np.zeros(len(home), int)
        for _, pts, T in self._shots[1 :: max(1, len(self._shots) // 24)]:
            far = np.linalg.norm(apply(T, home) - home, axis=1) > 6 * self.room.near(np.linalg.norm(home, axis=1))
            there = cKDTree(pts).query(home)[0] < self.room.near(np.linalg.norm(home, axis=1))
            was, stayed = was + far, stayed + (far & there)
        return self._solid(home[(was >= 3) & (stayed > 0.8 * was)])

    def _roam(self, joints: dict, order: list) -> list:
        """Go to poses it has not been in, as far out as the camera still sees something it knows, and look.

        Returns how far the camera was from where the joints put it, before
        any of these looks was used for anything.
        """
        rng, off, rays = np.random.default_rng(0), [], _rays(self._shots[0][1])
        for nth in range(4 * len(order) + 8):
            wide, by = min(1.0, 0.3 + nth / (3 * len(order))), None
            for _ in range(30):
                trial = {m: float(np.round(rng.uniform(max(joints[m].lo, -wide * 1.5 / self._unit(joints[m])), min(joints[m].hi, wide * 1.5 / self._unit(joints[m]))))) for m in order}
                if self.room.covers(_pose(joints, order, self._offset(trial)), rays) > 0.6:
                    by = trial
                    break
            if by is None:
                continue
            got, pts = self._shoot(by, joints, order)
            thought = _pose(joints, order, got)
            T, landed, firm = self.room.lay(self._bare(pts), thought, 6 * self.room.cell)
            if landed < LANDED or not firm:
                continue
            off.append(float(np.linalg.norm(T[:3, 3] - thought[:3, 3])))
            self._shots.append((got, pts, T))
            self.room.add(self._bare(pts), T)
            if nth % 6 == 5:
                _fit(joints, order, self._shots, self._bare)  # what was just learned makes the next guess, further out, a better one
        self._eyes.go({})
        return off

    def _tour(self, joints: dict, order: list) -> None:
        """Look round the rest of the room, now that the joints say where the camera is, so that a later look from anywhere finds something it knows."""
        rng, rays = np.random.default_rng(1), _rays(self._shots[0][1])
        for _ in range(3 * len(order) + 6):
            trials = [{m: float(np.round(rng.uniform(joints[m].lo, joints[m].hi))) for m in order} for _ in range(12)]
            known = [self.room.covers(_pose(joints, order, self._offset(t)), rays) for t in trials]
            if min(known) > 0.8:
                break
            got, pts = self._shoot(trials[int(np.argmin(known))], joints, order)
            bare, thought = self._bare(pts), _pose(joints, order, got)
            T, landed, firm = self.room.lay(bare, thought, 6 * self.room.cell)
            sure = landed > LANDED and firm and np.linalg.norm(T[:3, 3] - thought[:3, 3]) < 2 * self.room.cell
            self.room.add(bare, T if sure else thought)
        self._eyes.go({})

    @staticmethod
    def _unit(j: Joint) -> float:
        """What a tick is worth, with a slider's half metre counted like a hinge's radian."""
        return j.per_tick if j.kind == "hinge" else 2 * j.per_tick

    def _model(self, joints: dict, order: list, others: list, say) -> Model:
        """Everything as one model, in a frame with z up if what the robot stands on can be seen."""
        n, last = self._body.motors, order[-1]
        m = Model.__new__(Model)
        m.known, m.hinge = np.zeros(n, bool), np.zeros(n, bool)
        m.axis, m.point = np.zeros((n, 3)), np.zeros((n, 3))
        m.per_tick, m.lo, m.hi = np.zeros(n), np.zeros(n), np.zeros(n)
        m.parent, m.drive = np.full(n, -1), np.arange(n)
        m.home = np.asarray(self._eyes.home, float)
        up, floor = self._up(joints[order[0]], say)
        for k, j in joints.items():
            m.known[k], m.hinge[k], m.axis[k], m.per_tick[k] = True, j.kind == "hinge", up[:3, :3] @ j.axis, j.per_tick
            m.point[k] = apply(up, j.point[None])[0] if m.hinge[k] else 0.0
            m.lo[k], m.hi[k], m.parent[k] = *sorted((j.lo, j.hi)), -1 if j.parent is None else j.parent
        # All there is to the robot's surface here is the camera itself, and what of the part it sits on is in its own picture
        ball = _ball(BALL)
        m.cloud = apply(up, np.vstack([ball, self.own])).astype(np.float32)
        m.link = np.full(len(m.cloud), last, np.int16)
        m.firm = np.arange(len(m.cloud)) >= len(ball)
        m.fine = np.concatenate([np.full(len(ball), BALL / 3), self.room.near(np.linalg.norm(self.own, axis=1))]).astype(np.float32)
        m.grain, m.clock = float(self.room.cell), None
        m.eye = dict(
            link=last, at=up, room=apply(up, self.room.points), sure=self.room.sure,
            cell=self.room.cell, near=self.room.near.by, floor=np.nan if floor is None else floor,
        )
        m._sort()
        for j in others:
            say(f"motor {j.motor}: it does not move the camera" + (", and something in front of it goes. From one side it cannot be told how" if j.why else ""))
        return m

    def _up(self, first: Joint, say):
        """The frame everything is given in: z up from what the robot stands on, under the camera, if that can be seen.

        Of the flat things in the room the floor or the table is taken to be
        the one the first joint turns straight up from. That is how most arms
        are put together. Where no flat thing lies across that joint the frame
        stays the one the camera had to begin with.
        """
        pts, best = self.room.points, None
        for _ in range(6):
            found = _flat(pts, self.room.cell) if len(pts) > 500 else None
            if found is None:
                break
            n, d = found
            on = np.abs(pts @ n + d) < 2 * self.room.cell
            if first.kind == "hinge" and abs(n @ first.axis) > 0.985:  # ten degrees
                best = (n, d) if d > 0 else (-n, -d)  # the camera, at zero, is above it
                break
            pts = pts[~on]
        T = np.eye(4)
        if best is None:
            say("no table or floor seen across the first joint: which way is up is not known. take and put need to be told")
            return T, None
        n, d = best
        x = np.array([1.0, 0.0, 0.0]) - n[0] * n
        x = x / np.linalg.norm(x) if np.linalg.norm(x) > 0.1 else np.cross(n, [0.0, 1.0, 0.0]) / np.linalg.norm(np.cross(n, [0.0, 1.0, 0.0]))
        T[:3, :3] = np.array([x, np.cross(n, x), n])
        foot = first.point - (n @ first.point + d) * n  # counted from where the first joint's line comes out of the table
        T[:3, 3] = -T[:3, :3] @ foot
        say(f"up is away from the flat surface across the first joint. The camera started {d:.2f} m above it")
        return T, 2 * self.room.cell


def carried(motors, look) -> bool:
    """Does this camera ride on the robot? Each motor goes part of the way and back until one takes most of the picture along.

    A robot moving in front of a camera that stands somewhere changes what
    it covers in the picture. One that carries the camera changes all of it.
    """
    home = np.asarray(motors.read(), float)
    first, again = _few(look()), _few(look())
    if min(len(first), len(again)) < 500:
        return False
    near = _nearness(first, again)
    tree, shares = cKDTree(first), []
    for motor in range(motors.motors):
        for far in (1e7, -1e7):
            want = home.copy()
            want[motor] += far
            motors.command(want)
            end = np.asarray(motors.read(), float)
            want[motor] = np.round(home[motor] + 0.3 * (end[motor] - home[motor]))
            motors.command(want)
            now = _few(look())
            motors.command(home)
            shares.append(float((tree.query(now)[0] < 2 * near(np.linalg.norm(now, axis=1))).mean()) if len(now) > 200 else 0.0)
        if min(shares[-2:]) < 0.35:
            return True
    return False


class Room:
    """What stands still around the robot, as points in cells of one size, each the mean of all that was seen in it."""

    def __init__(self, near, cell, loose=None):
        self.near = near if callable(near) else _Near(near)
        self.cell, self.loose = cell, loose if loose is not None else 2 * float(self.near(1.0))
        self.points, self.sure, self._tree = np.zeros((0, 3)), np.zeros(0), None

    @property
    def tree(self) -> cKDTree:
        if self._tree is None:
            self._tree = cKDTree(self.points)
        return self._tree

    def add(self, pts, T) -> None:
        """Put a look in from where the camera was, and take out what it saw straight through."""
        if len(self.points) and len(pts) >= 50:
            seen = apply(inverse(T), self.points)
            gone = _gone(seen, pts, self.near, self.cell)
            self.points, self.sure = self.points[~gone], self.sure[~gone]
        sure = 1 / self.near(np.linalg.norm(pts, axis=1)) ** 2
        every, weight = np.vstack([self.points, apply(T, pts)]), np.concatenate([self.sure, sure])
        _, cell = np.unique(np.floor(every / self.cell).astype(np.int64), axis=0, return_inverse=True)
        cell = cell.ravel()
        self.sure = np.bincount(cell, weight)
        self.points = np.stack([np.bincount(cell, weight * every[:, k]) / self.sure for k in range(3)], 1)
        self._tree = None

    def lay(self, pts, guess, reach):
        """Where the camera was when it saw this, from about where it is thought to have been.

        Most of a picture is often one floor, and a floor lies on itself
        wherever it is slid to. So the points that are laid on the room are
        taken evenly over the ways the surfaces face, and so are the ones
        that say whether it fits. Returns the frame, the share of them that
        lies on the room, and whether the room holds the look every way.
        """
        if len(pts) < 200 or len(self.points) < 200:
            return guess, 0.0, False
        some, faces = _evenly(pts, self.near)
        T = guess
        for far, most in ((reach, 15), (2 * self.cell, 15), (self.cell, 30)):
            T, miss = align(some, self.points, self.tree, T, far, iters=most)
            if not np.isfinite(miss):
                return guess, 0.0, False
        dist, idx = self.tree.query(apply(T, some))
        near = dist < self.cell + self.near(np.linalg.norm(some, axis=1))
        faced = np.zeros(len(some), bool)
        if near.any():
            faced[near] = np.abs((normals(self.points, self.tree, idx[near]) * (faces[near] @ T[:3, :3].T)).sum(1)) > 0.8
        return T, float(faced.mean()), self.holds(pts, T) > FIRM

    def holds(self, pts, T) -> float:
        """How well shape alone keeps this look from being slid or turned on the room without it showing: the share of it that stands against the easiest way."""
        there = apply(T, pts[:: max(1, len(pts) // 1500)])
        dist, idx = self.tree.query(there)
        idx, there = idx[dist < 2 * self.cell], there[dist < 2 * self.cell]
        if len(idx) < 100:
            return 0.0
        n = normals(self.points, self.tree, idx)
        arm = there - there.mean(0)
        J = np.hstack([np.cross(arm / np.sqrt((arm**2).sum(1).mean()), n), n])
        return float(np.linalg.eigvalsh(J.T @ J / len(J))[0])

    def covers(self, T, rays) -> float:
        """How much of the camera's picture would show something already known, with the camera here."""
        seen = apply(inverse(T), self.points)
        seen = seen[seen[:, 2] > 0.05]
        if len(seen) < 100:
            return 0.0
        seen = seen / np.linalg.norm(seen, axis=1, keepdims=True)
        return float((cKDTree(seen).query(rays, distance_upper_bound=0.05)[0] < np.inf).mean())


class _Near:
    """How close two looks at the same place come, by how far off it is: so much a metre, and so much more by its square."""

    def __init__(self, by):
        self.by = np.asarray(by, float)

    def __call__(self, far):
        far = np.asarray(far, float)
        return self.by[0] * far + self.by[1] * far**2 + 5e-4


class _Through:
    """The motors with the camera's raw picture for see()."""

    def __init__(self, motors, look):
        self._motors, self._look = motors, look
        self.read, self.command, self.slack = motors.read, motors.command, getattr(motors, "slack", 0)

    @property
    def motors(self) -> int:
        return self._motors.motors

    def see(self, centre=None, radius=None) -> np.ndarray:
        return self._look()


def _start_from(m: Model, ticks) -> None:
    """Write a model down as it is in another pose: the one the robot was switched on in."""
    if np.array_equal(ticks, m.home):
        return
    frames = m.frames(ticks)
    for j in m._order:
        T = frames[int(m.parent[j])]
        m.axis[j] = T[:3, :3] @ m.axis[j]
        m.point[j] = apply(T, m.point[j]) if m.hinge[j] else m.point[j]
    for k in np.unique(m.link):
        m.cloud[m.link == k] = apply(frames[int(k)], m.cloud[m.link == k].astype(float))
    m.eye["at"] = frames[int(m.eye["link"])] @ m.eye["at"]
    by = np.asarray(ticks, float) - m.home
    m.lo, m.hi, m.home = m.lo - by, m.hi - by, np.asarray(ticks, float).copy()


def _pose(joints: dict, order: list, ticks) -> np.ndarray:
    """Where the camera is from where it started, with the motors this far from where they started."""
    T = np.eye(4)
    for m in order:
        T = T @ joints[m].motion(ticks[m])
    return T


def _fit(joints: dict, order: list, shots: list, bare) -> None:
    """Every joint's line and what its tick is worth, so that together they put the camera where every look says it was.

    Being out is counted in metres at points the camera saw in that look,
    and a look that is far off counts for little.
    """
    marks = []
    for got, pts, T in shots[1:]:
        p = bare(pts)
        p = p[np.linspace(0, len(p) - 1, 8).astype(int)] if len(p) >= 8 else pts[:8]
        marks.append((got, p, apply(T, p)))
    start = {m: (joints[m].axis.copy(), joints[m].point.copy(), joints[m].per_tick, *_across(joints[m].axis)) for m in order}

    def made(x):
        out = {}
        for m, (da, db, dp, dq, dr) in zip(order, x.reshape(-1, 5), strict=True):
            axis, point, per, u, v = start[m]
            a = axis + da * u + db * v
            out[m] = (a / np.linalg.norm(a), point + dp * u + dq * v, per * (1 + dr))
        return out

    def miss(x):
        now, out = made(x), []
        for got, p, there in marks:
            T = np.eye(4)
            for m in order:
                axis, point, per = now[m]
                if got[m]:
                    T = T @ (turn(axis, point, got[m] * per) if joints[m].kind == "hinge" else slide(axis, got[m] * per))
            out.append((apply(T, p) - there).ravel())
        return np.concatenate(out)

    got = least_squares(miss, np.zeros(5 * len(order)), loss="soft_l1", f_scale=2e-3, x_scale=np.tile([0.01, 0.01, 0.01, 0.01, 0.01], len(order)), max_nfev=15)
    for m, (axis, point, per) in made(got.x).items():
        joints[m].axis, joints[m].per_tick = axis, per
        joints[m].point = point - axis * (axis @ point) if joints[m].kind == "hinge" else point * 0


def _across(axis):
    u = np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def _share_of(T, k) -> np.ndarray:
    """So much of a motion: a half of it, or twice."""
    angle, axis, point, along = screw(T)
    if angle < 1e-6:
        return slide(T[:3, 3], k)
    out = turn(axis, point, angle * k)
    out[:3, 3] += axis * along * k
    return out


def _nearness(a, b) -> _Near:
    """How far apart two looks at the same scene come out at each distance."""
    dist, far = cKDTree(b).query(a)[0], np.linalg.norm(a, axis=1)
    edges = np.quantile(far, np.linspace(0, 1, 13))
    rows = [(np.median(far[pick]), np.percentile(dist[pick], 95)) for lo, hi in zip(edges, edges[1:], strict=False) if (pick := (far >= lo) & (far <= hi)).sum() > 20]
    d, y = np.array(rows).T
    return _Near(nnls(np.c_[d, d**2], y)[0])


def _gone(seen, look, near, cell) -> np.ndarray:
    """Of points as the camera would have them, the ones it looked straight through."""
    out, far, far2 = np.zeros(len(seen), bool), np.linalg.norm(seen, axis=1), np.linalg.norm(look, axis=1)
    pick = np.flatnonzero((seen[:, 2] > 0.02) & (far > 0.02))
    if not len(pick):
        return out
    ray = look / far2[:, None]
    tree = cKDTree(ray)
    pitch = float(np.median(tree.query(ray[:: max(1, len(ray) // 500)], k=2)[0][:, 1]))
    # every line of sight close by has to go past it: at the edge of a thing some do and some do not
    apart, k = tree.query(seen[pick] / far[pick, None], k=4, distance_upper_bound=4 * pitch)
    past = np.where(np.isfinite(apart), far2[np.minimum(k, len(look) - 1)], -np.inf).min(1)
    out[pick] = past > far[pick] + 2 * cell + 3 * near(far[pick])
    return out


def _evenly(pts, near, count=3000):
    """Some points of a look, as many facing one way as another and the near ones first, and which way each of them faces."""
    rng = np.random.default_rng(0)
    some = rng.choice(len(pts), min(8000, len(pts)), replace=False)
    face = normals(pts, cKDTree(pts), some)
    face *= np.sign(face[np.arange(len(face)), np.abs(face).argmax(1)])[:, None]
    _, way, many = np.unique(np.round(face * 2.5).astype(int), axis=0, return_inverse=True, return_counts=True)
    many = np.maximum(many, 0.01 * len(some))  # a direction only a handful of points face is noise
    weight = 1 / many[way.ravel()] / near(np.linalg.norm(pts[some], axis=1))
    pick = rng.choice(len(some), min(count, len(some)), replace=False, p=weight / weight.sum())
    return pts[some[pick]], face[pick]


def _on(pts, own, near) -> np.ndarray:
    """Which points of a look lie on what rides with the camera."""
    if not len(own) or not len(pts):
        return np.zeros(len(pts), bool)
    return cKDTree(own).query(pts)[0] < 2 * near(np.linalg.norm(pts, axis=1)) + 0.002


def _rays(pts, most=400) -> np.ndarray:
    pts = pts[:: max(1, len(pts) // most)]
    return pts / np.linalg.norm(pts, axis=1, keepdims=True)


def _few(pts) -> np.ndarray:
    pts = np.asarray(pts, float)
    return pts if len(pts) <= KEEP else pts[np.random.default_rng(len(pts)).choice(len(pts), KEEP, replace=False)]


def _ball(size, count=120) -> np.ndarray:
    z = 1 - 2 * (np.arange(count) + 0.5) / count
    a = np.arange(count) * np.pi * (3 - np.sqrt(5))
    return size * np.c_[np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z]
