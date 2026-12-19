"""Find a way for a limb to get somewhere without running into things.

Everything is points: the limb's surface as the model has it, moved to where
the motors would put it, and whatever the cameras see that is not the robot.
A pose is free if no part of the limb comes close to any of that. A way is a
string of free poses with free straight lines between them, grown from both
ends until the two meet.

The cameras do not see behind things, and the model's idea of the robot is
not exact. So the room also remembers every place the limb was actually
stopped, and the next way goes around those too.
"""
import numpy as np
from scipy.spatial import cKDTree

from .model import Model

STOP = 0.12  # radians or metres: how much of the way ahead one stop rules out
AIR = 1.5  # room to keep from things on the way, in units of twice the grain


class Room:
    """What one limb has to keep clear of."""

    def __init__(self, model: Model, link: int, start, things):
        self.model, self.chain = model, model.motors(link)
        self.start = np.asarray(start, float)
        moving = np.flatnonzero(np.isin(model.link, model.rides(model.chain(link)[0])))
        if len(moving) > 1200:
            moving = np.random.default_rng(0).choice(moving, 1200, replace=False)
        self._moving = moving
        self._things = cKDTree(things)
        self._stops = np.zeros((0, len(self.chain)))
        self.checks, self._ends = 0, []

    def stopped(self, at, towards) -> None:
        """The limb was at one pose, was told to go on towards another, and did not get there."""
        scale = self.model.per_tick[self.chain]
        ahead = (np.asarray(towards, float) - at)[self.chain] * scale
        size = np.linalg.norm(ahead)
        if size > 0:
            self._stops = np.vstack([self._stops, np.asarray(at, float)[self.chain] * scale + ahead / size * STOP])

    def gap(self, ticks) -> float:
        """How much room the limb would have from things with the motors here.

        A multiple of twice the grain of the whole view, since that is how
        well a limb far from the start pose is placed: 1 is two grains of air.
        """
        if not len(self._moving):
            return np.inf
        return float(self._things.query(self.model.shape(ticks, self._moving))[0].min()) / (2 * self.model.grain)

    def clear(self, ticks) -> bool:
        """Could the limb be here at all, going by what the cameras saw and where it was stopped?

        A grain from a thing is touching it: that is how well either is placed.
        """
        return self._unstopped(ticks) and self.gap(ticks) > 0.5

    def _unstopped(self, ticks) -> bool:
        if not len(self._stops):
            return True
        at = np.asarray(ticks, float)[self.chain] * self.model.per_tick[self.chain]
        return bool(np.linalg.norm(self._stops - at, axis=1).min() > 0.9 * STOP)

    def free(self, ticks) -> bool:
        """Is there air enough around the limb here? Three grains on the way. Next to where the way
        starts or ends, as much as there is at that end: the limb has to leave one and arrive at the other."""
        self.checks += 1
        if not self._unstopped(ticks):
            return False
        bar, at = AIR, np.asarray(ticks, float)[self.chain] * self.model.per_tick[self.chain]
        for end, room in self._ends:
            if np.abs(at - end).max() < 0.2:
                bar = min(bar, room)
        return self.gap(ticks) >= bar

    def line(self, a, b, fine=0.015) -> bool:
        """Is the straight move from a to b free all the way? fine is radians or metres between checks."""
        far = np.abs((b - a) * self.model.per_tick).max()
        steps = max(1, int(np.ceil(far / fine)))
        return all(self.free(a + (b - a) * s / steps) for s in range(steps, 0, -1))

    def path(self, a, b, seed=0, most=1500):
        """Poses to pass through on the way from a to b, b last. None if no way was found in time.

        b can be several poses that would all do. They are searched for together,
        and the way ends at whichever of them turns out to be the one to get to.
        """
        a = np.asarray(a, float)
        goals = [g for g in np.atleast_2d(np.asarray(b, float)) if self.clear(g)]
        if not goals:
            return None
        scale = self.model.per_tick[self.chain]
        self._ends = [(end[self.chain] * scale, 0.8 * self.gap(end)) for end in [a] + goals]
        for g in goals:
            if self.line(a, g):
                return [g]
        if most <= 0:
            return None
        model, chain = self.model, self.chain
        lo = model.home[chain] + np.ceil(model.lo[chain])
        span = np.maximum(model.home[chain] + np.floor(model.hi[chain]) - lo, 1e-9)

        def full(u):
            out = self.start.copy()
            out[chain] = lo + u * span
            return out

        rng, stride, budget = np.random.default_rng(seed), 0.15, self.checks + most
        first = ([(a[chain] - lo) / span], [-1])  # one tree grows from where the limb is
        trees = [first, ([(g[chain] - lo) / span for g in goals], [-1] * len(goals))]  # the other from every place it could end up

        def grow(tree, towards):
            """One stride from the nearest pose in a tree towards a point. Returns the new pose's place in the tree."""
            nodes, back = tree
            k = int(np.argmin([np.linalg.norm(n - towards) for n in nodes]))
            away = towards - nodes[k]
            dist = np.linalg.norm(away)
            new = towards if dist <= stride else nodes[k] + away * stride / dist
            if dist < 1e-9 or not self.line(full(nodes[k]), full(new)):
                return None
            nodes.append(new)
            back.append(k)
            return len(nodes) - 1

        while self.checks < budget:
            aim = rng.uniform(0, 1, len(chain))
            got = grow(trees[0], aim)
            if got is not None:
                new, met = trees[0][0][got], None
                while self.checks < budget:  # the other tree runs towards it for as long as the way is free
                    k = grow(trees[1], new)
                    if k is None:
                        break
                    if np.linalg.norm(trees[1][0][k] - new) < 1e-9:
                        met = k
                        break
                if met is not None:
                    way = _join(trees, got, met)
                    way = way if trees[0] is first else way[::-1]
                    end = min(goals, key=lambda g: np.linalg.norm((g[chain] - lo) / span - way[-1]))  # the goal this way ends at
                    return self._tidy(way, full, a, end)
            trees.reverse()
        return None

    def _tidy(self, way, full, a, b):
        """Cut corners: wherever two poses on the way can be joined by a free straight line, drop what lies between."""
        way = [a] + [np.round(full(u)) for u in way[1:-1]] + [b]
        rng = np.random.default_rng(0)
        for _ in range(40):
            if len(way) <= 2:
                break
            i, j = sorted(rng.choice(len(way), 2, replace=False))
            if j - i >= 2 and self.line(way[i], way[j]):
                way = way[: i + 1] + way[j:]
        return way[1:]


def _join(trees, got, met) -> list:
    """The poses from the first tree's root to the second tree's root, through where the two met."""
    (near, near_back), (far, far_back) = trees
    first, k = [], got
    while k >= 0:
        first.append(near[k])
        k = near_back[k]
    second, k = [], far_back[met]
    while k >= 0:
        second.append(far[k])
        k = far_back[k]
    return first[::-1] + second
