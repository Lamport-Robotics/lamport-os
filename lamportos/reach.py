"""Put a point of the robot on a point in space, then look and correct.

The model says where the motors should go. After the move the cameras look at
the end of the limb, the model's idea of that part is fitted onto what is
really there, and the gap that shows up is taken out with a second, small move.
"""
from dataclasses import dataclass, field
from itertools import permutations

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree

from .body import Body
from .geometry import align, apply
from .geometry import turn as spin
from .model import Model, _rotvec
from .model import lean as off_by
from .plan import AIR, Room

TRIES = 6  # ways to try around what stops the limb before giving up


@dataclass
class Reach:
    ticks: np.ndarray  # where the motors ended up
    expected: float  # the miss the model expected from its first move, metres
    seen: list = field(default_factory=list)  # the miss it measured itself at each look, metres
    turned: list = field(default_factory=list)  # with a turn asked for: how far off that was at each look, radians
    blocked: int = 0  # ways it tried that ran into something
    arrived: bool = True  # the first move got where it was meant to go. If not, there was no way round what is in the way
    looks: int = 0
    undone: bool = False  # the last correction made things worse by its own account, and was taken back
    things: int = 0  # points the cameras saw around the way that were not the robot


def reach(body: Body, model: Model, link: int, point, target, turn=None, looks=2, each=None, skip=0.0, poses=None) -> Reach:
    """Bring a point that rides on a link to a target.

    point is given as it lay in the start pose, target in the frame the
    cameras report in. turn, if given, is how the part should end up turned
    compared with the start pose, as a rotation matrix in that same frame,
    or a pair of directions: one the part had then, and where it should point.
    each, if given, hears "step" at every stop along a move, "blind" once
    the first move is over and "look" after a correction. skip is for a hand
    with something in it: what is seen within that many metres of the point
    is taken along, not gone around. poses, if given, are the motor
    positions to end up in, for whoever has already chosen them.
    """
    body = model.wire(body)
    each = each or (lambda *_: None)
    target = np.asarray(target, float)
    way, blocked, arrived, things = _get_there(body, model, link, point, target, turn, each, skip, poses)
    each("blind")
    out = Reach(body.read(), way[1], blocked=blocked, arrived=arrived, things=things)
    if not arrived:
        return out  # a correction is a straight move, and from here that would be into whatever stopped it
    lever = model.arm(link, point) if turn is not None else 0.0
    off, lean, last = [], [], None  # what each look said the model is off by, and where things stood before the last correction
    for _ in range(looks):
        got = body.read()
        fix = find(body, model, link, got)
        out.looks += 1
        if fix is None:
            break
        thought = model.where(link, point, got)
        real = apply(fix, thought)
        out.seen.append(float(np.linalg.norm(real - target)))
        felt = out.seen[-1]
        if turn is not None:
            now = fix[:3, :3] @ model.frames(got)[link][:3, :3]  # how the part is really turned
            out.turned.append(float(np.linalg.norm(off_by(turn, now))))
            felt += lever * out.turned[-1]
        if last is not None and felt > last[1]:
            go(body, model, last[0], each)  # by its own account the correction made things worse: take it back
            out.undone = True
            each("look")
            break
        # every look has its own error, so no single one is believed: the model is taken to be off by what they say together
        off.append(real - thought)
        lean.append(_rotvec(fix[:3, :3]))
        aim = None
        if turn is not None:
            tilt = np.mean(lean, 0)
            size = np.linalg.norm(tilt)
            back = (spin(tilt / size, np.zeros(3), size)[:3, :3] if size > 1e-12 else np.eye(3)).T
            aim = (turn[0], back @ turn[1]) if isinstance(turn, tuple) else back @ turn
        # the model is off by the same amount a few ticks away, so aim it that much the other way
        ticks, _ = model.ways(link, point, target - np.mean(off, 0), got, tries=1, turn=aim)[0]
        if np.array_equal(ticks, got):
            break
        last = got, felt
        go(body, model, ticks, each)
        each("look")
    out.ticks = body.read()
    if np.linalg.norm(model.where(link, point, out.ticks) - target) > max(4 * model.grain, 0.015):
        out.arrived = False  # its own body stopped it short, and no other way round was found
    return out


def _get_there(body: Body, model: Model, link: int, point, target, turn, each, skip=0.0, poses=None):
    """The first move: a way that puts the point on the target and that the limb can actually take.

    Returns the way, how often the limb was stopped, whether it arrived, and how much was seen in the way.
    """
    start = body.read()
    chosen = [(np.asarray(p, float), float(np.linalg.norm(model.where(link, point, p) - target))) for p in poses or []]
    ways = chosen or _ways(model, link, point, target, start, turn)
    # look at where the limb is about to move: whatever is there and is not the robot has to be gone around
    things = look_out(body, model, link, start, [w[0] for w in ways], bool(skip))
    if skip and len(things):
        things = things[np.linalg.norm(things - model.where(link, point, start), axis=1) > skip]
    if not len(things):
        return (*_push(body, model, link, point, target, turn, each, chosen), True, 0)
    room = Room(model, link, start, things)
    # With things about, which way to end up matters more than which is shortest. Look at every way the
    # limb could hold the point there, and aim for the ones that leave it the most room.
    ways = chosen or _ways(model, link, point, target, start, turn, tries=64, most=64)
    room_at = [room.gap(w[0]) for w in ways]
    order = sorted(range(len(ways)), key=lambda k: -min(room_at[k], 2 * AIR))  # enough room is enough: past that, the solver's order
    goals = [ways[k] for k in order if room.clear(ways[k][0])][:8]
    blocked = 0
    for again in range(TRIES):
        # Straight there, if any of them can be had that way. If not, around the things and around every
        # place it was stopped before, to whichever of them the search gets to first.
        ends = [g[0] for g in goals]
        path = room.path(start, ends, seed=again, most=6000) if goals else None
        if path is None and goals:  # a search that got nowhere is begun again from nothing, and given longer
            path = room.path(start, ends, seed=again + TRIES, most=14000)
        if path is None:
            break
        way = next(g for g in goals if np.array_equal(g[0], path[-1]))
        done = _follow(body, model, path, each)
        if done == len(path):
            return way, blocked, True, len(things)
        blocked += 1
        room.stopped(body.read(), path[done])  # something is there that nobody knew of. Remember it,
        _follow(body, model, path[:done][::-1] + [start], each)  # go back the way it came, and find a way around
        start = body.read()
    return ways[0], blocked, False, len(things)  # pushing on would be pushing into things: stay here


def _ways(model: Model, link: int, point, target, here, turn, tries=16, most=12) -> list:
    """Motor positions that get the point there.

    First the ones about as close as the best. Then the rest that the model
    expects to land within what a look takes out anyway, the shortest move
    first: a limb with joints to spare has many ways to the same point, and
    the closest one on paper may be one where it would have to pass through
    itself.
    """
    ways = model.ways(link, point, target, here, tries=tries, turn=turn)
    close = 1.5 * min(miss for _, miss in ways) + 1e-5
    rest = [w for w in ways if close < w[1] <= 0.25 * model.grain]
    rest.sort(key=lambda w: float(np.abs((w[0] - here) * model.per_tick).sum()))
    return ([w for w in ways if w[1] <= close] + rest)[:most]


def _push(body: Body, model: Model, link: int, point, target, turn, each, chosen=None):
    """With nothing around but the robot itself: try every way, all joints together and one at a time.

    What stops the limb here is the robot, and the model knows that surface
    too roughly to plan a way around it. It can only try.
    """
    blocked, way, chain = 0, None, model.motors(link)
    # all joints together first, then one at a time: far end first, base first, and other orders
    orders, mix = [None], np.random.default_rng(0)
    some = [list(o) for o in permutations(chain)] if len(chain) <= 3 else [[int(j) for j in mix.permutation(chain)] for _ in range(4)]
    for order in [chain[::-1], chain] + some:
        if len(chain) > 1 and order not in orders:
            orders.append(order)
    for _ in range(2):
        here = body.read()
        ways = list(chosen) if chosen else _ways(model, link, point, target, here, turn)
        # try first the ways the model expects to pass clear of the robot itself
        gap = model.gaps(link, here)
        ways.sort(key=lambda w: min(gap(here + (w[0] - here) * f) for f in (1 / 3, 2 / 3, 1)) < 2 * model.grain)
        stuck = []

        def plans(ways=ways, here=here):
            """Every way straight first: one that ends inside the robot fails in any order, and the next may be free.
            If none of them is, look for more ways before trying the joints one at a time."""
            yield from ((w, None) for w in ways)
            known = [w[0] for w in ways]
            for w in [] if chosen else _ways(model, link, point, target, here, turn, tries=64, most=64):
                if not any(np.array_equal(w[0], k) for k in known):
                    yield w, None
            yield from ((w, o) for w in ways[:8] for o in orders[1:])

        for trial, order in plans():
            if go(body, model, trial[0], each, order):
                way = trial
                break
            blocked += 1  # something was in the way: back out and try another way round
            stuck.append((float(np.linalg.norm(model.where(link, point, body.read()) - target)), trial, order))
            go(body, model, here, each, order and order[::-1])
        if way is not None:
            break
        _, way, order = min(stuck, key=lambda s: s[0])  # none got through: go as far as the best one got, and plan again from there
        go(body, model, way[0], each, order)
    return way, blocked


def _follow(body: Body, model: Model, path: list, each) -> int:
    """Go through a string of poses, and stop dead the moment a motor is held up. Returns how many were reached."""
    for k, ticks in enumerate(path):
        if not go(body, model, ticks, each, fine=0.01, halt=True):  # small steps: between them the motors do not keep to the line
            return k
    return len(path)


def look_out(body: Body, model: Model, link: int, here, goals: list, carrying=False) -> np.ndarray:
    """Points the cameras see around a limb's way that are not the robot itself.

    A look from a new side also shows bits of the robot the first look did
    not: the inside of a gap, the back of a part. Those hug the surface the
    model has, or run on from it and stay inside the outline of the part they
    run on from. Something that is not the robot stands out from it, and it
    is kept even where it lies against the robot. Except with carrying: what
    a hand holds is joined to the hand, so it is not in the limb's way, it
    comes along.
    """
    body = model.wire(body)
    moving = np.flatnonzero(np.isin(model.link, model.rides(model.chain(link)[0])))
    moving = moving[:: max(1, len(moving) // 400)]
    spots = np.vstack([model.shape(pose, moving) for pose in [here] + list(goals[:4])])
    centre = (spots.min(0) + spots.max(0)) / 2
    radius = 1.2 * np.linalg.norm(spots - centre, axis=1).max()
    cloud = body.see(centre, radius)
    if len(cloud) < 20:
        return np.zeros((0, 3))
    shape = model.shape(here)
    away, part = cKDTree(shape).query(cloud)
    skin, far = cloud[away <= 4 * model.grain], away > 4 * model.grain
    other, away, part = cloud[far], away[far], model.link[part[far]]
    if len(other) < 6:
        return np.zeros((0, 3))
    tree = cKDTree(other)
    crowd = tree.query_ball_point(other, 2 * model.grain, return_length=True) >= 6  # a stray point is noise, not a thing
    other, away, part = other[crowd], away[crowd], part[crowd]
    if not len(other):
        return other
    tree = cKDTree(other)
    count, blob = connected_components(tree.sparse_distance_matrix(tree, 3 * model.grain), directed=False)
    order, first = np.argsort(blob), np.searchsorted(np.sort(blob), np.arange(count))
    keep = np.maximum.reduceat(away[order], first) > 8 * model.grain  # how far each blob sticks out
    if len(skin):  # and where it comes up against what is plainly the robot
        touch = cKDTree(skin).query(other)[0] <= 3 * model.grain
        for b in np.unique(blob[touch & keep[blob]]):
            mine = blob == b
            keep[b] = not carrying and not _within(other[mine], shape, model.link, np.unique(part[mine & touch]), 2 * model.grain)
    other = other[keep[blob]]
    return other[:: max(1, len(other) // 4000)]


def _within(points, shape, link, parts, margin) -> bool:
    """Do these points lie inside the outline of one of these parts of the robot? The outline is the
    part's surface with its hollows filled in, which is where a side of it that was never seen has to be."""
    for p in parts:
        own = shape[link == p]
        if len(own) < 8:
            continue
        try:
            faces = ConvexHull(own, qhull_options="QJ").equations
        except QhullError:
            continue  # a part with no thickness has no inside
        if ((points @ faces[:, :3].T + faces[:, 3]).max(1) <= margin).mean() > 0.9:
            return True
    return False


def go(body: Body, model: Model, ticks, each=None, order=None, fine=0.1, halt=False) -> bool:
    """Move the motors to their targets in a straight line, a little at a time.

    All together, or with order one motor after the other. Says whether every
    one of them arrived. A motor that was held up on the way gets a second
    push at the end, when the rest are out of its way. With halt nothing is
    pushed: the move ends where the first motor is held up.
    """
    body = model.wire(body)
    near = 1 + float(getattr(body, "slack", 0))  # ticks: a real servo stops a little short of where it is sent, with nothing in its way
    ticks = np.asarray(ticks, float)[model.drive]  # a part that goes by another's motor is wherever that motor is sent
    for motors in [[m] for m in order] if order else [slice(None)]:
        start = body.read()
        goal = start.copy()
        goal[motors] = ticks[motors]
        far = np.abs((goal - start) * model.per_tick).max()  # radians or metres
        if far == 0:
            continue
        steps = int(np.clip(np.ceil(far / fine), 1, 200))
        for s in range(1, steps + 1):
            want = np.round(start + (goal - start) * s / steps)
            body.command(want)
            if each:
                each("step")
            if halt and np.abs(body.read() - want).max() > near:
                return False
    if np.abs(body.read() - ticks).max() > near:
        body.command(ticks)
    return bool(np.abs(body.read() - ticks).max() <= near)


def find(body: Body, model: Model, link: int, ticks):
    """Look at a link and what rides on it, and fit the model's idea of them onto what is there.

    Returns the rigid motion from where the model puts that part to where the
    cameras see it, or None if the two cannot be matched.
    """
    body = model.wire(body)
    if model.eye is not None and hasattr(body, "astray"):
        return body.astray(link)  # the camera rides on the robot: it cannot look at the limb, but it can say where it is itself
    pick = np.flatnonzero(np.isin(model.link, model.rides(link)))
    if len(pick) < 30:
        return None
    if len(pick) > 4000:
        pick = np.random.default_rng(0).choice(pick, 4000, replace=False)
    thought = model.shape(ticks, pick)
    grain = float(np.median(model.fine[pick]))
    centre = np.median(thought, 0)
    radius = 1.2 * np.percentile(np.linalg.norm(thought - centre, axis=1), 98) + 4 * grain
    cloud = body.see(centre, radius)
    if len(cloud) < 100:
        return None
    tree = cKDTree(cloud)
    if getattr(body, "still", False):
        # Cameras that stand still show a part no better than they did while it was learned. So a
        # look may nudge the model's idea of where the part is, and not carry it off somewhere else.
        fix, _ = align(thought, cloud, tree, np.eye(4), 3 * grain)
        if np.median(np.linalg.norm(apply(fix, thought) - thought, axis=1)) > 3 * grain:
            return None  # from afar a part can be slid a long way along itself and still fit: that is not a nudge
    else:
        fix, _ = align(thought, cloud, tree, np.eye(4), max(6 * grain, 0.2 * radius))
        fix, _ = align(thought, cloud, tree, fix, 3 * grain)
    # the part, moved over, has to explain what the cameras see there. Not all of it: some of what the model
    # files under a part belongs to its neighbour and stays behind. In 636 looks on 60 random bodies, 18 fits
    # landed between half and nine tenths of the part, and every one of them put the point within a millimetre.
    landed = tree.query(apply(fix, thought))[0] < 1.5 * grain
    return fix if landed.mean() > 0.7 else None
