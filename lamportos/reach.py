"""Put a point of the robot on a point in space, then look and correct.

The model says where the motors should go. After the move the cameras look at
the end of the limb, the model's idea of that part is fitted onto what is
really there, and the gap that shows up is taken out with a second, small move.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .body import Body
from .geometry import align, apply
from .model import Model


@dataclass
class Reach:
    ticks: np.ndarray  # where the motors ended up
    expected: float  # the miss the model expected from its first move, metres
    seen: list = field(default_factory=list)  # the miss it measured itself at each look, metres
    blocked: int = 0  # ways it tried that ran into something
    looks: int = 0


def reach(body: Body, model: Model, link: int, point, target, looks=2, each=None) -> Reach:
    """Bring a point that rides on a link to a target.

    point is given as it lay in the start pose, target in the frame the
    cameras report in. each, if given, hears "step" at every stop along a
    move, "blind" once the first move is over and "look" after a correction.
    """
    each = each or (lambda *_: None)
    target = np.asarray(target, float)
    way, blocked = _get_there(body, model, link, point, target, each)
    each("blind")
    out = Reach(body.read(), way[1], blocked=blocked)
    for _ in range(looks):
        got = body.read()
        fix = find(body, model, link, got)
        out.looks += 1
        if fix is None:
            break
        thought = model.where(link, point, got)
        real = apply(fix, thought)
        out.seen.append(float(np.linalg.norm(real - target)))
        # the model is off by the same amount a few ticks away, so aim it that much the other way
        ticks, _ = model.ways(link, point, target - (real - thought), got, tries=1)[0]
        if np.array_equal(ticks, got):
            break
        go(body, model, ticks, each)
        each("look")
    out.ticks = body.read()
    return out


def _get_there(body: Body, model: Model, link: int, point, target, each):
    """The first move: a way that puts the point on the target and that the limb can actually take."""
    blocked, way, chain = 0, None, model.chain(link)
    # all joints together first, then one at a time: far end first, base first, and a few other orders
    orders, mix = [None], np.random.default_rng(0)
    for order in [chain[::-1], chain] + [[int(j) for j in mix.permutation(chain)] for _ in range(3)]:
        if len(chain) > 1 and order not in orders:
            orders.append(order)
    for _ in range(2):
        here = body.read()
        ways = model.ways(link, point, target, here)
        close = 1.5 * min(miss for _, miss in ways) + 1e-5
        ways = [w for w in ways if w[1] <= close][:8]  # the ones that get there
        # try first the ways the model expects to pass clear of the robot itself
        gap = model.gaps(link, here)
        ways.sort(key=lambda w: min(gap(here + (w[0] - here) * f) for f in (1 / 3, 2 / 3, 1)) < 2 * model.grain)
        stuck = []
        for trial, order in [(w, o) for w in ways for o in orders]:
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


def go(body: Body, model: Model, ticks, each=None, order=None) -> bool:
    """Move the motors to their targets in a straight line, a little at a time.

    All together, or with order one motor after the other. Says whether every
    one of them arrived. A motor that was held up on the way gets a second
    push at the end, when the rest are out of its way.
    """
    ticks = np.asarray(ticks, float)
    for motors in [[m] for m in order] if order else [slice(None)]:
        start = body.read()
        goal = start.copy()
        goal[motors] = ticks[motors]
        far = np.abs((goal - start) * model.per_tick).max()  # radians or metres
        if far == 0:
            continue
        steps = int(np.clip(np.ceil(far / 0.1), 1, 30))
        for s in range(1, steps + 1):
            body.command(np.round(start + (goal - start) * s / steps))
            if each:
                each("step")
    if np.abs(body.read() - ticks).max() > 1:
        body.command(ticks)
    return bool(np.abs(body.read() - ticks).max() <= 1)


def find(body: Body, model: Model, link: int, ticks):
    """Look at a link and what rides on it, and fit the model's idea of them onto what is there.

    Returns the rigid motion from where the model puts that part to where the
    cameras see it, or None if the two cannot be matched.
    """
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
    fix, _ = align(thought, cloud, tree, np.eye(4), max(6 * grain, 0.2 * radius))
    fix, _ = align(thought, cloud, tree, fix, 3 * grain)
    # the part, moved over, has to explain what the cameras see there; half a match is two parts taken for one
    landed = tree.query(apply(fix, thought))[0] < 1.5 * grain
    return fix if landed.mean() > 0.9 else None
