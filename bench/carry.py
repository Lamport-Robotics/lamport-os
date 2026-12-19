"""Pick a can up off one shelf and set it down on another, with a robot it has only just learned.

    python bench/carry.py robot.xml model.npz [tries]

The bench sets the scene where this robot's hand can get to from above, with
3 cm to spare on every side, which it works out from the learned model. After that the robot is on its own: it looks,
finds the can, takes it and puts it down, through nothing but the calls a
language model gets from lamportos.brain.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from lamportos.brain import call  # noqa: E402
from lamportos.geometry import apply  # noqa: E402
from lamportos.model import Model  # noqa: E402
from lamportos.robot import Robot  # noqa: E402
from lamportos.sim import SimBody  # noqa: E402

SHELF = np.array([0.05, 0.05, 0.004])  # half sizes
DOWN = np.array([0.0, 0.0, -1.0])
ROUND = 0.03 * np.array([[1.0, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])


def scene(model: Model, hand, seed=0, most=4000, fits=None, within=None):
    """Two places this hand can get to from above, a shelf under each, and a can that fits it.

    Returns the things, where they go, and where the top of the can is at the start and where it should end up.
    fits, if given, says whether the real robot could be in a pose at all: a
    task set where it would have to pass through itself is not a task.
    """
    rng, chain = np.random.default_rng(seed), model.motors(hand.palm)
    planner = Robot(None, model)
    limb = next(x for x in planner.limbs if x.hand and x.hand.palm == hand.palm)
    # how far the fingers stick out past the spot they close on
    past = 0.0
    for share in np.linspace(0, 1, 5):  # fingers on hinges swing as they close
        ticks = model.home.copy()
        ticks[hand.joints] = hand.open + share * (hand.shut - hand.open)
        frames = model.frames(ticks)
        tips = np.vstack([apply(frames[f], model.cloud[model.link == f].astype(float)) for f in hand.fingers])
        past = max(past, float(np.percentile((tips - hand.centre) @ hand.along, 99.5)))
    radius = float(np.clip(0.22 * hand.width, 0.006, 0.02))
    tall = max(past, 0) + 0.04
    robot = model.shape(model.home)[:: max(1, len(model.cloud) // 4000)]
    spots = []
    for _ in range(most):
        pose = model.home.copy()
        pose[chain] += rng.uniform(np.ceil(model.lo[chain]), np.floor(model.hi[chain]))
        at = model.where(hand.palm, hand.centre, pose)
        top = at + [0, 0, 0.015]  # the hand closes a little below the top of the can
        shelf = top - [0, 0, tall + SHELF[2]]
        if np.abs(robot - shelf).max(1).min() < SHELF[0] + 0.05:  # a shelf has to stand clear of the robot as it is now
            continue
        if any(np.linalg.norm((at - s[0])[:2]) < 0.15 for s in spots):
            continue
        if within and any(np.linalg.norm(at - s[0]) > within for s in spots):  # for a bench that wants the two close together
            continue
        # the hand has to be able to come straight down on it from a hand's height above, pointing down
        tops = planner._tops(limb, at + [0, 0, 0.09], at, (hand.along, DOWN))
        if fits:
            tops = [t for t in tops if fits(_opened(t, hand))]
        if not tops:
            continue
        # and with room to spare: a hand with one jaw comes down beside the thing, not on it
        if not all(planner._tops(limb, at + off + [0, 0, 0.09], at + off, (hand.along, DOWN)) for off in ROUND):
            continue
        spots.append((at, top, shelf))
        if len(spots) == 2:
            break
    if len(spots) < 2:
        return None
    (_, top, shelf), (_, goal, other) = spots
    things = [dict(box=list(SHELF)), dict(box=list(SHELF)), dict(can=[radius, tall / 2])]
    places = [list(shelf), list(other), list(top - [0, 0, tall / 2])]
    return dict(things=things, places=places, top=top, goal=goal, tall=tall)


def _opened(ticks, hand):
    out = np.array(ticks, float)
    out[hand.joints] = hand.open  # the hand will come open
    return out


def carry(xml, model: Model, seed=0, say=None):
    """One go. Returns what happened, or None if this robot has no hand on an arm."""
    say = say or (lambda *_: None)
    hand = next((h for h in Robot(None, model).hands if h.palm >= 0), None)
    if hand is None:
        return None
    sc = scene(model, hand, seed, fits=model.wire(SimBody(xml)).fits)
    if sc is None:
        return dict(scene=False)
    body = SimBody(xml, things=sc["things"])
    body.scatter(sc["places"])
    bot = Robot(body, model)
    # From here on the robot is driven the way a brain would drive it: through the same few calls a language
    # model gets, with plain numbers going in and coming out. It knows what its cameras show, and where it
    # was asked to take things from and to.
    limb = next(x["name"] for x in call(bot, "describe")["limbs"] if "hand" in x)
    seen = call(bot, "look")["things"]
    near = min(seen, key=lambda t: np.linalg.norm(np.array(t["top"]) - sc["top"])) if seen else None
    if near is None:
        return dict(scene=True, saw=False)
    found = float(np.linalg.norm(np.array(near["top"]) - sc["top"]))
    say(f"sees {len(seen)} things, the can's top {found * 1e3:.1f} mm from where it is")
    took = call(bot, "take", {"limb": limb, "at": near["top"], "wide": near["top_wide"]})["has_hold_of_something"]
    held = 2 in body.held()
    say(f"took it: hand says {took}, really held {held}")
    put = call(bot, "put", {"limb": limb, "at": sc["goal"].tolist()})["put_down"] if took else False
    call(bot, "home")
    at = body.thing(2)
    want = sc["goal"] - [0, 0, sc["tall"] / 2]
    off = float(np.linalg.norm((at - want)[:2]))
    up = float(at[2] - want[2])
    done = bool(put and off < 0.02 and abs(up) < 0.01 and 2 not in body.held())
    say(f"put down {off * 1e3:.1f} mm off the mark, {up * 1e3:+.1f} mm high: {'done' if done else 'not done'}")
    return dict(scene=True, saw=True, found=found, took=bool(took), held=held, put=bool(put), off=off, up=up, done=done, knocks=dict(body.knocks))


if __name__ == "__main__":
    xml, model = sys.argv[1], Model.load(sys.argv[2])
    tries = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    rows = [carry(xml, model, seed, print) for seed in range(tries)]
    rows = [r for r in rows if r]
    print(f"{sum(r.get('done', False) for r in rows)} of {len(rows)} carried")
