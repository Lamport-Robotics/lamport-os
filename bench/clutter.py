"""Reach with loose things in the way.

    python bench/clutter.py path/to/robot.xml model.npz [targets per limb]

The model was learned with nothing around the robot. Here a few objects are
put down near a limb afterwards, one of them on the straight way to the
target, and the limb is asked to get there without touching any. The same
reaches are then done again without looking for the things first, which is
what a limb that only knows itself would do.
"""
import sys
import time
from importlib import import_module

import numpy as np

sys.path.insert(0, ".")
from bench.reach import shown
from lamportos.model import Model
from lamportos.reach import reach
from lamportos.sim import SimBody

hands = import_module("lamportos.reach")  # the module; the package gives the name to the function

def trial(body, model, per_limb=10, seed=0, say=None, eyes=True) -> list:
    say = say or (lambda *_: None)
    rng, rows = np.random.default_rng(seed), []
    size = float(np.linalg.norm(model.cloud.max(0) - model.cloud.min(0)))
    seeing = hands.look_out
    if not eyes:
        hands.look_out = lambda *_: np.zeros((0, 3))
    for link, point in model.tips():
        chain = model.motors(link)
        body.scatter([])
        body.reset()
        now = body.follow(point, turns=True)
        for _ in range(per_limb):
            body.scatter([])
            body.reset()
            target, _, pose = shown(body, model, chain, now, rng, whole=True)
            places = strew(body, model, chain, now, pose, rng, size)
            body.scatter(places)
            body.reset()
            miss, before = [], dict(body.knocks)
            note = lambda what, miss=miss, target=target, now=now: what != "step" and miss.append(float(np.linalg.norm(now()[0][0] - target)))
            got = reach(body, model, link, point, target, each=note)
            knocks = {k: body.knocks[k] - before[k] for k in before}  # the simulator's count, not the robot's
            rows.append(dict(link=link, miss=miss, knocks=knocks, blocked=got.blocked, arrived=got.arrived, things=sum(p is not None for p in places)))
            say(f"limb {link}: {miss[-1] * 1e3:.2f} mm, ran into things {knocks['things']} times, into itself {knocks['own']}" + ("" if got.arrived else ", found no way"))
    hands.look_out = seeing
    body.scatter([])
    body.reset()
    return rows


def strew(body, model, chain, now, pose, rng, size) -> list:
    """Places for the loose things: the first on the straight way to the target, the rest around it.

    Nothing is put where it would touch the robot in its start pose or in the
    pose the target came from, so both ends are free. Whether there is a
    free way between them is not known.
    """
    places = [None] * body.things
    sits = lambda: body.touching()

    def ok(k, at):
        trial = places.copy()
        trial[k] = at
        body.scatter(trial)
        body.reset()
        bad = sits()
        body.put(pose)
        bad = bad or sits()
        body.reset()
        return not bad

    quat = lambda: rng.standard_normal(4)
    for k in range(body.things):
        for _ in range(20):
            share = rng.uniform(0.35, 0.65) if k == 0 else rng.uniform(0.1, 1.2)
            body.scatter(places)
            body.put(model.home + (pose - model.home) * share)
            at = now()[0][0] + (0 if k == 0 else 0.12 * size) * rng.standard_normal(3)
            at = np.concatenate([at, quat()])
            if ok(k, at):
                places[k] = at
                break
    body.scatter(places)
    body.reset()
    return places


def report(rows, name):
    final = np.array([r["miss"][-1] for r in rows]) * 1e3
    there = final < 2
    clean = np.array([r["knocks"]["things"] == 0 for r in rows])
    print(f"{name}: {len(rows)} reaches, {np.mean([r['things'] for r in rows]):.1f} things around each")
    print(f"  got there (under 2 mm) without touching a thing: {int((there & clean).sum())}")
    print(f"  got there but touched something on the way: {int((there & ~clean).sum())}")
    print(f"  did not get there: {int((~there).sum())}, of which touched nothing: {int((~there & clean).sum())}")
    print(f"  times a thing was run into: {sum(r['knocks']['things'] for r in rows)}")
    if there.any():
        print(f"  miss where it got there: {np.median(final[there]):.2f} mm median, {final[there].max():.2f} worst")


if __name__ == "__main__":
    path, keep = sys.argv[1], sys.argv[2]
    per_limb = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    model = Model.load(keep)
    body = model.wire(SimBody(path, things=5))
    start = time.time()
    for eyes, name in ((True, "looking first"), (False, "not looking")):
        rows = trial(body, model, per_limb, say=print if eyes else None, eyes=eyes)
        report(rows, name)
    print(f"{time.time() - start:.0f} s")
