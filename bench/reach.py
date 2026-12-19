"""Ask a learned model to put the end of every limb on points in space, and measure the miss.

    python bench/reach.py path/to/robot.xml [model.npz] [targets per limb] [turn] [stereo | handheld]

With turn the limb is also asked to arrive turned the way it was in that pose.
With stereo or handheld the cameras are the ones in lamportos.sim.CAMERAS, and
a model learned with the plain ones should not be passed in.

Targets come from poses the reach is never told about: the limb is sent
somewhere at random, the simulator says where its end really is, and the robot
goes back to the start pose. Then it gets that point and nothing else. A pose
the limb could not get to without running into the robot is drawn again. The
joints are nudged off the tick grid before the point is read, so the point is
not one the motors can hit exactly.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from lamportos import discover
from lamportos.model import Model
from lamportos.reach import reach
from lamportos.sim import CAMERAS, SimBody


def trial(body, model, per_limb=10, seed=0, say=None, turn=False) -> list:
    """With turn, the limb is also asked to end up turned the way it was in the pose the point came from."""
    say = say or (lambda *_: None)
    rng, rows = np.random.default_rng(seed), []
    body = model.wire(body)
    body.reset()
    for link, point in model.tips():
        chain = model.motors(link)
        now = body.follow(point, turns=True)  # the answer sheet: where that point really is, and how its part is turned
        for _ in range(per_limb):
            target, facing = shown(body, model, chain, now, rng)
            miss, twist = [], []

            def note(what, now=now, target=target, facing=facing, miss=miss, twist=twist):
                if what != "step":
                    at, turned = now()
                    miss.append(float(np.linalg.norm(at[0] - target)))
                    twist.append(float(np.degrees(np.arccos(np.clip((np.trace(facing @ turned[0].T) - 1) / 2, -1, 1)))))

            got = reach(body, model, link, point, target, turn=facing if turn else None, each=note)
            body.reset()  # the way back is not what is being measured
            rows.append(
                dict(
                    link=link, joints=len(chain), away=float(np.linalg.norm(target - point)), miss=miss, twist=twist if turn else [],
                    seen=got.seen, blocked=got.blocked, expected=got.expected, undone=got.undone, arrived=got.arrived, things=got.things,
                )
            )
            text = " -> ".join(f"{m * 1e3:.2f}" for m in miss) + " mm"
            if turn:
                text += ", " + " -> ".join(f"{t:.2f}" for t in twist) + " deg"
            say(f"limb {link}: {text}" + (f", {got.blocked} ways blocked" if got.blocked else ""))
    return rows


def shown(body, model, chain, now, rng, whole=False):
    """A point the end of a limb can get to, and how the limb is turned there, found by sending it somewhere at random.

    With whole, the motor positions the point came from are returned as well.
    """
    for _ in range(50):
        pose = model.home.copy()
        pose[chain] += np.round(rng.uniform(model.lo[chain], model.hi[chain]))
        body.command(pose)
        arrived = np.abs(body.read() - pose[model.drive]).max() <= 1
        pose[chain] += rng.uniform(-0.5, 0.5, len(chain))  # a point has no reason to sit where whole ticks put the limb
        body.put(pose)
        at, turned = now()
        target, facing = at[0].copy(), turned[0].copy()
        body.reset()
        if arrived:
            break
    return (target, facing, pose) if whole else (target, facing)


def stage(rows, k, what="miss"):
    """Miss after k looks, metres. A reach that stopped early keeps its last miss."""
    return np.array([r[what][min(k, len(r[what]) - 1)] for r in rows])


def report(rows, size):
    mm = lambda v: f"{np.median(v) * 1e3:.2f} mm median, {np.percentile(v, 95) * 1e3:.2f} 95th, {v.max() * 1e3:.2f} worst"
    print(f"{len(rows)} reaches over {len({r['link'] for r in rows})} limbs, robot is {size:.2f} m across")
    for k, name in enumerate(("blind", "one look", "two looks")):
        v = stage(rows, k)
        print(f"{name:10} {mm(v)}  ({np.median(v) / size * 100:.3f} % of its size)")
        if rows[0]["twist"]:
            t = stage(rows, k, "twist")
            print(f"{'':10} {np.median(t):.2f} deg median, {np.percentile(t, 95):.2f} 95th, {t.max():.2f} worst")
    print(f"ways blocked: {sum(r['blocked'] for r in rows)}, corrections taken back: {sum(r['undone'] for r in rows)}")
    if any(r["things"] for r in rows):
        print(f"reaches where something that is not the robot was seen in the way: {sum(r['things'] > 0 for r in rows)}")


if __name__ == "__main__":
    turn = "turn" in sys.argv
    camera = next((CAMERAS[a] for a in sys.argv if a in CAMERAS), None)
    args = [a for a in sys.argv[1:] if a != "turn" and a not in CAMERAS]
    path = args[0]
    keep = Path(args[1]) if len(args) > 1 else None
    per_limb = int(args[2]) if len(args) > 2 else 10
    body = SimBody(path, camera=camera)
    if keep and keep.exists():
        model = Model.load(keep)
    else:
        model = Model(discover(body, say=print))
        if keep:
            model.save(keep)
    start = time.time()
    rows = trial(body, model, per_limb, say=print, turn=turn)
    report(rows, float(np.linalg.norm(model.cloud.max(0) - model.cloud.min(0))))
    print(f"{time.time() - start:.0f} s")
