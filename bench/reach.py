"""Ask a learned model to put the end of every limb on points in space, and measure the miss.

    python bench/reach.py path/to/robot.xml [model.npz] [targets per limb]

Targets come from poses the reach is never told about: the limb is sent
somewhere at random, the simulator says where its end really is, and the robot
goes back to the start pose. Then it gets that point and nothing else. A pose
the limb could not get to without running into the robot is drawn again.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from lamportos import discover
from lamportos.model import Model
from lamportos.reach import reach
from lamportos.sim import SimBody


def trial(body, model, per_limb=10, seed=0, say=None) -> list:
    say = say or (lambda *_: None)
    rng, rows = np.random.default_rng(seed), []
    body.reset()
    for link, point in model.tips():
        chain = model.chain(link)
        now = body.follow(point)  # the answer sheet: where that point really is
        for _ in range(per_limb):
            target = shown(body, model, chain, now, rng)
            miss = []
            note = lambda what: what != "step" and miss.append(float(np.linalg.norm(now()[0] - target)))  # noqa: B023
            got = reach(body, model, link, point, target, each=note)
            body.reset()  # the way back is not what is being measured
            rows.append(dict(link=link, joints=len(chain), away=float(np.linalg.norm(target - point)), miss=miss, seen=got.seen, blocked=got.blocked, expected=got.expected))
            say(f"limb {link}: {' -> '.join(f'{m * 1e3:.2f}' for m in miss)} mm" + (f", {got.blocked} ways blocked" if got.blocked else ""))
    return rows


def shown(body, model, chain, now, rng):
    """A point the end of a limb can get to, found by sending the limb somewhere at random."""
    for _ in range(50):
        pose = model.home.copy()
        pose[chain] += np.round(rng.uniform(model.lo[chain], model.hi[chain]))
        body.command(pose)
        arrived, target = np.abs(body.read() - pose).max() <= 1, now()[0].copy()
        body.reset()
        if arrived:
            break
    return target


def stage(rows, k):
    """Miss after k looks, metres. A reach that stopped early keeps its last miss."""
    return np.array([r["miss"][min(k, len(r["miss"]) - 1)] for r in rows])


def report(rows, size):
    mm = lambda v: f"{np.median(v) * 1e3:.2f} mm median, {np.percentile(v, 95) * 1e3:.2f} 95th, {v.max() * 1e3:.2f} worst"
    print(f"{len(rows)} reaches over {len({r['link'] for r in rows})} limbs, robot is {size:.2f} m across")
    for k, name in enumerate(("blind", "one look", "two looks")):
        v = stage(rows, k)
        print(f"{name:10} {mm(v)}  ({np.median(v) / size * 100:.3f} % of its size)")
    print(f"ways blocked: {sum(r['blocked'] for r in rows)}")


if __name__ == "__main__":
    path = sys.argv[1]
    keep = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    per_limb = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    body = SimBody(path)
    if keep and keep.exists():
        model = Model.load(keep)
    else:
        model = Model(discover(body, say=print))
        if keep:
            model.save(keep)
    start = time.time()
    rows = trial(body, model, per_limb, say=print)
    report(rows, float(np.linalg.norm(model.cloud.max(0) - model.cloud.min(0))))
    print(f"{time.time() - start:.0f} s")
