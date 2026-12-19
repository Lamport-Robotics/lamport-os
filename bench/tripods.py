"""A few depth cameras on stands, and nobody says where they stand.

    python bench/tripods.py path/to/robot.xml [cameras] [pixels] [room] [reach]

The simulated rig the other benches use looks from twenty sides and moves in
for a close look. Here two or three cameras are put down once round the
robot, each gives what it sees in a frame of its own, and that is all there
is. The robot is moved, the cameras are placed from what its joints did
(lamportos/cameras.py), and it is then learned through them. With `room`
there is a floor under the robot and a wall behind it as well. With `reach`
its limbs are then sent to points they are shown, as in bench/reach.py, and
what a look there can do is what these cameras see from where they stand.

The frame all of it comes out in is the first camera's own, and a camera
here reads every depth a little long or short. So the score lays that frame
over the simulator's by where the first camera really stands and by how long
it reads: a point is then scored where that camera would show it. Both are
used for the score and nothing else.
"""
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from bench.reach import stage, trial
from bench.score import score
from lamportos import discover
from lamportos.cameras import Joined, Rig
from lamportos.geometry import apply, inverse
from lamportos.model import Model
from lamportos.sim import TRIPODS, SimBody


def stood(path, cameras=3, pixels=640, room=False, seed=3) -> SimBody:
    """The robot with its cameras on stands. With room, on a floor 20 mm under its lowest point, a wall three of its radii behind."""
    if not room:
        return SimBody(path, seed=seed, cameras=cameras, pixels=pixels, camera=TRIPODS)
    seen = SimBody(path).see()
    middle, far = (seen.max(0) + seen.min(0)) / 2, float(np.linalg.norm(seen.max(0) - seen.min(0))) / 2
    slabs = [dict(box=[4 * far, 4 * far, 0.005]), dict(box=[0.005, 4 * far, 2 * far])]
    body = SimBody(path, seed=seed, cameras=cameras, pixels=pixels, camera=TRIPODS, things=slabs)
    body.scatter([[middle[0], middle[1], seen[:, 2].min() - 0.025], [middle[0] - 3 * far, middle[1], middle[2]]])
    body.reset()
    return body


class Scored:
    """What the rig sees, given in the simulator's frame so that it can be scored there. A change of frame and nothing else."""

    still = True

    def __init__(self, rig, first, eye):
        self._rig, self._in, self._out, self._long = rig, inverse(rig.at[first]), eye.truth, eye.long

    def to_sim(self, points) -> np.ndarray:
        """Where the simulator has what the rig has at these points: through the first camera, with its depths put right."""
        return apply(self._out, apply(self._in, points) / self._long)

    def see(self, centre=None, radius=None) -> np.ndarray:
        if centre is not None:
            centre = apply(inverse(self._in), apply(inverse(self._out), np.asarray(centre, float)[None]) * self._long)[0]
            radius = radius * self._long
        return self.to_sim(self._rig.see(centre, radius))


class Through:
    """The simulated robot with the rig for eyes: everything but see() is the simulator's own."""

    def __init__(self, body, eyes):
        self._body, self.see, self.still = body, eyes.see, eyes.still

    def __getattr__(self, name):
        return getattr(self._body, name)


def run(path, cameras=3, pixels=640, room=False, reach=0, say=print) -> dict:
    body = stood(path, cameras, pixels, room)
    eyes, looks, start = body.eyes(), [0], time.time()
    for eye in eyes:
        eye.look = lambda look=eye.look: (looks.__setitem__(0, looks[0] + 1), look())[1]
    rig = Rig(eyes)
    rig.place(body, say=lambda line: say("    " + line))
    first = rig.used.index(True)
    scored = Scored(rig, first, eyes[first])
    to_sim = eyes[first].truth @ inverse(rig.at[first])
    out = dict(cameras=cameras, used=int(sum(rig.used)), place_looks=looks[0] // cameras, place_s=time.time() - start, deg=[], mm=[], apart=[])
    middle = rig.ball[0]
    for c, eye in enumerate(eyes):
        if rig.used[c] and c != first:
            off = inverse(eye.truth) @ to_sim @ rig.at[c]  # where it was put, seen from where it is
            out["deg"].append(float(np.degrees(np.arccos(np.clip((np.trace(off[:3, :3]) - 1) / 2, -1, 1)))))
            there = apply(inverse(rig.at[c]), middle[None])  # the middle of the robot, as that camera has it
            out["mm"].append(float(np.linalg.norm(apply(to_sim @ rig.at[c], there) - apply(eye.truth, there)) * 1e3))
            # and how far the rig puts that from where the thing this camera saw there really is
            out["apart"].append(float(np.linalg.norm(scored.to_sim(middle[None]) - apply(eye.truth, there / eye.long)) * 1e3))
    if rig.floor is not None:
        out["up_deg"] = float(np.degrees(np.arccos(np.clip(to_sim[2, 2], -1, 1))))
    body.reset()
    began = time.time()
    skeleton = discover(Joined(body, scored), say=None)
    found = score(skeleton, body.truth())
    out.update({k: found[k] for k in ("motors", "seen", "kind", "parent", "extra", "axis_deg", "axis_deg_worst", "axis_mm", "axis_mm_worst", "looks")})
    out["learn_s"] = time.time() - began
    if reach:
        body.reset()
        rows = trial(Through(body, scored), Model(skeleton), per_limb=reach, seed=0)
        out["reaches"], out["limbs"] = len(rows), len({r["link"] for r in rows})
        out["miss"] = [[float(np.median(v)), float(np.percentile(v, 95)), float(v.max())] for v in (stage(rows, k) * 1e3 for k in range(3))]
    return out


def told(r) -> str:
    placed = ", ".join(f"{d:.2f} deg and {m:.1f} mm" for d, m in zip(r["deg"], r["mm"], strict=True)) or "there is only the one"
    lines = [
        f"{r['used']} of {r['cameras']} cameras placed, {r['place_looks']} looks. Off from where they really stand: {placed}",
        "the middle of the robot as each has it, from where it really is: " + (", ".join(f"{a:.1f} mm" for a in r["apart"]) or "there is only the one"),
        f"joints seen {r['seen']} of {r['motors']}, right kind {r['kind']}, right parent {r['parent']}, parts that are not there {r['extra']}",
        f"axis direction off {r['axis_deg']:.2f} deg median, {r['axis_deg_worst']:.2f} worst. axis position off {r['axis_mm']:.2f} mm median, {r['axis_mm_worst']:.2f} worst",
        f"{r['looks']} looks to learn it. {r['place_s']:.0f} s and {r['learn_s']:.0f} s of this computer's time",
    ]
    if "up_deg" in r:
        lines.insert(1, f"up taken from the floor: {r['up_deg']:.2f} deg off")
    if "miss" in r:
        lines.append(f"{r['reaches']} reaches over {r['limbs']} limbs, mm median, 95th, worst")
        lines += [f"  {name:10} {m:.2f}, {p:.2f}, {w:.2f}" for name, (m, p, w) in zip(("blind", "one look", "two looks"), r["miss"], strict=True)]
    return "\n".join(lines)


if __name__ == "__main__":
    path = sys.argv[1]
    if path == "arm":
        sys.path.insert(0, "tests")
        from arm import ARM as path
    numbers = [int(a) for a in sys.argv[2:] if a.isdigit()]
    print(told(run(path, *numbers[:2], room="room" in sys.argv, reach=10 if "reach" in sys.argv else 0)), flush=True)
