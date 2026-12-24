"""Learn an arm through the one depth camera it carries, and send that camera places.

    MENAGERIE=path/to/mujoco_menagerie python bench/aboard.py [robot ...] [poses] [close]

The robot stands in a room: a table or a floor under it, walls, and boxes and
cans about, out of its reach. The camera is lamportos.sim.STEREO, screwed to
the last part before the fingers, where the maker's model puts one or else
beside the flange, looking the way the hand points. It is all the robot has.
Nothing says where on it the camera sits. With close it is lamportos.sim.CLOSE,
which reads down to 7 cm and so has the hand in its picture as well.

Scored are the joints against the simulator's, seen from the camera as it
stood at the start, and then the camera's place: it is sent to points and
the simulator says where it ended up.
"""
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, ".")
from bench.score import score
from lamportos.aboard import Aboard
from lamportos.discover import Joint, Skeleton
from lamportos.geometry import apply, inverse
from lamportos.reach import reach
from lamportos.sim import CLOSE, SimBody

MODELS = Path(os.environ.get("MENAGERIE", "mujoco_menagerie"))  # a copy of MuJoCo Menagerie
# the model, the part the camera is screwed to, where on it, which way it looks and which way its picture is down.
# "cam" takes the place from a camera the maker's model already has
ARMS = {
    "Unitree Z1": ("unitree_z1/z1_gripper.xml", "link06", (0.06, 0, 0.07), (1, 0, -0.35), (0, 0, -1)),
    "UR5e": ("universal_robots_ur5e/ur5e.xml", "wrist_3_link", (0.08, 0.09, 0), (0, 1, 0), (1, 0, 0)),
    "UR10e": ("universal_robots_ur10e/ur10e.xml", "wrist_3_link", (0.08, 0.09, 0), (0, 1, 0), (1, 0, 0)),
    "KUKA iiwa 14": ("kuka_iiwa_14/iiwa14.xml", "link7", (0.08, 0, 0.05), (0, 0, 1), (1, 0, 0)),
    "Flexiv Rizon 4": ("flexiv_rizon4/flexiv_rizon4.xml", "link7", (0.09, 0, 0.09), (0, 0, 1), (1, 0, 0)),
    "Franka Panda": ("franka_emika_panda/panda.xml", "link7", (0.09, 0, 0.12), (0, 0, 1), (1, 0, 0)),
    "UFactory xArm 7, no hand": ("ufactory_xarm7/xarm7_nohand.xml", "link7", (0.08, 0, 0.01), (0, 0, 1), (1, 0, 0)),
    "UFactory Lite 6": ("ufactory_lite6/lite6_gripper_wide.xml", "link6", (0.08, 0, 0.01), (0, 0, 1), (1, 0, 0)),
    "SO-101": ("robotstudio_so101/so101.xml", "cam", "wrist_cam"),
    "Kinova Gen3": ("kinova_gen3/gen3.xml", "cam", "wrist"),
    "ARX L5": ("arx_l5/arx_l5.xml", "cam", "wrist_cam"),
}


def room(path, seed=0):
    """What stands about: a slab under the robot, four walls, and things out of its reach. Sizes, and places."""
    plain = SimBody(path)
    low, (middle, far) = float(plain.see()[:, 2].min()), plain._whole
    rng, x, y = np.random.default_rng(seed), *middle[:2]
    out = 1.3 * far + 0.9
    sizes = [dict(box=[4, 4, 0.02])] + [dict(box=[0.02, 4, 1.5]), dict(box=[4, 0.02, 1.5])] * 2
    places = [[x, y, low - 0.025], [x + out, y, low + 1.2], [x, y + out, low + 1.2], [x - out, y, low + 1.2], [x, y - out, low + 1.2]]
    for k in range(22):
        a, r = 2 * np.pi * (k + rng.uniform(-0.3, 0.3)) / 22, rng.uniform(0.62, 0.92) * out
        if k % 3 == 2:
            size = [rng.uniform(0.04, 0.1), rng.uniform(0.08, 0.35)]
            sizes.append(dict(can=size))
            places.append([x + r * np.cos(a), y + r * np.sin(a), low + size[1]])
        else:
            size = [*rng.uniform(0.05, 0.16, 2), rng.uniform(0.06, 0.5)]
            half = rng.uniform(0, np.pi) / 2
            sizes.append(dict(box=size))
            places.append([x + r * np.cos(a), y + r * np.sin(a), low + size[2], np.cos(half), 0, 0, np.sin(half)])
    return sizes, places


def stood(where, seed=3, bare=False, camera=None):
    """The robot in its room and the camera on it."""
    path, part, *seat = where
    path = path if str(path).lstrip().startswith("<") else str(MODELS / path)
    sizes, places = room(path)
    if bare:  # a floor and nothing else
        sizes, places = sizes[:1], places[:1]
    body = SimBody(path, seed=seed, things=sizes)
    body.scatter(places)
    body.reset()
    if part == "cam":
        m = body._m
        c = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, seat[0])
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.cam_quat[c])
        R = R.reshape(3, 3)  # MuJoCo's cameras look down their own -z, with y up
        part, (at, ahead, down) = m.body(m.cam_bodyid[c]).name, (m.cam_pos[c], -R[:, 2], -R[:, 1])
        # the model's camera can sit inside the shape of its own housing: bring it forward until that is not all it sees
        out = [body.aboard(part, at + k * 0.01 * ahead, ahead, down, camera) for k in range(9)]
        sees = [len(eye.look()) for eye in out]
        return body, next(eye for eye, n in zip(out, sees, strict=True) if n >= 0.6 * max(sees))
    return body, body.aboard(part, *seat, camera=camera)


def compared(model, truth, start, long) -> dict:
    """The joints next to the simulator's, laid over it by where the camera really stood at the start and how long it reads."""
    to_sim = start @ np.diag([1 / long, 1 / long, 1 / long, 1]) @ inverse(model.eye["at"])
    joints = []
    for k in range(len(model.known)):
        j = Joint(k, drive=None if model.drive[k] == k else int(model.drive[k]))
        if model.known[k]:
            j.seen, j.kind = True, "hinge" if model.hinge[k] else "slider"
            j.axis, j.point = start[:3, :3] @ model.eye["at"][:3, :3].T @ model.axis[k], apply(to_sim, model.point[k][None])[0]
            j.per_tick, j.lo, j.hi = model.per_tick[k] / (1 if model.hinge[k] else long), model.lo[k], model.hi[k]
            j.parent = None if model.parent[k] < 0 else int(model.parent[k])
        joints.append(j)
    return score(Skeleton(joints, model.cloud, model.grain), truth), to_sim


def sent(body, eye, seen, model, to_sim, count, seed=0) -> tuple:
    """Send the camera to points it could be at, and measure where it got to: before any look, after one, after two."""
    rng, rows, stopped = np.random.default_rng(seed), [], 0
    link = int(model.eye["link"])
    chain, point = model.motors(link), model.eye["at"][:3, 3]
    where = lambda: apply(inverse(to_sim), eye.truth[:3, 3][None])[0]
    wired = model.wire(seen)
    for _ in range(count):
        for _ in range(50):
            pose = model.home.copy()
            pose[chain] += np.round(rng.uniform(model.lo[chain], model.hi[chain]) * 0.7)
            wired.command(pose)
            if np.abs(wired.read() - pose[model.drive]).max() <= 1:
                break
        target = where()
        body.reset()
        miss = []
        got = reach(seen, model, link, point, target, each=lambda what, miss=miss, target=target: what != "step" and miss.append(float(np.linalg.norm(where() - target))))
        stopped += not got.arrived
        if got.arrived:
            rows.append(miss + miss[-1:] * (3 - len(miss)))
        body.reset()
    return np.array(rows) * 1e3, stopped


def run(name, where, poses=0, say=print, camera=None) -> dict:
    body, eye = stood(where, camera=camera)
    seen, start, began = Aboard(body, eye.look), eye.truth.copy(), time.time()
    model = seen.learn(say)
    took = time.time() - began
    body.reset()
    out, to_sim = compared(model, body.truth(), start, eye.long)
    out.update(name=name, minutes=model.clock["minutes"], looks=model.clock["looks"], took=took, floor=bool(np.isfinite(model.eye["floor"])))
    out["model"] = model
    if poses:
        out["miss"], out["stopped"] = sent(body, eye, seen, model, to_sim, poses)
    return out


if __name__ == "__main__":
    close = "close" in sys.argv
    asked = [a for a in sys.argv[1:] if not a.isdigit() and a != "close"]
    poses = next((int(a) for a in sys.argv[1:] if a.isdigit()), 0)
    for name in asked or ARMS:
        name = next(k for k in ARMS if name.lower() in k.lower())
        r = run(name, ARMS[name], poses, say=(lambda line: print("   ", line, flush=True)), camera=CLOSE if close else None)
        print(f"{name}: {r['seen']} of {r['parts']} parts, kind {r['kind']}, parent {r['parent']}, extra {r['extra']}, axis {r['axis_deg']:.2f} deg ({r['axis_deg_worst']:.2f}), line {r['axis_mm']:.2f} mm ({r['axis_mm_worst']:.2f}), tick {r['scale_pct']:.2f} % ({r['scale_pct_worst']:.2f}), {r['minutes']:.0f} min, {r['looks']} looks, {r['took']:.0f} s here")
        print("    not found:", [row["name"] for row in r["rows"] if not row["seen"]])
        if poses:
            v = r["miss"]
            print("    sent to %d places, %d not got to. mm median (95th, worst):" % (poses, r["stopped"]), ", ".join(f"{np.median(c):.2f} ({np.percentile(c, 95):.2f}, {c.max():.2f})" for c in v.T), flush=True)
