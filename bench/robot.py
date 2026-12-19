"""Run discovery on one MuJoCo model and print how close it got.

    python bench/robot.py path/to/robot.xml [seed] [stereo | handheld]
"""
import sys
import time

sys.path.insert(0, ".")
from bench.score import score
from lamportos import discover
from lamportos.sim import CAMERAS, SimBody


def main(path, seed=0, loud=True, camera=None):
    body = SimBody(path, seed=seed, camera=camera)
    start = time.time()
    skeleton = discover(body, say=print if loud else None)
    truth = body.truth()
    s = score(skeleton, truth)
    for r in s["rows"]:
        if not r["seen"]:
            why = skeleton.joints[r["motor"]].why
            print(f"{r['motor']:3} {r['name']:28} " + (f"left out: {why}" if why else "not seen"))
            continue
        flags = "".join(c if r[k] else "-" for c, k in (("K", "kind"), ("P", "parent"), ("R", "range")))
        print(f"{r['motor']:3} {r['name']:28} {flags}  axis {r['axis_deg']:6.2f} deg {r.get('axis_mm', float('nan')):7.2f} mm  scale {r['scale_pct']:5.2f} %")
    print(
        (f"{s['motors']} motors moving {s['parts']} parts: " if s["parts"] != s["motors"] else "")
        + f"{s['seen']}/{s['parts']} seen, kind {s['kind']}, parent {s['parent']}, range {s['range']} of {s['seen']}"
        + (f", {s['extra']} that are not there" if s["extra"] else "") + "; "
        f"axis median {s['axis_deg']:.2f} deg / {s['axis_mm']:.2f} mm, scale {s['scale_pct']:.2f} %; "
        f"{s['looks']} looks, {time.time() - start:.1f} s"
    )
    proved = sum(j.seen and j.proved for j in skeleton.joints)
    print(f"{proved} of {s['seen']} joints did what the skeleton says in other poses, {sum(bool(j.why) for j in skeleton.joints)} left out")
    return s


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a not in CAMERAS]
    main(args[0], int(args[1]) if len(args) > 1 else 0, camera=next((CAMERAS[a] for a in sys.argv if a in CAMERAS), None))
