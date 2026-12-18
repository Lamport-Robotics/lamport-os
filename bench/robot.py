"""Run discovery on one MuJoCo model and print how close it got.

    python bench/robot.py path/to/robot.xml [seed]
"""
import sys
import time

sys.path.insert(0, ".")
from bench.score import score
from lamportos import discover
from lamportos.sim import SimBody


def main(path, seed=0, loud=True):
    body = SimBody(path, seed=seed)
    start = time.time()
    skeleton = discover(body, say=print if loud else None)
    truth = body.truth()
    s = score(skeleton, truth)
    for r in s["rows"]:
        if not r["seen"]:
            print(f"{r['motor']:3} {r['name']:28} not seen")
            continue
        flags = "".join(c if r[k] else "-" for c, k in (("K", "kind"), ("P", "parent"), ("R", "range")))
        print(f"{r['motor']:3} {r['name']:28} {flags}  axis {r['axis_deg']:6.2f} deg {r.get('axis_mm', float('nan')):7.2f} mm  scale {r['scale_pct']:5.2f} %")
    print(
        f"{s['seen']}/{s['motors']} seen, kind {s['kind']}, parent {s['parent']}, range {s['range']} of {s['seen']}; "
        f"axis median {s['axis_deg']:.2f} deg / {s['axis_mm']:.2f} mm, scale {s['scale_pct']:.2f} %; "
        f"{s['looks']} looks, {time.time() - start:.1f} s"
    )
    return s


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
