"""Compare a discovered skeleton with the model it came from."""
import numpy as np


def score(skeleton, truth) -> dict:
    rows = []
    found = {j.motor for j in skeleton.joints if j.seen}

    def above(i):
        """The nearest joint up the chain that discovery saw at all."""
        p = truth["parent"][i]
        while p is not None and p not in found:
            p = truth["parent"][p]
        return p

    for j in skeleton.joints:
        i = j.motor
        row = dict(motor=i, name=truth["name"][i], seen=j.seen)
        if j.seen:
            hinge = bool(truth["hinge"][i])
            row["kind"] = (j.kind == "hinge") == hinge
            row["parent"] = j.parent == above(i)
            cos = float(np.clip(j.axis @ truth["axis"][i], -1, 1))
            row["axis_deg"] = float(np.degrees(np.arccos(cos)))
            if hinge and j.kind == "hinge":
                off = truth["point"][i] - j.point
                row["axis_mm"] = float(np.linalg.norm(off - (off @ j.axis) * j.axis) * 1e3)
            row["scale_pct"] = float(abs(j.per_tick / truth["per_tick"][i] - 1) * 100)
            lo, hi = sorted((truth["lo"][i], truth["hi"][i]))
            span = hi - lo
            row["range"] = bool(abs(j.lo - lo) < 0.02 * span and abs(j.hi - hi) < 0.02 * span)
        rows.append(row)
    seen = [r for r in rows if r["seen"]]
    med = lambda k: float(np.median([r[k] for r in seen if k in r])) if any(k in r for r in seen) else float("nan")
    worst = lambda k: float(np.max([r[k] for r in seen if k in r])) if any(k in r for r in seen) else float("nan")
    return dict(
        rows=rows,
        motors=len(rows),
        seen=len(seen),
        kind=sum(r["kind"] for r in seen),
        parent=sum(r["parent"] for r in seen),
        range=sum(r["range"] for r in seen),
        axis_deg=med("axis_deg"), axis_deg_worst=worst("axis_deg"),
        axis_mm=med("axis_mm"), axis_mm_worst=worst("axis_mm"),
        scale_pct=med("scale_pct"), scale_pct_worst=worst("scale_pct"),
        looks=skeleton.looks,
    )
