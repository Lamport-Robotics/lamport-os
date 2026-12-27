"""Compare a discovered skeleton with the model it came from."""
import numpy as np


def parts(truth) -> list:
    """Every part a motor moves, as one joint seen from outside: what it does when its motor turns.

    A motor can move several parts. Each is listed with the motor that drives
    it. Where one such part rides on another that the same motor moves, what
    shows is the two motions together. Slides along a rail add up to one
    slide. Anything else is not one joint seen from outside, and is marked as
    such: it can only be found as what it is, a joint on the part that carries
    it, and "rides" says which part that is.
    """
    n = len(truth["name"])
    rows = [
        dict(id=i, motor=i, name=truth["name"][i], hinge=bool(truth["hinge"][i]), axis=np.asarray(truth["axis"][i]), point=np.asarray(truth["point"][i]),
             per_tick=float(truth["per_tick"][i]), parent=truth["parent"][i])
        for i in range(n)
    ] + [dict(id=n + k, **{key: a[key] for key in ("motor", "name", "hinge", "axis", "point", "per_tick", "parent")}) for k, a in enumerate(truth.get("also", []))]
    for r in rows:
        r["lo"], r["hi"] = sorted((truth["lo"][r["motor"]], truth["hi"][r["motor"]]))
        chain, up = [r], r["parent"]
        while up is not None and rows[up]["motor"] == r["motor"]:  # carried by another part of the same motor
            chain.append(rows[up])
            up = rows[up]["parent"]
        r["above"], r["one"] = up, True
        r["rides"] = r["parent"] if len(chain) > 1 else None
        if len(chain) > 1:
            if any(c["hinge"] for c in chain):
                r["one"] = False
            else:
                travel = sum(c["axis"] * c["per_tick"] for c in chain)
                r["flat"] = (travel / np.linalg.norm(travel), float(np.linalg.norm(travel)))
    for r in rows:
        r.setdefault("flat", (r["axis"], r["per_tick"]))
    return rows


def _cost(j, r, rides=False) -> float:
    """How unlike a found joint and a true part are. rides: the joint was found as riding on another part of its motor."""
    if (j.kind == "hinge") != r["hinge"]:
        return 1e6
    axis, per = (r["axis"], r["per_tick"]) if rides else r["flat"]
    out = float(np.degrees(np.arccos(np.clip(j.axis @ axis, -1, 1)))) + 100 * abs(np.log(j.per_tick / per))
    if r["hinge"]:
        off = r["point"] - j.point
        out += 1e3 * float(np.linalg.norm(off - (off @ j.axis) * j.axis))
    return out


def score(skeleton, truth) -> dict:
    true = parts(truth)
    drive = lambda j: j.motor if getattr(j, "drive", None) is None else j.drive
    # which found joint is which true part: within one motor, whichever is most alike
    match, taken = {}, set()
    by = {j.motor: j for j in skeleton.joints}
    rides = lambda j: j.parent in by and drive(by[j.parent]) == drive(j)  # hung on another part of its own motor: its numbers are its own joint's, not what shows from outside
    fits = lambda j, r: r["motor"] == drive(j) and (r["rides"] is not None if rides(j) else r["one"])
    pairs = sorted((_cost(j, r, rides(j)), j.motor, r["id"]) for j in skeleton.joints if j.seen for r in true if fits(j, r))
    for _, a, b in pairs:
        if a not in match and b not in taken:
            match[a], _ = b, taken.add(b)
    # a motor that was seen but looks like nothing it should is still that motor's answer
    for j in skeleton.joints:
        if j.seen and j.motor not in match and getattr(j, "drive", None) is None and j.motor not in taken:
            match[j.motor], _ = j.motor, taken.add(j.motor)
    found = {b: skeleton.joints[a] for a, b in match.items()}

    def above(r):
        """The nearest part up the chain that discovery saw at all."""
        p = r["above"]
        while p is not None and p not in found:
            p = true[p]["above"]
        return p

    rows = []
    for r in true:
        j = found.get(r["id"])
        row = dict(motor=r["motor"], name=r["name"], seen=j is not None, one=r["one"])
        if j is not None:
            axis, per = (r["axis"], r["per_tick"]) if rides(j) else r["flat"]
            row["kind"] = (j.kind == "hinge") == r["hinge"]
            row["parent"] = (None if j.parent is None else match.get(j.parent, -1)) == (r["rides"] if rides(j) else above(r))
            row["axis_deg"] = float(np.degrees(np.arccos(float(np.clip(j.axis @ axis, -1, 1)))))
            if r["hinge"] and j.kind == "hinge":
                off = r["point"] - j.point
                row["axis_mm"] = float(np.linalg.norm(off - (off @ j.axis) * j.axis) * 1e3)
            row["scale_pct"] = float(abs(j.per_tick / per - 1) * 100)
            span = r["hi"] - r["lo"]
            row["range"] = bool(abs(min(j.lo, j.hi) - r["lo"]) < 0.02 * span and abs(max(j.lo, j.hi) - r["hi"]) < 0.02 * span)
        rows.append(row)
    seen = [r for r in rows if r["seen"]]
    med = lambda k: float(np.median([r[k] for r in seen if k in r])) if any(k in r for r in seen) else float("nan")
    worst = lambda k: float(np.max([r[k] for r in seen if k in r])) if any(k in r for r in seen) else float("nan")
    return dict(
        rows=rows,
        motors=len(truth["name"]),
        parts=len(rows),
        extra=sum(j.seen and j.motor not in match for j in skeleton.joints),  # reported, and no such part
        seen=len(seen),
        kind=sum(r["kind"] for r in seen),
        parent=sum(r["parent"] for r in seen),
        range=sum(r["range"] for r in seen),
        axis_deg=med("axis_deg"), axis_deg_worst=worst("axis_deg"),
        axis_mm=med("axis_mm"), axis_mm_worst=worst("axis_mm"),
        scale_pct=med("scale_pct"), scale_pct_worst=worst("scale_pct"),
        looks=skeleton.looks,
    )
