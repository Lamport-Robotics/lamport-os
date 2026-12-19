"""Discovery on a batch of random bodies, one process per core.

    python bench/many.py 100
    python bench/many.py 100 reach          # also send every limb to points it is shown
    python bench/many.py 100 reach turn     # and ask it to arrive turned a given way
    python bench/many.py 100 reach stereo   # all of it with the cameras in lamportos.sim.STEREO
    python bench/many.py 100 reach handheld # or with that camera put down afresh for every look
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")


def one(seed, reach=False, turn=False, camera=None):
    from bench.bodies import random_body
    from bench.reach import trial
    from bench.score import score
    from lamportos import discover
    from lamportos.model import Model
    from lamportos.sim import CAMERAS, SimBody

    body = SimBody(random_body(seed), seed=seed, camera=CAMERAS.get(camera))
    notes = []
    skeleton = discover(body, say=notes.append)
    truth = body.truth()
    s = score(skeleton, truth)
    s["seed"] = seed
    s["mended"] = [n for n in notes if "rides on" in n or "axis taken" in n]
    s["proved"] = sum(j.seen and j.proved for j in skeleton.joints)
    # a joint that was left out: was it really wrong?
    kept, s["left"] = {j.motor for j in skeleton.joints if j.seen}, []
    for j in skeleton.joints:
        if j.why:
            if j.motor >= len(truth["parent"]):
                # a second part it took a motor to move. On these bodies one motor moves one joint: there is no such part
                s["left"].append(dict(motor=j.motor, wrong=True, made_up=True))
                continue
            up = truth["parent"][j.motor]
            while up is not None and up not in kept and up != j.parent:
                up = truth["parent"][up]
            off = float(np.degrees(np.arccos(np.clip(j.axis @ truth["axis"][j.motor], -1, 1))))
            s["left"].append(dict(motor=j.motor, wrong=bool(j.parent != up or off > 3)))
    if reach:
        model = Model(skeleton)
        s["size"] = float(np.linalg.norm(model.cloud.max(0) - model.cloud.min(0)))
        s["reach"] = trial(body, model, per_limb=4, seed=seed, turn=turn)
    return s


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    reach, turn = "reach" in sys.argv[2:], "turn" in sys.argv[2:]
    camera = next((a for a in sys.argv[2:] if a in ("stereo", "handheld")), None)
    with ProcessPoolExecutor() as pool:
        runs = list(pool.map(one, range(count), [reach] * count, [turn] * count, [camera] * count))
    out = Path("bench/out")
    out.mkdir(exist_ok=True)
    name = "many" + ("_turn" if turn else "") + (f"_{camera}" if camera else "")
    (out / f"{name}.json").write_text(json.dumps(runs, default=lambda x: bool(x) if isinstance(x, np.bool_) else float(x)))
    rows = [r for run in runs for r in run["rows"]]
    seen = [r for r in rows if r["seen"]]
    right = lambda run: run["seen"] == run["motors"] == run["parent"] == run["kind"] and not run["extra"]
    get = lambda k: np.array([r[k] for r in seen if k in r])
    print(f"{count} bodies, {len(rows)} joints")
    print(f"whole skeleton right: {sum(right(run) for run in runs)}/{count}")
    print(f"seen {len(seen)}/{len(rows)}, kind {sum(r['kind'] for r in seen)}, parent {sum(r['parent'] for r in seen)}")
    for k, unit in (("axis_deg", "deg"), ("axis_mm", "mm"), ("scale_pct", "%")):
        v = get(k)
        print(f"{k}: median {np.median(v):.2f} {unit}, 95th {np.percentile(v, 95):.2f}, worst {v.max():.2f}")
    print(f"looks per joint: {sum(run['looks'] for run in runs) / len(rows):.1f}")
    print("not whole:", [run["seed"] for run in runs if not right(run)])
    # what the check in other poses did
    left = [(run["seed"], j["motor"], j["wrong"]) for run in runs for j in run["left"]]
    wrong = [(run["seed"], r["motor"]) for run in runs for r in run["rows"] if r["seen"] and not (r["parent"] and r["kind"] and r["axis_deg"] <= 3)]
    print(f"held in other poses: {sum(run['proved'] for run in runs)} of {len(seen)} joints")
    print(f"mended: {sum(len(run['mended']) for run in runs)}, in bodies {[run['seed'] for run in runs if run['mended']]}")
    print(f"left out: {len(left)}, of which really wrong {sum(w for *_, w in left)}: {left}")
    made_up = sum(j.get("made_up", False) for run in runs for j in run["left"])
    print(f"parts reported that are not there: {sum(run['extra'] for run in runs)}; taken for a second part on a motor and then left out: {made_up}")
    print(f"still wrong and not noticed (parent, kind, or axis over 3 deg): {len(wrong)}: {wrong}")
    if reach:
        from bench.reach import stage

        rows = [r for run in runs for r in run["reach"]]
        whole_ones = [r for run in runs if right(run) for r in run["reach"]]
        size = np.median([run["size"] for run in runs])
        print(f"{len(rows)} reaches, bodies about {size:.2f} m across")
        for name, some in (("all bodies", rows), ("bodies with the whole skeleton right", whole_ones)):
            print(name)
            for k, label in enumerate(("blind", "one look", "two looks")):
                v = stage(some, k) * 1e3
                text = f"  {label:10} {np.median(v):.2f} mm median, {np.percentile(v, 95):.2f} 95th, {v.max():.2f} worst, {int((v > 2).sum())} over 2 mm"
                if turn:
                    t = stage(some, k, "twist")
                    text += f"; {np.median(t):.2f} deg median, {np.percentile(t, 95):.2f} 95th, {t.max():.2f} worst"
                print(text)
        one_look, blind = stage(rows, 1), stage(rows, 0)
        print(f"a look made it worse by more than 0.5 mm: {int((one_look > blind + 5e-4).sum())}")
        far = [(run["seed"], r["link"], round(r["miss"][min(1, len(r["miss"]) - 1)] * 1e3, 1), r["blocked"]) for run in runs for r in run["reach"] if r["miss"][min(1, len(r["miss"]) - 1)] > 0.002]
        print(f"over 2 mm after one look (seed, limb, mm, ways blocked): {far}")
        print(f"ways blocked: {sum(r['blocked'] for r in rows)}, corrections taken back: {sum(r['undone'] for r in rows)}, saw something in the way: {sum(r['things'] > 0 for r in rows)}")
