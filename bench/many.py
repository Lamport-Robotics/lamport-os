"""Discovery on a batch of random bodies, one process per core.

    python bench/many.py 100
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")


def one(seed):
    from bench.bodies import random_body
    from bench.score import score
    from lamportos import discover
    from lamportos.sim import SimBody

    body = SimBody(random_body(seed), seed=seed)
    s = score(discover(body), body.truth())
    s["seed"] = seed
    return s


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    with ProcessPoolExecutor() as pool:
        runs = list(pool.map(one, range(count)))
    out = Path("bench/out")
    out.mkdir(exist_ok=True)
    (out / "many.json").write_text(json.dumps(runs, default=lambda x: bool(x) if isinstance(x, np.bool_) else float(x)))
    rows = [r for run in runs for r in run["rows"]]
    seen = [r for r in rows if r["seen"]]
    whole = sum(run["seen"] == run["motors"] == run["parent"] == run["kind"] for run in runs)
    get = lambda k: np.array([r[k] for r in seen if k in r])
    print(f"{count} bodies, {len(rows)} joints")
    print(f"whole skeleton right: {whole}/{count}")
    print(f"seen {len(seen)}/{len(rows)}, kind {sum(r['kind'] for r in seen)}, parent {sum(r['parent'] for r in seen)}")
    for k, unit in (("axis_deg", "deg"), ("axis_mm", "mm"), ("scale_pct", "%")):
        v = get(k)
        print(f"{k}: median {np.median(v):.2f} {unit}, 95th {np.percentile(v, 95):.2f}, worst {v.max():.2f}")
    print(f"looks per joint: {sum(run['looks'] for run in runs) / len(rows):.1f}")
    bad = [run["seed"] for run in runs if not run["seen"] == run["motors"] == run["parent"] == run["kind"]]
    print("not whole:", bad)
