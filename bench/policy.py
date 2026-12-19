"""One small policy, trained on one arm, run on the others with nothing changed.

    python bench/policy.py path/to/mujoco_menagerie models/ [train=franka_panda] [tries=4]

models/ holds what the zoo bench learned: one .npz per robot.

The policy is the kind the open robot models are: it is shown where the hand
is and where things are, and answers with how far to move the hand and
whether to shut it. Seven numbers through lamportos.Steer, none of them a
joint. It is a two-layer network, taught by showing it a hand-written rule
carrying a can on one robot. Then the same weights carry the can with arms
it has never driven. The can and the two shelves are sized and placed for
each hand, and each arm is first brought to a spot above its can by reach().
From there to letting go every move is the policy's.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from bench.carry import DOWN, scene  # noqa: E402
from lamportos.brain import Steer  # noqa: E402
from lamportos.model import Model  # noqa: E402
from lamportos.robot import Robot  # noqa: E402
from lamportos.sim import SimBody  # noqa: E402

STEP = 0.025  # metres the hand may be moved in one action
DEEP, HOVER = 0.015, 0.08  # how far below a thing's top the hand closes, and how far above things it travels


def rule(obs) -> np.ndarray:
    """The teacher. What it is shown: the can's top and the goal, both from the hand, and how far shut the hand is."""
    can, goal, shut = obs[:3], obs[3:6], obs[6]

    def to(v):
        far = np.linalg.norm(v)
        return v if far <= STEP else v * STEP / far

    def over(thing, held):
        """Get above a thing and come down on it: the move, or None once the hand is where it should close or open."""
        flat, low = np.linalg.norm(thing[:2]), thing[2] > -0.05
        stop = DEEP - (0.002 if held else 0)
        if low and flat > 0.02:
            return np.r_[0, 0, STEP]  # too far off to the side to be this low: up first
        if flat > 0.006:
            return to(np.r_[thing[:2], 0 if low else thing[2] + HOVER])
        if abs(thing[2] - stop) > 0.003:
            return to(np.r_[thing[:2], thing[2] - stop])
        return None

    if shut < 0.3:  # nothing in the hand yet: over the can, down, shut
        move = over(can, False)
        return np.r_[0, 0, 0, 1] if move is None else np.r_[move, 0]
    if can[2] > -0.045 and np.linalg.norm(can[:2]) < 0.06:
        return np.r_[0, 0, STEP, 1]  # still where it was picked up: lift it clear
    move = over(goal, True)
    return np.r_[0, 0, 0, 0] if move is None else np.r_[move, 1]


class Net:
    """Two layers of 64. Small enough to train here in a few seconds, with nothing but numpy."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        sizes = [7, 64, 64, 4]
        self.w = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:], strict=False)]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def _run(self, x):
        acts = [x * np.r_[np.full(6, 10.0), 1.0]]  # decimetres, so every input is about one
        for k, (w, b) in enumerate(zip(self.w, self.b, strict=True)):
            z = acts[-1] @ w + b
            acts.append(np.tanh(z) if k < len(self.w) - 1 else z)
        return acts

    def __call__(self, obs) -> np.ndarray:
        out = self._run(np.asarray(obs, float))[-1]
        return np.r_[out[:3] * STEP, float(out[3] > 0)]

    def fit(self, obs, want, steps=4000, rate=2e-3):
        """Plain Adam on all of it at once: squared error on the move, cross-entropy on the hand."""
        x, y = np.asarray(obs, float), np.asarray(want, float)
        move, shut = y[:, :3] / STEP, y[:, 3]
        params = self.w + self.b
        m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
        for t in range(1, steps + 1):
            acts = self._run(x)
            out = acts[-1]
            p = 1 / (1 + np.exp(-out[:, 3]))
            grad = np.c_[2 * (out[:, :3] - move), (p - shut)[:, None]] / len(x)
            gw, gb = [], []
            for k in range(len(self.w) - 1, -1, -1):
                gw.insert(0, acts[k].T @ grad)
                gb.insert(0, grad.sum(0))
                if k:
                    grad = (grad @ self.w[k].T) * (1 - acts[k] ** 2)
            for i, g in enumerate(gw + gb):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                params[i] -= rate * (m[i] / (1 - 0.9**t)) / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8)
        out = self._run(x)[-1]
        return float(np.mean((out[:, :3] - move) ** 2)), float(np.mean((out[:, 3] > 0) == (shut > 0.5)))

    def save(self, path):
        np.savez(path, **{f"w{k}": w for k, w in enumerate(self.w)}, **{f"b{k}": b for k, b in enumerate(self.b)})

    @classmethod
    def load(cls, path):
        self, data = cls(), np.load(path)
        self.w, self.b = [data[f"w{k}"] for k in range(3)], [data[f"b{k}"] for k in range(3)]
        return self


def episode(xml, model: Model, seed, brain, shake=0.0, keep=None, most=150):
    """One carry, every move chosen by brain. keep, if given, collects what it was shown and what the teacher would have done."""
    bot = Robot(None, model)
    hand = next((h for h in bot.hands if h.palm >= 0 and len(h.fingers) == 2), None)
    if hand is None:
        return None
    sc = scene(model, hand, seed, fits=model.wire(SimBody(xml)).fits, within=0.35)
    if sc is None:
        return dict(scene=False)
    rng = np.random.default_rng(1000 + seed)
    body = SimBody(xml, things=sc["things"])
    body.scatter(sc["places"])
    bot = Robot(body, model)
    steer = Steer(bot, most=STEP)
    limb = steer.limb
    seen = bot.look()
    if not seen:
        return dict(scene=True, saw=False)
    can = np.array(min(seen, key=lambda t: np.linalg.norm(np.array(t["top"]) - sc["top"]))["top"])
    goal = np.asarray(sc["goal"], float)
    bot.close(limb, 0)
    if not bot.reach(limb, can + np.r_[rng.uniform(-0.04, 0.04, 2), 0.10], point_along=DOWN).arrived:
        return dict(scene=True, saw=True, start=False)
    had, let_go, steps = False, False, 0
    for steps in range(1, most + 1):  # noqa: B007
        now = steer.see()
        obs = np.r_[can - now[:3], goal - now[:3], now[6]]
        act = np.asarray(brain(obs), float)
        if keep is not None:
            keep.append((obs, rule(obs)))
        if had and act[3] < 0.5:
            bot.close(limb, 0)  # it lets go: that is the end of it
            let_go = True
            break
        had |= now[6] >= 0.3
        steer.act(np.r_[act[:3] + rng.normal(0, shake, 3), 0, 0, 0, act[3]])
    bot.home()
    at = body.thing(2)
    want = goal - [0, 0, sc["tall"] / 2]
    off, up = float(np.linalg.norm((at - want)[:2])), float(at[2] - want[2])
    done = bool(let_go and off < 0.02 and abs(up) < 0.01 and 2 not in body.held())
    return dict(scene=True, saw=True, start=True, steps=steps, let_go=let_go, off=off, up=up, done=done)


def _shown(args):
    xml, path, seed = args
    keep = []
    episode(xml, Model.load(path), seed, rule, shake=0.002, keep=keep)
    return keep


def _tried(args):
    """The same scenes twice: once with the rule itself choosing every move, once with the net that was shown the rule on one arm."""
    name, xml, path, weights, tries = args
    net, start = Net.load(weights), time.time()
    rows = {}
    for who, brain in (("rule", rule), ("net", net)):
        rows[who] = [r for r in (episode(xml, Model.load(path), 100 + seed, brain) for seed in range(tries)) if r is not None]
    return name, rows, time.time() - start


def _why(rows) -> list:
    return [
        "no scene" if not r["scene"] else "not seen" if not r["saw"] else "not started" if not r["start"] else f"off {r['off'] * 1e3:.0f} mm, {r['up'] * 1e3:+.0f} high"
        for r in rows
        if not r.get("done")
    ]


if __name__ == "__main__":
    from bench.zoo import ZOO

    root, models = Path(sys.argv[1]), Path(sys.argv[2])
    opts = dict(a.split("=") for a in sys.argv[3:] if "=" in a)
    train, tries = opts.get("train", "franka_panda"), int(opts.get("tries", 4))
    out = Path(opts.get("out", "bench/out"))
    with ProcessPoolExecutor(int(opts.get("workers", 4))) as pool:
        shown = [row for rows in pool.map(_shown, [(str(root / ZOO[train]), str(models / f"{train}.npz"), s) for s in range(int(opts.get("shown", 40)))]) for row in rows]
        net = Net()
        err, right = net.fit([o for o, _ in shown], [w for _, w in shown])
        net.save(out / "policy.npz")
        print(f"shown {len(shown)} moves on {train}; after training the move is off by {np.sqrt(err) * STEP * 1e3:.2f} mm, the hand right {100 * right:.1f} % of the time")
        names = [n for n in ZOO if (models / f"{n}.npz").exists()]
        jobs = [(n, str(root / ZOO[n]), str(models / f"{n}.npz"), str(out / "policy.npz"), tries) for n in names]
        table = {}
        for name, both, took in pool.map(_tried, jobs):
            if not both["rule"]:
                continue  # no two-finger hand on an arm
            table[name] = both
            if not any(r["scene"] for r in both["rule"]):
                print(f"{name:18s} no place to try", flush=True)
                continue
            text = f"{name:18s} {'taught on' if name == train else 'never driven':12s}"
            for who, rows in both.items():
                done = sum(bool(r.get("done")) for r in rows)
                why = _why(rows)
                text += f" {who} carried {done} of {len(rows)}" + (f" {why}" if why else "") + ";"
            print(f"{text} {took:.0f} s", flush=True)
    (out / "policy.json").write_text(json.dumps(table))
    arms = {n: b for n, b in table.items() if any(r["scene"] for r in b["rule"])}
    for who in ("rule", "net"):
        done = [sum(bool(r.get("done")) for r in b[who]) for b in arms.values()]
        tries_ = [len(b[who]) for b in arms.values()]
        print(f"{who}: {sum(done)} of {sum(tries_)} carries on {len(arms)} arms, every one on {sum(d == t for d, t in zip(done, tries_, strict=True))} of them")

