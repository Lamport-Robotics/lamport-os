"""Which ends of the robot can close on something.

Nobody says where a gripper is. But the model has every part's surface and
knows how the joints move it, so it can try on paper. Two ends that hang on
the same part, and that the few joints between them and that part can bring
together, are fingers, and the part is their palm. An end on a single joint
that closes against the part it hangs on is a finger too, with that part for
the other jaw.

This is geometry and nothing more. Four legs that can touch under a trunk
come out as a hand as well, because on paper they are one.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .geometry import apply
from .model import Model

MOST = 5  # joints in a finger. More than that and it is an arm


@dataclass
class Hand:
    palm: int  # the link the fingers hang on, -1 for the base
    fingers: list  # the links at their ends. A hand with one finger closes it against the palm
    joints: list  # every motor between the palm and those ends
    open: np.ndarray  # where those motors are with the hand open, in ticks
    shut: np.ndarray  # and with the fingers brought together, as far as the model can tell
    centre: np.ndarray  # the spot where the fingers meet, as it lay in the start pose, riding on the palm
    across: np.ndarray  # the direction they close along
    along: np.ndarray  # the direction out of the hand: from the palm to that spot, square to across
    width: float  # metres between the fingers when open

    def to_dict(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}


def _motors(model: Model, joints) -> list:
    """The motors behind some joints, each once."""
    return list(dict.fromkeys(int(model.drive[j]) for j in joints))


def hands(model: Model) -> list:
    ends = [link for link, _ in model.tips()]
    chains = {e: model.chain(e) for e in ends}
    pairs = {}
    for i, a in enumerate(ends):
        for b in ends[i + 1 :]:
            n = next((k for k, (x, y) in enumerate(zip(chains[a], chains[b], strict=False)) if x != y), 0)
            fa, fb = chains[a][n:], chains[b][n:]
            if not (0 < len(fa) <= MOST and 0 < len(fb) <= MOST):
                continue
            turned = _motors(model, fa + fb)  # one motor, if it moves both fingers
            pa, pb = _patch(model, a), _patch(model, b)
            got = _meet(model, a, pa, b, pb, turned) or _meet(model, a, *_closing(model, a, pa, b, pb, turned), turned)
            if got:
                pairs.setdefault(chains[a][n - 1] if n else -1, []).append(((a, b), turned, got))
    out, fingers = [], set()
    for palm, found in pairs.items():
        out.append(_hand(model, palm, found))
        fingers |= set(out[-1].fingers)
    for a in ends:
        # one jaw that moves, against one that is part of what it hangs on
        palm = chains[a][-2] if len(chains[a]) > 1 else -1
        mine, other = model.cloud[model.link == a].astype(float), model.cloud[model.link == palm].astype(float)
        seam = _seam(model, a, palm)
        if a in fingers or len(mine) < 20 or len(other) < 20 or seam is None:
            continue
        # the tip of the jaw, against what the other part has away from the joint. It has to open
        # wide for its length: a part that only brushes past its neighbour as it turns is no jaw
        out_ = np.linalg.norm(mine - seam, axis=1)
        there = other[np.linalg.norm(other - seam, axis=1) > 0.25 * out_.max()]
        got = _meet(model, a, _some(mine[out_ >= 0.75 * out_.max()]), palm, _some(there, 600), _motors(model, chains[a][-1:]))
        if not got or got["wide"] < 0.3 * out_.max():
            continue
        # A jaw is stopped by what it closes on, so it is shut at one end of its travel. A part that
        # comes close to another half way round and goes on is passing by.
        j = int(model.drive[chains[a][-1]])
        lo, hi = model.home[j] + np.ceil(model.lo[j]), model.home[j] + np.floor(model.hi[j])
        if min(got["shut"][0] - lo, hi - got["shut"][0]) > 0.15 * (hi - lo):
            continue
        # A knee folds the same way. But the shin comes down on the thigh between the thigh's two
        # joints, and a jaw closes on something further out than the joint it turns on.
        root = _seam(model, palm, chains[a][-3] if len(chains[a]) > 2 else -1) if palm >= 0 else None
        if root is not None and np.linalg.norm(got["spots"][1] - root) <= np.linalg.norm(seam - root):
            continue
        out.append(_hand(model, palm, [((a,), _motors(model, chains[a][-1:]), got)]))
    return sorted(out, key=lambda h: h.width)


def _seam(model: Model, link: int, parent: int):
    """Where a part is joined to the one it hangs on: the middle of what stays against it wherever the joint is."""
    mine, other = model.cloud[model.link == link].astype(float), model.cloud[model.link == parent].astype(float)
    if len(mine) < 20 or len(other) < 20:
        return None
    tree, far = cKDTree(other), np.zeros(len(mine))
    for at in np.linspace(np.ceil(model.lo[link]), np.floor(model.hi[link]), 5):
        ticks = model.home.copy()
        ticks[model.drive[link]] += at
        frames = model.frames(ticks)
        far = np.maximum(far, tree.query(apply(np.linalg.inv(frames[parent]) @ frames[link], mine))[0])
    return np.median(mine[far < 3 * model.grain], 0) if (far < 3 * model.grain).sum() >= 5 else None


def _some(pts, most=300):
    return pts[np.random.default_rng(0).choice(len(pts), most, replace=False)] if len(pts) > most else pts


def _patch(model: Model, link: int) -> np.ndarray:
    """The surface of a part that is surely its own.

    A part is one piece. A scrap of surface filed under it by mistake is
    not it, and a single speck that lies on the other finger is enough to
    make two fingers look as if they met there.
    """
    mine = model.link == link
    firm = mine & model.firm
    pts = model.cloud[firm if firm.sum() >= 20 else mine].astype(float)
    if len(pts) >= 20:
        pairs = cKDTree(pts).query_pairs(3 * model.grain, output_type="ndarray")
        clump = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(pts),) * 2), directed=False)[1]
        size = np.bincount(clump)
        pts = pts[clump == np.argmax(size)]
    return _some(pts)


def _closing(model: Model, a: int, pa, b: int, pb, joints: list) -> tuple:
    """The bits of two parts that come and go from each other as the joints move, with b's last.

    Two fingers on one rail lie along each other for most of their length,
    and that stretch is as near at one end of the travel as at the other.
    Only the pads close. Looked at whole, such a pair never seems to open.
    """
    da, db = [], []
    for j in joints:
        for at in np.linspace(np.ceil(model.lo[j]), np.floor(model.hi[j]), 5):
            ticks = model.home.copy()
            ticks[j] += at
            frames = model.frames(ticks)
            A, B = apply(frames[a], pa), apply(frames[b], pb)
            da.append(cKDTree(B).query(A)[0])
            db.append(cKDTree(A).query(B)[0])
    comes = lambda d: np.ptp(d, 0) >= 0.5 * np.percentile(np.ptp(d, 0), 95)
    return pa[comes(da)], b, pb[comes(db)]


def _meet(model: Model, a: int, pa, b: int, pb, joints: list):
    """Can these joints bring two patches of surface together, and how far apart do they get?

    Returns the joints' ticks with the patches together and apart, the two
    gaps in metres, and the spots on each patch that meet. None if the
    patches cannot be closed on anything.
    """
    if len(pa) < 5 or len(pb) < 5:
        return None
    joints = np.array(joints)
    lo, hi = np.ceil(model.lo[joints]), np.floor(model.hi[joints])

    def gap(off):
        ticks = model.home.copy()
        ticks[joints] += off
        frames = model.frames(ticks)
        A, B = apply(frames[a], pa), apply(frames[b], pb)
        dist, at = cKDTree(B).query(A)
        # not the very nearest point: a few of them are filed under the wrong part and go nowhere
        k = int(np.argsort(dist)[len(dist) // 20])
        return float(dist[k]), k, int(at[k])

    def sweep(off, better, rounds):
        best = gap(off)[0]
        for _ in range(rounds):
            for i in range(len(joints)):
                # of the places that are about as good, the one that asks least of the joint
                tried = [(float(v), gap(np.r_[off[:i], v, off[i + 1 :]])[0]) for v in np.linspace(lo[i], hi[i], 17)]
                top = max(tried, key=lambda t: better * t[1])[1]
                level = [t for t in tried if better * (t[1] - top) >= -2e-4]
                v, g = min(level, key=lambda t: abs(t[0] - off[i]))
                if better * (g - best) > 1e-6:
                    off, best = np.r_[off[:i], np.round(v), off[i + 1 :]], g
        return off, best

    start = np.clip(np.zeros(len(joints)), lo, hi)
    apart, wide = sweep(start, +1, 1)
    shut, tight = sweep(apart, -1, 3)
    fine = float(np.median(model.fine[np.isin(model.link, [a, b])]))
    # fingers need not touch when shut, and many do not. They have to take most of the gap away
    if tight > 0.4 * wide or wide < tight + max(8 * fine, 0.005):
        return None
    # Where they meet: not the one pair of points that happens to be nearest, which could be anywhere
    # along two flat pads, but the middle of all of each patch that faces the other across that gap.
    ticks = model.home.copy()
    ticks[joints] += shut
    frames = model.frames(ticks)
    dist, at = cKDTree(apply(frames[b], pb)).query(apply(frames[a], pa))
    face = dist <= tight + max(2 * fine, 1e-3)
    return dict(shut=model.home[joints] + shut, open=model.home[joints] + apart, tight=tight, wide=wide, spots=(np.median(pa[face], 0), np.median(pb[at[face]], 0)))


def _hand(model: Model, palm: int, found: list) -> Hand:
    """One hand out of every pair of fingers on a palm that can meet."""
    found = sorted(found, key=lambda f: f[2]["tight"])
    joints, shut, apart, fingers = [], {}, {}, []
    for ends, js, got in found:
        fingers += [e for e in ends if e not in fingers]
        for j, s, o in zip(js, got["shut"], got["open"], strict=True):
            if j not in shut:  # a finger that meets several others closes on the one it gets nearest to
                joints.append(j)
                shut[j], apart[j] = s, o
    ends, js, got = found[0]
    other = ends[1] if len(ends) > 1 else palm
    ticks = model.home.copy()
    ticks[js] = got["shut"]
    frames = model.frames(ticks)
    centre = (apply(frames[ends[0]], got["spots"][0]) + apply(frames[other], got["spots"][1])) / 2
    ticks[js] = got["open"]
    frames = model.frames(ticks)
    span = apply(frames[other], got["spots"][1]) - apply(frames[ends[0]], got["spots"][0])
    across = span / np.linalg.norm(span)
    base = model.cloud[model.link == palm].astype(float)
    out = centre - (np.median(base, 0) if len(base) else np.zeros(3))
    out -= (out @ across) * across
    size = np.linalg.norm(out)
    return Hand(
        palm, fingers, [int(j) for j in joints], np.array([apart[j] for j in joints]), np.array([shut[j] for j in joints]),
        centre, across, out / size if size > 1e-9 else np.zeros(3), float(np.linalg.norm(span)),
    )
