"""The learned body written out for the tools that already exist.

A URDF is what motion planners, simulators and most robot stacks take in. The
one written here says what the robot found out about itself and nothing more:
its joints, where their axes are, how far each one goes, and the outside of
each part as the cameras saw it, closed up into a hull. It has no masses. A
camera cannot weigh anything.

Every link's frame lies the way the camera frame does when the robot is in
the pose it was learned in, and that pose is zero for every joint. joints.json
next to it says which motor each joint is and how many ticks make a radian or
a metre, which is all it takes to drive the real thing from a plan made here.
"""
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .model import Model


def export(model: Model, folder, name="robot") -> Path:
    """Write name.urdf, joints.json and one hull per part into a folder. Returns the URDF's path."""
    folder = Path(folder)
    (folder / "meshes").mkdir(parents=True, exist_ok=True)
    known = [int(j) for j in model._order]
    at = {-1: np.zeros(3)}  # where each link's frame sits, in the start pose
    for j in known:
        mine = model.cloud[model.link == j].astype(float)
        at[j] = model.point[j].copy() if model.hinge[j] else (np.median(mine, 0) if len(mine) else at[int(model.parent[j])])
    link = lambda j: "base" if j < 0 else f"link{j}"
    out = [f'<?xml version="1.0"?>\n<robot name="{name}">']
    lost = [int(j) for j in np.flatnonzero(~model.known)]
    if lost:
        out.append(f"  <!-- motors {lost} moved nothing the cameras could follow. They are not in here. -->")
    for j in [-1] + known:
        pts = model.cloud[model.link == j].astype(float) - at[j]
        shape = _hull(pts, folder / "meshes" / f"{link(j)}.stl", model.grain)
        body = f'<geometry>{shape}</geometry>'
        out.append(f'  <link name="{link(j)}">\n    <visual>{body}</visual>\n    <collision>{body}</collision>\n  </link>')
    rows = []
    for j in known:
        p = int(model.parent[j])
        lo, hi = sorted((model.lo[j] * model.per_tick[j], model.hi[j] * model.per_tick[j]))
        kind = "revolute" if model.hinge[j] else "prismatic"
        motor = int(model.drive[j])
        # a part with no motor of its own goes as another joint goes: so much of its own motion for each unit of that one's
        mimic = "" if motor == j else f'    <mimic joint="joint{motor}" multiplier="{model.per_tick[j] / model.per_tick[motor]:.9f}" offset="0"/>\n'
        out.append(
            f'  <joint name="joint{j}" type="{kind}">\n'
            f'    <parent link="{link(p)}"/>\n    <child link="{link(j)}"/>\n'
            f'    <origin xyz="{_txt(at[j] - at[p])}" rpy="0 0 0"/>\n    <axis xyz="{_txt(model.axis[j])}"/>\n'
            f'    <limit lower="{lo:.6f}" upper="{hi:.6f}" effort="0" velocity="0"/>\n{mimic}  </joint>'
        )
        rows.append(dict(joint=f"joint{j}", motor=motor, kind=kind, ticks_at_zero=float(model.home[motor]), per_tick=float(model.per_tick[j]), lower=float(lo), upper=float(hi)))
    out.append("</robot>\n")
    path = folder / f"{name}.urdf"
    path.write_text("\n".join(out))
    (folder / "joints.json").write_text(json.dumps(dict(unit="radians for a revolute joint, metres for a prismatic one", joints=rows, motors_left_out=lost), indent=1))
    return path


def _txt(v) -> str:
    return " ".join(f"{x:.9f}" for x in v)


def _hull(pts, path: Path, grain: float) -> str:
    """The hull of some points as an STL, and the URDF geometry that names it. A ball if there is too little to close up."""
    try:
        hull = ConvexHull(pts)
    except (QhullError, ValueError):
        return f'<sphere radius="{max(grain, 1e-3):.5f}"/>'
    tri = pts[hull.simplices]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = np.einsum("ij,ij->i", normal, hull.equations[:, :3]) < 0  # every face has to look outwards
    tri[flip] = tri[flip][:, ::-1]
    normal[flip] *= -1
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    with open(path, "wb") as f:
        f.write(b"lamportos".ljust(80, b" ") + struct.pack("<I", len(tri)))
        for n, t in zip(normal, tri, strict=True):
            f.write(struct.pack("<12fH", *n, *t.ravel(), 0))
    return f'<mesh filename="meshes/{path.name}"/>'
