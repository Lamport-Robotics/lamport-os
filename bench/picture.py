"""Draw what discovery found: the robot's surface coloured by link, with every joint axis.

    python bench/picture.py path/to/robot.xml out.png [azimuth] [elevation]
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, ".")
from lamportos import discover
from lamportos.sim import SimBody

INK, PAPER = "#e9e6df", "#0b0c0e"


def draw(skeleton, out, azim=-60, elev=18):
    cloud, label = skeleton.cloud, skeleton.links()
    if len(cloud) > 60000:
        keep = np.random.default_rng(0).choice(len(cloud), 60000, replace=False)
        cloud, label = cloud[keep], label[keep]
    seen = [j for j in skeleton.joints if j.seen]
    tones = plt.get_cmap("turbo")(np.linspace(0.08, 0.95, max(len(seen), 1)))
    colour = {j.motor: tones[i] for i, j in enumerate(sorted(seen, key=lambda j: tuple(j.point + j.axis)))}
    fig = plt.figure(figsize=(10, 10), dpi=160, facecolor=PAPER)
    ax = fig.add_subplot(projection="3d", facecolor=PAPER)
    base = label < 0
    ax.scatter(*cloud[base].T, s=0.6, c="#5b5f66", linewidths=0)
    for j in seen:
        mine = label == j.motor
        ax.scatter(*cloud[mine].T, s=0.6, color=colour[j.motor], linewidths=0)
    lo, hi = cloud.min(0), cloud.max(0)
    size = (hi - lo).max()
    for j in seen:
        if j.kind == "hinge":
            # put the drawn piece of the axis next to the part it turns
            part = j.eyes.cloud[j.moved]
            mid = j.point + j.axis * ((np.median(part, 0) - j.point) @ j.axis)
            a, b = mid - j.axis * size * 0.05, mid + j.axis * size * 0.05
            ax.plot(*np.array([a, b]).T, color=INK, lw=1.4, solid_capstyle="round")
            ax.scatter(*mid, s=10, color=INK, depthshade=False)
        else:
            mid = np.median(j.eyes.cloud[j.moved], 0)
            a, b = mid - j.axis * size * 0.04, mid + j.axis * size * 0.04
            ax.plot(*np.array([a, b]).T, color=INK, lw=1.4, ls=(0, (2, 2)))
    centre = (lo + hi) / 2
    for set_lim, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), centre, strict=True):
        set_lim(c - size / 2, c + size / 2)
    ax.set_box_aspect((1, 1, 1), zoom=1.55)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out, facecolor=PAPER)


if __name__ == "__main__":
    body = SimBody(sys.argv[1])
    skeleton = discover(body, say=print)
    view = [float(v) for v in sys.argv[3:5]]
    draw(skeleton, sys.argv[2], *view)
