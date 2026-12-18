"""Random robots nobody designed, to check discovery isn't tuned to one shape."""
import numpy as np


def random_body(seed: int) -> str:
    """MJCF for a random tree of 3 to 12 joints on a fixed base."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 13))
    links = [dict(parent=None, length=0.08, kids=[])]
    for i in range(1, n + 1):
        parent = i - 1 if rng.random() < 0.6 else int(rng.integers(0, i))
        links.append(dict(parent=parent, length=float(rng.uniform(0.05, 0.14)), kids=[]))
        links[parent]["kids"].append(i)

    def unit():
        v = rng.standard_normal(3)
        return v / np.linalg.norm(v)

    def box(i):
        link = links[i]
        L, w, h = link["length"], rng.uniform(0.015, 0.035), rng.uniform(0.015, 0.035)
        side = rng.choice([-1, 1])
        lump = f'<geom type="box" size="{L * 0.3:.4f} {w * 0.7:.4f} {h * 0.8:.4f}" pos="{rng.uniform(0.6, 1.4) * L:.4f} {side * w * 1.6:.4f} {rng.uniform(-1, 1) * h:.4f}"/>'
        return f'<geom type="box" size="{L:.4f} {w:.4f} {h:.4f}" pos="{L:.4f} 0 0"/>' + lump

    def body(i):
        link = links[i]
        up = links[link["parent"]]
        at = np.array([rng.uniform(1.3, 2.0) * up["length"], rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02)])
        quat, axis = unit4(rng), unit()
        if rng.random() < 0.15:
            joint = f'<joint type="slide" axis="{axis[0]:.4f} {axis[1]:.4f} {axis[2]:.4f}" range="{-rng.uniform(0.02, 0.06):.3f} {rng.uniform(0.02, 0.06):.3f}"/>'
        else:
            joint = f'<joint type="hinge" axis="{axis[0]:.4f} {axis[1]:.4f} {axis[2]:.4f}" range="{-rng.uniform(0.5, 2.5):.3f} {rng.uniform(0.5, 2.5):.3f}"/>'
        inner = "".join(body(k) for k in link["kids"])
        return f'<body pos="{at[0]:.4f} {at[1]:.4f} {at[2]:.4f}" quat="{quat[0]:.4f} {quat[1]:.4f} {quat[2]:.4f} {quat[3]:.4f}">{joint}{box(i)}{inner}</body>'

    inner = "".join(body(k) for k in links[0]["kids"])
    return f'<mujoco><compiler angle="radian"/><worldbody><body pos="0 0 0.5">{box(0)}{inner}</body></worldbody></mujoco>'


def unit4(rng):
    q = rng.standard_normal(4)
    return q / np.linalg.norm(q)
