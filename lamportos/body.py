"""What a robot has to offer before LamportOS can learn it.

Nothing here names a link, a joint type, an axis or a unit. Motors are just
numbers on a bus that take a target and report where they are, in whatever
ticks the servo uses. The only other thing we get is what a depth camera rig
sees. Everything else is worked out by moving and watching.
"""
from typing import Protocol

import numpy as np


class Body(Protocol):
    @property
    def motors(self) -> int:
        """How many motors answered on the bus."""

    def read(self) -> np.ndarray:
        """Current position of every motor, in raw ticks."""

    def command(self, ticks: np.ndarray) -> None:
        """Send every motor to a target and return once it has stopped.

        A motor that hits its end stop or another part of the robot stays
        where it got to, so read() afterwards tells the truth.

        A real servo stops a tick or two short of where it is sent, and
        does not answer a step smaller than that at all. A body may say how
        many ticks with an attribute, slack. Learning then does not take a
        small step that got no answer for an end stop.
        """

    def see(self, centre=None, radius=None) -> np.ndarray:
        """Points on the robot's surface, (n, 3) metres, in one fixed frame.

        With a centre and radius the cameras move in: only what lies inside
        that ball comes back, at the rig's full resolution. This is how small
        parts like fingers get measured on a large robot.

        A body whose cameras stand where they are and cannot do that may say
        so with an attribute, still = True. Learning then asks more of a
        second part on one motor before it believes in it.
        """


def check(body: Body):
    """Try a body out before learning it. Yields (ok, what was found) for each thing a body has to do.

    Moves the first motor a little and puts it back. Nothing else is moved.
    """
    n = int(body.motors)
    yield n > 0, f"{n} motors answer"
    if n <= 0:
        return
    at = np.asarray(body.read(), float)
    yield at.shape == (n,) and bool(np.isfinite(at).all()), f"read() gives {at.shape[0] if at.ndim else 0} numbers for them"
    body.command(at)
    yield bool(np.abs(np.asarray(body.read(), float) - at).max() <= 2), "told to stay where it is, it stays"
    cloud = np.asarray(body.see(), float)
    good = cloud.ndim == 2 and cloud.shape[1] == 3 and len(cloud) >= 500 and bool(np.isfinite(cloud).all())
    yield good, f"see() gives {len(cloud)} points" + ("" if good else ". It should be an (n, 3) array of some hundreds of points at least")
    if not good:
        return
    size = float(np.ptp(cloud, 0).max())
    yield 0.02 < size < 20, f"what it sees is {size:.2f} m across. Points have to be in metres"
    again = np.asarray(body.see(), float)
    from scipy.spatial import cKDTree

    apart = float(np.median(cKDTree(again).query(cloud)[0]))
    yield apart < 0.02 * size, f"two looks at the same pose differ by {apart * 1e3:.2f} mm in the middle. The frame has to stay put between looks"
    centre, radius = np.median(cloud, 0), 0.25 * size
    near = np.asarray(body.see(centre, radius), float)
    inside = len(near) > 0 and float(np.linalg.norm(near - centre, axis=1).max()) <= 1.05 * radius
    yield inside, f"see(centre, radius) gives {len(near)} points" + (", all inside the ball" if inside else ". They have to lie inside the ball that was asked for")
    moved = None
    for step in (2, 8, 32, 128, 512):
        for sign in (1, -1):
            want = at.copy()
            want[0] += sign * step
            body.command(want)
            got = np.asarray(body.read(), float)
            if abs(got[0] - at[0]) >= 0.5 * step:
                moved = (sign * step, got[0] - at[0])
                break
        if moved:
            break
    body.command(at)
    back = bool(np.abs(np.asarray(body.read(), float) - at).max() <= 2)
    yield moved is not None, "the first motor " + (f"moved {moved[1]:+.0f} ticks when asked for {moved[0]:+d}" if moved else "did not move when asked to, by up to 512 ticks either way")
    yield back, "and came back to where it was"
