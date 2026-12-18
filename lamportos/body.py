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
        """

    def see(self, centre=None, radius=None) -> np.ndarray:
        """Points on the robot's surface, (n, 3) metres, in one fixed frame.

        With a centre and radius the cameras move in: only what lies inside
        that ball comes back, at the rig's full resolution. This is how small
        parts like fingers get measured on a large robot.
        """
