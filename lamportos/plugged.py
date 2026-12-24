"""The robot that is plugged into this computer, found by asking.

    lamportos find              what answers: servos on the serial ports, depth cameras
    lamportos learn auto        take all of it for one robot, and learn it

For a robot whose motors are Feetech or Dynamixel servos on a USB adapter,
looked at by depth cameras that lamportos/cameras.py can open, nothing has
to be written. The cameras stand wherever they were put, on different sides
of the robot, and nobody measures where. The robot's own motion places them,
once, and where they stand is kept in a file so that it need not be done
again while they are left alone.

One camera that turns out to ride on the robot is taken for its eyes in
another way, see lamportos/aboard.py: then nothing has to stand anywhere.

None of this has been run on a robot yet. It has been run with a simulated
robot behind the same bytes and the same pictures (tests/test_plugged.py).
"""
import os

import numpy as np

from . import cameras, servos
from .aboard import Aboard, carried
from .body import Body


def find() -> tuple:
    """What is plugged in: the servo buses as servos.find() gives them, and the cameras as cameras.find() does."""
    return servos.find(), cameras.find()


def behind() -> list:
    """Robots on this network with their servos behind a controller, as bridged.find() gives them. None if that cannot be asked here."""
    from . import bridged

    try:
        return bridged.find()
    except ImportError:
        return []


def connect(kept="cameras.npz", say=None, motors=None) -> Body:
    """Every servo and every depth camera that answers, as one body.

    kept is the file the cameras' places are written to the first time and
    read from after that. Remove it when a camera has been moved. With
    motors given, the serial ports are left alone and those are the motors:
    servos behind a controller (lamportos/bridged.py), or anything else
    with read() and command().
    """
    say = say or (lambda *_: None)
    buses, eyes = ([] if motors is not None else servos.find()), cameras.find()
    if motors is None and not buses:
        raise RuntimeError("no servo answered on any USB serial port. Is the bus powered and its adapter plugged in?")
    if not eyes:
        raise RuntimeError("no depth camera was found. One has to be plugged in, with its maker's Python library installed")
    for port, kind, baud, ids in buses:
        say(f"{len(ids)} {kind} servos on {port} at {baud} baud, numbered {ids}")
    for kind, name in eyes:
        say(f"a {kind.__name__} camera, {name}")
    if getattr(motors, "felt", True) is False:
        say("these motors only say where they were sent, not where they are. One that is stopped by something will not be noticed: keep every range safe")
    if motors is None:
        made = [getattr(servos, kind)(port, baud, ids) for port, kind, baud, ids in buses]
        motors = made[0] if len(made) == 1 else servos.Several(made)
    made = [kind(name) for kind, name in eyes]
    known = os.path.exists(kept)
    if len(made) == 1 and (bool(np.load(kept).get("aboard", False)) if known else _rides(motors, made[0], say)):
        if not known:
            np.savez(kept, aboard=True)
        say("the camera rides on the robot. The robot is learned from how the room goes by, so leave something standing around it")
        return Aboard(motors, made[0].look)
    rig = cameras.Rig(made)
    if known:
        rig.load(kept)
        say(f"the cameras are taken to stand where {kept} says. If one has been moved, remove that file")
    else:
        say("finding where the cameras stand: the robot runs every motor to both its ends, then moves them one at a time")
        rig.place(motors, say)
        rig.save(kept)
    return cameras.Joined(motors, rig)


def _rides(motors, camera, say) -> bool:
    say("one camera: moving the motors one at a time to see whether it stands somewhere or rides on the robot")
    return carried(motors, camera.look)
