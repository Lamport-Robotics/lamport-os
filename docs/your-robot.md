# Putting it on your robot

Nothing in this file has been run on hardware yet. Everything LamportOS has done so far, it has done
on simulated robots behind the same four calls described here. This is what a real one has to offer,
and what to watch for the first time.

## The four calls

Write one class. It does not have to inherit from anything.

```python
import numpy as np

class MyRobot:
    motors = 6                      # how many answer on the bus

    def read(self) -> np.ndarray:
        """Where every motor is, in the servo's own ticks."""

    def command(self, ticks) -> None:
        """Send every motor to a target. Return when they have all stopped."""

    def see(self, centre=None, radius=None) -> np.ndarray:
        """What the depth cameras see: (n, 3) points in metres, in one frame that does not move."""

def connect():
    return MyRobot()
```

Then, from the folder that file is in:

```bash
lamportos check my_robot:connect
lamportos learn my_robot:connect -o robot.npz
```

`check` moves the first motor a few ticks and puts it back. It reads the motors, looks twice, and
says in plain words what does not add up: points in millimetres, a frame that drifts between looks,
a motor that does not move when told to. Run it until every line says ok.

## What each call has to get right

**read.** Raw encoder ticks, one number per motor, any zero, any scale, any sign. Do not convert
to degrees. LamportOS works the units out and you would only be giving it a chance to disagree
with you.

**command.** Two things matter here, and the first one is about not breaking your robot.

- Learning sends every motor to the end of its travel, both ways, to find out how far it goes. It
  does this by asking for a target far past any limit and reading where the motor stopped. So
  `command` has to be safe to stall: set a current or torque limit low enough that a joint which
  meets its end stop, or another part of the robot, stops there and holds without harm. On most
  bus servos that is one register. If your servos cannot be limited, clamp the target in
  `command` to a range you know is safe. The travel it reports will then be that range.
- Return only when everything has stopped. A look taken while a part is still swinging is a
  blurred look, and that ends up in the skeleton.

Speed is yours to choose. Slow is fine. The count of looks and moves does not depend on it.

**see.** A depth camera, or several, looking at the whole robot. What they return has to be

- in metres,
- in one frame that stays put between calls, with z up if you want "up" to mean up later,
- only the robot and what stands near it. Crop the room out. A wall behind the robot is thousands
  of points that never move and only cost time.

With `centre` and `radius` given, return only the points inside that ball. If you can also make
them denser there, by moving a camera in or by averaging more frames, small parts come out better.
If you cannot, cropping what you have is enough to start with.

More than one camera is better than one. A part that turns away from a single camera cannot be
followed. The simulated rig looks from twenty sides at once, which nobody has. Two or three real ones, placed so
that every part is seen by at least one in any pose, is the thing to try first. They have to be
registered to each other: one frame, to a few millimetres.

Clear the space. Whatever the cameras see during learning that is not the robot is taken to be
part of its base. That is the right answer for the table it is bolted to and the wrong one for a
coffee cup.

## How long it takes

Learning says so itself when it is done: so many looks, so many moves, and how long that would be
at one radian a second and half a second a look. On the simulated robots that came to between one
minute for two joints and about half an hour for a humanoid with hands. The table in the README
has the number for each. Your servos and your camera decide the real one.

## Afterwards

`robot.npz` is the whole result. The robot does not have to learn again unless it is rebuilt.

```bash
lamportos show   robot.npz                     # what it found
lamportos export robot.npz out/                # a URDF, for tools that want one
lamportos serve  robot.npz my_robot:connect    # drive it over HTTP
lamportos mcp    robot.npz my_robot:connect    # drive it from a language model's app
```

Joint values count from the pose the robot was in when it was learned. Switch it on in that pose,
or drive it there, before handing it to a brain.

## What will not work yet

- A linkage. One motor that moves two parts, each its own way about a fixed axis, is found: the
  gripper most arms have comes out as two fingers on one motor. A four-bar gripper, where a pad
  rides on a link that rides on the driven one, is not. The driven part is what gets measured.
- Tendons that share a motor between joints the way a real hand's do.
- A part that looks the same however it is turned, like a bare round wrist flange. The motor turns
  and nothing is seen to move, and it is left out and listed. Bolt the tool on first.
- A robot that has to balance. Learning assumes the base stays where it is: hang a legged robot
  up, or stand it on a frame.
