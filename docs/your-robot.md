# Putting it on your robot

Nothing in this file has been run on hardware yet. Everything LamportOS has done so far, it has done
on simulated robots behind the same four calls described here. This is what a real one has to offer,
and what to watch for the first time.

## Servos on a USB adapter, and depth cameras on stands

If that is your robot, there is nothing to write.

```bash
pip install -e ".[servos,realsense]"     # or oak, or iphone, for the camera you have
lamportos find
lamportos learn auto -o robot.npz
```

`find` moves nothing. It asks every USB serial port for Feetech STS and SMS servos and for
Dynamixel X-series servos on Protocol 2.0, at the speeds they usually talk at, and asks the camera
libraries that are installed what is plugged in: RealSense, OAK, or an iPhone or iPad with a LiDAR
streaming through the Record3D app. It prints what answered.

`learn auto` takes all of it for one robot:

1. Every servo is held to a quarter of its torque and about a radian a second. That is what makes
   it harmless for a joint to find its end stop. It lasts until the power goes off. Nothing is
   written that outlasts that.
2. The cameras are placed. Put two or three on stands on different sides of the robot, a little
   above it, looking down at it, anywhere. Do not measure where. The robot runs every motor to
   both its ends, which shows each camera what in its picture is robot and what is room. Then it
   moves one motor at a time, and each camera finds the line that joint turns about. That line is
   the same line whoever looks at it, and a few of them say where one camera stands from another.
3. If the cameras see the table or the floor around the robot, that is taken to be level: z is up
   from it, zero is on it, and it is left out of what the robot sees. With no flat surface in sight
   the frame is the first camera's, and `take` and `put` have to be told which way is up.
4. It learns the robot through those cameras.

Where the cameras stand is kept in `cameras.npz` beside you, and read from there the next time. If
you move a camera, remove the file. To give the file another name: `auto:bench.npz`.

The same in your own code, if you want to choose:

```python
from lamportos import cameras, servos

def connect():
    bus = servos.Feetech("/dev/ttyACM0")             # or servos.Dynamixel(...), or servos.Several([...])
    rig = cameras.Rig([cameras.RealSense(), cameras.Topic("/depth_cam/points")])   # a ROS 2 topic counts
    rig.place(bus, say=print)                        # or rig.load("cameras.npz")
    return cameras.Joined(bus, rig)
```

### Servos behind a ROS 2 controller

Some robots keep their servos behind a board and a controller node, and the bus cannot be got at.
If the controller takes `servo_controller_msgs/ServosPosition` on a topic and reports a
`ServoStateList` on another, `lamportos.bridged.Servos` is the motors, through rosbridge. Nothing of
ROS is needed on your computer. `examples/behind_ros.py` is all of it:

```python
from lamportos import bridged, plugged

def connect():
    motors = bridged.Servos("ws://192.168.1.50:9090", ids=[19, 20, 21, 22])
    return plugged.connect("cameras.npz", say=print, motors=motors)
```

`lamportos find` looks for such a robot on your own network and prints its address and the
servos that answer. It asks each address once on port 9090 and moves nothing.

On the one robot this has met, the controller's list said where each servo had been sent, not
where it was. So positions are asked of the servo board instead, through the service named by
`ask=`. It is asked for position and nothing else: on that robot, asking the same service for
voltage or torque state brought the board's driver down. Where there is no such service the list
is all there is, `felt` is False, and a servo that something stopped will not be noticed.

A controller like that has no torque limit to turn down. So a move is sent as many small ones, at
about a radian a second, and a servo that falls behind where it was sent is taken to have run into
something and is told to stay where it got to. That is rougher than a quarter of the torque: the
servo pushes as hard as it can for a few tenths of a second first. Start with one limb, on a robot
that cannot fall, and give `limits={id: (lowest, highest)}` for any servo whose safe range you
know. A range has to hold where the servo is now. If it does not, the driver says so and does
not open: the first move would have dragged the servo into it.

### A depth camera on the robot itself

If the robot carries its depth camera, on its hand or for a head, no camera has to stand anywhere.
`lamportos.aboard.Aboard` takes the motors and that one camera:

```python
from lamportos import bridged
from lamportos.aboard import Aboard

def connect():
    motors = bridged.Servos("ws://192.168.1.50:9090", ids=[19, 20, 21, 22])
    eye = bridged.Eye("ws://192.168.1.50:9090", "/depth_cam/depth/image_raw")
    return Aboard(motors, eye.look)
```

`bridged.Eye` is a depth picture on a ROS 2 topic, through the same rosbridge as the servos. Any
camera in `lamportos.cameras` has a `look` that will do as well. With one camera plugged in,
`learn auto` finds out by itself whether it stands somewhere or rides on the robot.

When a motor moves the camera, the whole room goes the other way, and that is what is measured. So:

- Give it a room. Things a metre or two off, facing different ways. A bare wall or an empty floor
  looks the same from anywhere along it. If the camera starts out looking at one, the robot looks
  about for a better pose, and says so if there is none.
- Nothing in the room should move while it learns. That includes you.
- Every motor still goes to both its ends, with the camera on the end of it. Clear what it can reach.
- What it learns is the joints between the base and the camera. Where the camera is becomes a limb
  called `camera`, which can be sent places like any other. Motors that do not move the camera, legs
  or fingers, are named and left out. There is no hand to `take` anything with.
- The arm itself is hardly ever in the picture, so its shape is not known. It goes around what it has
  seen in the room with the camera, and an elbow can still hit something.
- If the joints it made out do not put the camera where the room says it is, nothing is kept.

The room is kept in `robot.npz`. If the robot has been put somewhere else the joints still hold, but
the room does not: learn it again.

### What has been checked

The bytes on the wire against the examples in both makers' manuals
and against stand-in servos (`tests/test_servos.py`). The messages to a controller against a
stand-in for rosbridge (`tests/test_bridged.py`). The placing of cameras on simulated robots
against where the simulator put them (`bench/tripods.py`, numbers in the README). The camera on
the robot on simulated arms (`bench/aboard.py`), and the depth pictures through rosbridge against a
stand-in (`tests/test_aboard.py`). The whole way
from `find` to a learned robot with a simulated arm behind the stand-ins (`tests/test_plugged.py`).

On one real robot: finding it on the network, reading its servos, and moving three joints of
its arm through the controller. The README has the numbers under "On a real robot".

What has not: a servo bus on a serial port, any camera, and learning a real robot. The first
time, keep a hand on the power switch.

What it does not do:

- Cameras on stands and one on the robot at the same time.
- Servos that are not in a position mode, other makes, or other controllers. Write the four calls
  below for those.
- Close-ups. A camera on a stand cannot move in. A finger is as many pixels as it is from there,
  and the skeleton of a small hand has to be made from those. On the simulated Panda, seen from
  1.6 m, the second of two fingers on one motor is not found. Put the cameras as near as they
  still see the whole robot.

## The four calls

Anything else is one class. It does not have to inherit from anything.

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
If you cannot, cropping what you have is enough to start with, and say so: give the class
`still = True`. Learning then does not take a strip that one part hid on another for a second
part on the same motor, and a look at the end of a reach may only nudge. `Rig` says it for you.

More than one camera is better than one. A part that turns away from a single camera cannot be
followed. The simulated rig looks from twenty sides at once, which nobody has. Two or three real ones, placed so
that every part is seen by at least one in any pose, is the thing to try first. They have to be
registered to each other: one frame, to a few millimetres. `lamportos.cameras.Rig` does that from
the robot's own motion, as above, and can be used with motors of your own.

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
