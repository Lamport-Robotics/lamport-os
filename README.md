# LamportOS

Put it on a robot it has never seen. It moves each motor a little, watches what happens, and works out
its own body.

No URDF, no joint names, no units. The robot only has to offer three things (`lamportos/body.py`):
read its motors, command them, and show what a depth camera sees. From that, for every motor,
LamportOS finds

- whether it turns or slides
- where the axis is
- how many encoder ticks make a radian or a metre, and which way is positive
- how far it can travel
- which joint it rides on

That is the skeleton. It is the first piece. A model the robot can plan with comes out of it next, and a
policy sits on top of that.

```python
from lamportos import discover

skeleton = discover(body)           # body is anything that implements Body
for joint in skeleton.joints:
    print(joint.motor, joint.kind, joint.parent, joint.axis, joint.per_tick)
```

## Where it stands

Simulation only. The robot is a MuJoCo model hidden behind the same three calls a real one would
offer (`lamportos/sim.py`). Motor order is shuffled, and every motor reports in its own ticks with a
random scale, sign and zero, so nothing in the numbers gives the chain away. The cameras are ray-cast
depth sensors with noise.

<p align="center"><img src="media/g1.png" alt="Unitree G1 as LamportOS worked it out: surface coloured by link, a line for every joint axis" width="560"></p>

| body | motors | reported | turn or slide | rides on | axis, median (worst) | units, median (worst) |
|---|---|---|---|---|---|---|
| Franka Panda, arm and gripper | 9 | 9 | 9 of 9 | 9 of 9 | 0.07° (0.81°), 0.33 mm | 0.15 % (0.31 %) |
| Unitree G1 | 29 | 27 | 27 of 27 | 27 of 27 | 0.13° (2.3°), 0.54 mm | 0.17 % (1.04 %) |
| Shadow Hand | 24 | 23 | 23 of 23 | 21 of 23 | 0.11° (0.95°), 0.02 mm | 0.04 % (2.16 %) |
| 100 random bodies | 805 | 781 | 780 of 781 | 777 of 781 | 0.12° (77°), 0.32 mm | 0.13 % (115 %) |

"Reported" is how many motors it was willing to give an answer for. The rest it measured, failed its
own check on, and left out: the G1's two ankle rolls and the Shadow thumb base turn a part about its
own length, and in the random bodies most are joints jammed against another part. "Rides on" is graded
against the nearest joint up the chain that was reported. In 79 of the 100 random bodies every joint was
reported and right; over all of them the 95th percentile is 0.55° on the axis and 0.76 % on the units.

The picture is the G1 as it came out: grey is what never moved, each colour is what one joint carries,
each line is an axis. One run each, camera noise seeded, so the last digit moves from run to run. The
G1 took 522 looks, the Panda 112.

What the simulation leaves out, and a real robot will not:

- Servos here are ideal. No sag under load, no backlash, no missed steps.
- The robot is held by its base. A legged robot has to be on a stand.
- The camera rig is calibrated and sees from twenty sides. A phone walked around a robot is neither.
- One motor moves one joint. Coupled joints and tendons are not handled.
- Travel is measured from the start pose, so it stops early where the robot would hit itself.
- A round part turning about its own length looks the same to a depth camera. If nothing off-centre
  rides on it, that motor is reported as not seen.

## How it works

One motor at a time. Step it a little, look, step further, until the motion is easy to measure. Fit the
rigid motion of whatever left its place (point-to-plane ICP, so a surface is free to slide along
itself), then read the joint out of that motion: a rotation gives a hinge and its axis, a pure
translation gives a slider. The encoder change over the same step gives the units.

Small parts get a second, closer look. On a humanoid a finger is a few pixels from afar, so the
cameras move in on whatever moved and the measurement is repeated there.

The tree comes from what each joint carries. A joint further down the chain moves a subset of what
its ancestors move. When two joints carry exactly the same parts (a shoulder with three axes through
one point), both are moved and we check whose axis got dragged along.

How far apart two looks at the same still pose come out is measured first, and everything is judged
against that. Nothing is tuned to a robot's size.

Every answer is checked before it is kept. The joint read out of the fit is scaled to half the step,
the motor is sent there, and the points it should have carried either land on the new surface or they
do not. Nothing is fitted in that check, so a motion read out of noise does not survive it.

A joint that can barely move because a neighbour is in the way (spreading one finger of a closed
hand) is measured again with the unrelated parts held aside. The encoder alone says which ones to
move: the ones that buy it more travel.

## Run it

```sh
pip install -e ".[dev]"
pytest

python bench/robot.py path/to/robot.xml     # one model, joint by joint
python bench/many.py 100                    # random bodies, one process per core
python bench/picture.py path/to/robot.xml out.png
```

The robot models are not in this repo. The ones in the table are from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie); any MJCF or URDF that
MuJoCo loads will do. `bench/bodies.py` makes the random ones.

MIT.
