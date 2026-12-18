# LamportOS

Put it on a robot it has never seen. It moves each motor a little, watches what happens, and works out
its own body. Then show it a point in space and it puts the end of a limb there.

<p align="center"><img src="media/reach.gif" alt="Unitree G1 putting each foot and each hand on a point it is shown, as the depth cameras see it" width="560"></p>

No URDF, no joint names, no units. The robot only has to offer three things (`lamportos/body.py`):
read its motors, command them, and show what a depth camera sees. From that, for every motor,
LamportOS finds

- whether it turns or slides
- where the axis is
- how many encoder ticks make a radian or a metre, and which way is positive
- how far it can travel
- which joint it rides on

That is the skeleton. A model of the body is built from it: given the motors, where every part is,
and given a point in space, where the motors have to go. A policy sits on top of that and is the
next piece.

```python
from lamportos import Model, discover, reach

skeleton = discover(body)                      # body is anything that implements Body
model = Model(skeleton)

link, fingertip = model.tips()[0]              # the far end of a limb
reach(body, model, link, fingertip, target)    # target: a point in the frame the cameras report in
```

## Where it stands

Simulation only. The robot is a MuJoCo model hidden behind the same three calls a real one would
offer (`lamportos/sim.py`). Motor order is shuffled, and every motor reports in its own ticks with a
random scale, sign and zero, so nothing in the numbers gives the chain away. The cameras are ray-cast
depth sensors with noise.

### Finding the skeleton

<p align="center"><img src="media/g1.png" alt="Unitree G1 as LamportOS worked it out: surface coloured by link, a line for every joint axis" width="560"></p>

| body | motors | reported | turn or slide | rides on | axis, median (worst) | units, median (worst) |
|---|---|---|---|---|---|---|
| Franka Panda, arm and gripper | 9 | 9 | 9 of 9 | 9 of 9 | 0.07° (0.81°), 0.48 mm | 0.15 % (0.31 %) |
| Unitree G1 | 29 | 27 | 27 of 27 | 27 of 27 | 0.16° (1.6°), 0.65 mm | 0.16 % (1.36 %) |
| Shadow Hand | 24 | 23 | 23 of 23 | 20 of 23 | 0.11° (66°), 0.02 mm | 0.03 % (138 %) |
| 100 random bodies | 805 | 781 | 779 of 781 | 777 of 781 | 0.13° (89°), 0.33 mm | 0.13 % (115 %) |

"Reported" is how many motors it was willing to give an answer for. The rest it measured, failed its
own check on, and left out: the G1's two ankle rolls and the Shadow thumb base turn a part about its
own length, and in the random bodies most are joints jammed against another part. "Rides on" is graded
against the nearest joint up the chain that was reported. In 78 of the 100 random bodies every joint was
reported and right; over all of them the 95th percentile is 0.53° on the axis and 0.76 % on the units.

The bad row is the Shadow Hand's. The joint that swings the middle finger sideways sits between two
other fingers and came out 66° off, and it changed places in the chain with the joint after it,
which leaves three joints of that finger on the wrong parent.

The picture is the G1 as it came out: grey is what never moved, each colour is what one joint carries,
each line is an axis. One run each, camera noise seeded, so the last digit moves from run to run. The
G1 took 520 looks, the Panda 112.

### Reaching

Each limb is sent to points it is only shown. A target is made by sending the limb somewhere at
random, asking the simulator where its end really is, and going back to the start pose; the reach
gets that point and nothing else. Poses the limb cannot get to without running into the robot are
drawn again. The miss is the simulator's: how far the end of the limb really is from the point.

| body | limbs | reaches | without looking, median (worst) | one look | two looks |
|---|---|---|---|---|---|
| Franka Panda | 2 fingertips | 60 | 3.05 mm (9.33) | 0.10 mm (0.26) | 0.08 mm (0.20) |
| Unitree G1, 1.45 m across | 2 hands, 2 feet | 60 | 3.42 mm (15.05) | 0.16 mm (0.60) | 0.12 mm (0.38) |
| Shadow Hand | 5 fingertips | 60 | 0.15 mm (11.09) | 0.04 mm (2.78) | 0.03 mm (1.46) |
| 100 random bodies, about 0.78 m across | 267 | 1068 | 0.40 mm (121) | 0.11 mm (121) | 0.10 mm (121) |

"Without looking" is the model alone: solve, move, done. A look is one close-up of the end of the
limb and one small move to take out the gap it shows.

The wrong middle finger joint on the Shadow Hand is where its 11 mm comes from, and the looks are
what bring that finger back in.

On the three robots every reach got there. On the random bodies 37 of the 1068 were still more than
2 mm out after a look, and it is worth saying where they are:

- 14 are in one body. Its skeleton had come out wrong (two joints on the wrong parent, one not seen),
  and there the look did harm: 11 reaches ended further from the point than they were before it.
  Nothing yet tells the model that it is wrong about itself.
- 9 stopped short against another part of the body. The worst, 121 mm, is one of these.
- In 8 the look was refused because the part did not match what the cameras saw, and the reach
  stayed where the model alone had put it: 2 to 5 mm out in seven of them, 39 mm in one whose
  skeleton was wrong.
- 6 are in two more bodies with a wrong skeleton. In one the looks pull the reach in from 10 to 28 mm
  down to 3 to 6. In the other the look reports the point as reached when it is 4 to 6 mm away.

<p align="center"><img src="media/hand.gif" alt="Shadow Hand putting one fingertip after another on points it is shown" width="420"></p>

In both films every frame is what the cameras see at that moment. The colours come from the model:
each point takes the colour of the joint the model says carries the surface there. The number is
the simulator's.

What the simulation leaves out, and a real robot will not:

- Servos here are ideal. No sag under load, no backlash, no missed steps.
- The robot is held by its base. A legged robot has to be on a stand.
- The camera rig is calibrated and sees from twenty sides. A phone walked around a robot is neither.
- One motor moves one joint. Coupled joints and tendons are not handled.
- Travel is measured from the start pose, so it stops early where the robot would hit itself.
- A round part turning about its own length looks the same to a depth camera. If nothing off-centre
  rides on it, that motor is reported as not seen.
- The cameras here can move in as close as they like and their noise shrinks with distance. That is
  where a tenth of a millimetre comes from. A real depth camera is good to a millimetre or so, and
  the looks will be worth that much.
- Reaching is for position. Which way the hand points when it gets there is not asked for yet.
- There is no path planner. A limb goes straight there, and if something is in the way it tries
  another way round. That is enough for the bodies above and will not be for a cluttered room.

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

The model is the skeleton plus the surface. Every point the cameras saw in the start pose is filed
under the last joint that carries it, small parts from the closest look taken of them. To say where
a point is now, the joints between it and the base are applied one after the other, each about its
own axis by what its encoder reads. There are no masses or forces in it.

Reaching runs the model the other way: damped least squares inside the travel each joint was seen
to have, from several starting guesses, rounded to whole ticks because that is what a servo takes.
Of the answers that get there it first tries those where, going by its own surface, the limb passes
clear of the rest of the robot, and among them the one that moves the joints least. If a motor
stops short, something was in the way. It backs out and goes another way round, or moves the
joints one at a time in another order.

Then it looks. The cameras move in on the end of the limb, the model's idea of that part is fitted
onto what they see, and that says where the end really is. A few ticks further on the model is off
by nearly the same amount, so it is aimed that far to the other side and a small second move takes
the gap out.

## Run it

```sh
pip install -e ".[dev]"
pytest

python bench/robot.py path/to/robot.xml                 # skeleton of one model, joint by joint
python bench/reach.py path/to/robot.xml model.npz       # learn it, keep the model, reach with every limb
python bench/many.py 100 reach                          # random bodies, one process per core
python bench/picture.py path/to/robot.xml out.png
python bench/film.py path/to/robot.xml model.npz out.gif
```

The robot models are not in this repo. The ones in the table are from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie); any MJCF or URDF that
MuJoCo loads will do. `bench/bodies.py` makes the random ones.

MIT.
