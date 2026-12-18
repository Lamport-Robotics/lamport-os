# LamportOS

Put it on a robot it has never seen. It moves each motor a little, watches what happens, and works out
its own body. Then show it a point in space and it puts the end of a limb there, turned the way you
ask, going round what is in the way.

<p align="center"><img src="media/reach.gif" alt="Unitree G1 putting each foot and each hand on a point it is shown, as the depth cameras see it" width="560"></p>

No URDF, no joint names, no units. The robot only has to offer three things (`lamportos/body.py`):
read its motors, command them, and show what a depth camera sees. From that, for every motor,
LamportOS finds

- whether it turns or slides
- where the axis is
- how many encoder ticks make a radian or a metre, and which way is positive
- how far it can travel
- which joint it rides on

That is the skeleton. Before it is trusted, every joint is tried again in poses it was not measured
in. A model of the body is built from what holds: given the motors, where every part is, and given
a point in space, where the motors have to go. A policy sits on top of that and is the next piece.

```python
from lamportos import Model, discover, reach

skeleton = discover(body)                      # body is anything that implements Body
model = Model(skeleton)

link, fingertip = model.tips()[0]              # the far end of a limb
reach(body, model, link, fingertip, target)    # target: a point in the frame the cameras report in
reach(body, model, link, fingertip, target, turn=R)   # and arrive turned by R from the start pose
```

## Where it stands

Simulation only. The robot is a MuJoCo model hidden behind the same three calls a real one would
offer (`lamportos/sim.py`). Motor order is shuffled, and every motor reports in its own ticks with a
random scale, sign and zero, so nothing in the numbers gives the chain away. The cameras are ray-cast
depth sensors with noise. The tables below are with the plain one, which can go as close as it likes.
What a depth camera you can buy does to them is further down.

### Finding the skeleton

<p align="center"><img src="media/g1.png" alt="Unitree G1 as LamportOS worked it out: surface coloured by link, a line for every joint axis" width="560"></p>

| body | motors | reported | turn or slide | rides on | axis, median (worst) | units, median (worst) |
|---|---|---|---|---|---|---|
| Franka Panda, arm and gripper | 9 | 9 | 9 of 9 | 9 of 9 | 0.07° (0.81°), 0.48 mm | 0.15 % (0.31 %) |
| Unitree G1 | 29 | 27 | 27 of 27 | 27 of 27 | 0.16° (1.6°), 0.65 mm | 0.16 % (1.36 %) |
| Shadow Hand | 24 | 23 | 23 of 23 | 23 of 23 | 0.11° (1.67°), 0.02 mm | 0.03 % (4.09 %) |
| 100 random bodies | 805 | 780 | 780 of 780 | 779 of 780 | 0.13° (6.13°), 0.33 mm | 0.13 % (5.08 %) |

"Reported" is how many motors it was willing to give an answer for. The rest it measured, failed its
own check on, and left out: the G1's two ankle rolls and the Shadow thumb base turn a part about its
own length, and in the random bodies most are joints jammed against another part. "Rides on" is graded
against the nearest joint up the chain that was reported. In 79 of the 100 random bodies every joint was
reported and right; over all of them the 95th percentile is 0.50° on the axis and 0.75 % on the units.

A skeleton measured in one pose can be wrong in ways that pose cannot show. So every joint is tried
again in four other poses, and what the skeleton says a step will do either happens there or it does
not. What that changed:

- Shadow Hand. The joint that swings the middle finger sideways sits between two other fingers and
  can barely move at the start. It used to come out 66° off and in the wrong place in the chain, which
  left three joints of that finger on the wrong parent. It is now caught in another pose, measured
  again where it has room, and put back in order. All 23 are right.
- Panda and G1. Every joint held. Nothing was changed.
- Random bodies. Five joints in four bodies come out of the first pass wrong. Two are mended, one is
  left out and said so, and two get through: an axis 6° off, and a joint hung on a neighbour that
  can barely move at the start, so both readings of the chain fit what is seen. No joint that was
  right was changed or left out.
- One random body used to come out wrong for a different reason. A part came back from a test move
  caught on its neighbour, 4° short of the start pose, and everything after that was measured from
  there. Discovery now reads the encoders on the way back, and if it is not back it goes out again and
  returns until it is. That body is right now, and reaching on it went from 14 misses to 2.

The check costs looks. The G1 took 595 (520 without it), the Panda 133, the Shadow Hand 684.

The picture is the G1 as it came out: grey is what never moved, each colour is what one joint carries,
each line is an axis. One run each, camera noise seeded, so the last digit moves from run to run.

### Reaching

Each limb is sent to points it is only shown. A target is made by sending the limb somewhere at
random, asking the simulator where its end really is, and going back to the start pose; the reach
gets that point and nothing else. Poses the limb cannot get to without running into the robot are
drawn again. The miss is the simulator's: how far the end of the limb really is from the point.

| body | limbs | reaches | without looking, median (worst) | one look | two looks |
|---|---|---|---|---|---|
| Franka Panda | 2 fingertips | 60 | 3.19 mm (17.98) | 0.08 mm (7.02) | 0.07 mm (4.27) |
| Unitree G1, 1.45 m across | 2 hands, 2 feet | 60 | 3.70 mm (16.20) | 0.17 mm (4.33) | 0.15 mm (2.88) |
| Shadow Hand | 5 fingertips | 60 | 0.12 mm (2.73) | 0.03 mm (0.19) | 0.03 mm (0.11) |
| 100 random bodies, about 0.78 m across | 265 | 1060 | 0.37 mm (205) | 0.13 mm (158) | 0.12 mm (159) |

"Without looking" is the model alone: solve, move, done. A look is one close-up of the end of the
limb and one small move to take out the gap it shows. After one look the 95th percentile is 0.19 mm
on the Panda, 0.45 on the G1, 0.10 on the Shadow Hand and 0.50 on the random bodies.

The worst rows are single reaches. The Panda's is a point close to its own base, where the hand
stops against the base on every way it tries. The G1's is one foot that a second look brings to
2.9 mm.

On the random bodies 27 of the 1060 are still more than 2 mm out after a look. Where they are:

- 15 stopped short against another part of the body. The worst, 158 mm, is one of these. This is
  the largest group and it is not solved, see below.
- 4 are in the two bodies with a wrong joint that the check missed. In one the looks pull the reach
  in from 14 to 40 mm down to 3 to 10. In the other a reach is 40 mm out and could not be looked at.
- 4 are in two bodies where the look reports the point as reached when it is 3 to 5 mm away.
- 4 could not be looked at, because the part did not match what the cameras saw, and stayed where
  the model alone had put them, 2 to 5 mm out.

A look made a reach worse by more than half a millimetre once, and the second look took it back.
Before, with the wrong body in the set, that happened eleven times.

<p align="center"><img src="media/hand.gif" alt="Shadow Hand putting one fingertip after another on points it is shown" width="420"></p>

### Arriving turned the right way

A target can also say how the part should be turned when it gets there. The same reaches, with the
turn the limb had in the pose the target was made from:

| body | reaches | without looking | one look | two looks |
|---|---|---|---|---|
| Franka Panda | 60 | 3.13 mm, 0.95° | 0.13 mm, 0.09° | 0.10 mm, 0.09° |
| Unitree G1 | 60 | 4.95 mm, 0.90° | 0.22 mm, 0.07° | 0.17 mm, 0.06° |
| Shadow Hand | 60 | 0.19 mm, 0.17° | 0.05 mm, 0.12° | 0.05 mm, 0.12° |
| 100 random bodies | 1060 | 0.35 mm, 0.13° | 0.13 mm, 0.06° | 0.12 mm, 0.05° |

Medians. After one look the worst on the Panda is 0.48 mm and 0.31°, on the Shadow Hand 0.27 mm and
0.33°. On the G1 the 95th percentile is 0.85 mm and 0.21°, and one hand never got there: it stopped
25 mm and 4° short against the body. On the random bodies the 95th percentile is 0.40 mm and 0.19°,
and 10 of the 1060 are more than 2 mm out after a look.

A limb with fewer than six joints cannot take any turn at any point. The targets here come from
poses of the same limb, so they can be met. Asked for one that cannot, it trades position against
turn and gets neither.

### Things in the way

<p align="center"><img src="media/round.gif" alt="Franka Panda going round loose objects to a point it is shown" width="560"></p>

Five loose objects are put down around every reach, one of them on the straight way to the target,
none touching the robot at the start or at the pose the target came from. Before it moves, the
robot takes one look at the space the limb will sweep, keeps what it sees there that is not itself,
and plans a way through. The simulator counts every time a servo is stopped by an object.

Looking first:

| body | reaches | got there, touched nothing | got there, touched something | did not get there | times an object was hit |
|---|---|---|---|---|---|
| Franka Panda | 40 | 27 | 2 | 11 | 7 |
| Unitree G1 | 32 | 26 | 0 | 6 | 0 |
| Shadow Hand | 20 | 19 | 1 | 0 | 1 |

The same reaches without the look, going straight and trying another way when stopped:

| body | reaches | got there, touched nothing | got there, touched something | did not get there | times an object was hit |
|---|---|---|---|---|---|
| Franka Panda | 40 | 13 | 18 | 9 | 17365 |
| Unitree G1 | 32 | 15 | 13 | 4 | 3335 |
| Shadow Hand | 20 | 6 | 13 | 1 | 7798 |

"Got there" is under 2 mm after the looks. Where it found no way it stayed where it was instead of
pushing: 15 of the 17 reaches that did not get there touched nothing. Where it got there the miss
is the same as with nothing around.

In the film every frame is what the cameras see at that moment. The colours come from the model:
each point takes the colour of the joint the model says carries the surface there, and what the
model cannot place on the robot is pale. The number is the simulator's.

### With a depth camera you can buy

The numbers above are the plain camera's: it moves in as close as it likes and its error is a
thousandth of the distance. `STEREO` in `lamportos/sim.py` is a stereo depth camera as the small
ones are sold: nothing closer than 25 cm, 640 pixels across 60°, depth noise of 2.5 mm at a metre
growing with the square of the distance, and each placement known to a millimetre and a tenth of a
degree. These are assumptions taken from data sheets, not measurements of one camera.

| body | joints reported | rides on | axis, median (worst) | reach after one look, median (worst) |
|---|---|---|---|---|
| test arm, 5 joints | 5 of 5 | 5 of 5 | 0.35° (2.33°) | 1.12 mm (2.44) |
| Franka Panda | 6 of 9 | 6 of 6 | 0.85° (2.93°) | 2.15 mm (18.73) |
| Unitree G1 | 20 of 29 | 20 of 20 | 0.41° (2.58°) | 1.73 mm (4.76) |
| Shadow Hand | 7 of 24 | 7 of 7 | 8.4° (17°) | not run |
| 100 random bodies | 700 of 805 | 691 of 700 | 0.67° (117°) | 1.10 mm (68) |

Everything in a row is with this camera: the skeleton, the model built from it, and the looks. The
test arm is the small one in `tests/arm.py`. The Panda reaches with its hand, because neither
finger was found.

What that says:

- Reaching lands one to two millimetres from the point after a look, about ten times the plain
  camera.
- The skeleton is the weak part now, not the reach. To see a whole robot in one picture this camera
  stands one to two metres off, where its noise is 3 to 10 mm. Short travel on a small part, like
  the Panda's fingers, is lost in that. In 45 of the 100 random bodies every joint was reported and
  right, against 79 with the plain camera.
- A hand is out of its reach. A finger joint is a few centimetres long and the camera cannot come
  closer than 25 cm.
- The check in other poses was set up on the plain camera. With this one, on the random bodies, it
  left out 19 joints of which 8 were wrong, and 32 wrong ones got through.
- Freeing a caught part failed 13 times out of 16 on the G1 with this camera.
- Scanning the robot from close and stitching the pictures, the way a phone walked round it would,
  is the way out and is not built.

### What is not solved

- A limb that has to go round its own body. The model knows its surface to a few millimetres, which
  is too rough to plan between its own parts, and every attempt to plan with it made reaching
  worse. So with nothing else around it does what it did before: go straight, and if a motor stops,
  back out and try another way. 15 of 1060 reaches on the random bodies end against the body.
- Finding a way through clutter fails for about one reach in four on the arm and the humanoid. The
  planner is a plain two-tree search in joint space with what was seen as obstacles, and it gives
  up after a fixed number of tries.
- Things are seen once, before the move. Nothing that moves afterwards is noticed.
- A wrong joint still gets through the check if no pose the robot can reach shows the difference.

What the simulation leaves out, and a real robot will not:

- Servos here are ideal. No sag under load, no backlash, no missed steps.
- The robot is held by its base. A legged robot has to be on a stand.
- The camera rig is calibrated and sees from twenty sides. A phone walked around a robot is neither.
- One motor moves one joint. Coupled joints and tendons are not handled.
- Travel is measured from the start pose, so it stops early where the robot would hit itself.
- A round part turning about its own length looks the same to a depth camera. If nothing off-centre
  rides on it, that motor is reported as not seen.
- A servo here checks for contact every hundredth of a radian. A part can slip past a thin edge one
  way and catch on it coming back, which is how the caught part above happened.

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

Everything seen is compared with the first look, so after every move the encoders have to say the
robot is back where that look was taken. If a part came back caught on another, it goes out again a
different distance and returns, and it says so if that does not free it.

Then the skeleton is put on trial (`lamportos/prove.py`). The robot goes to four poses it was not
measured in, a different share of every joint's travel each time, and steps each motor there. The
skeleton says where the carried points should land. If they do, the joint holds. If they land
somewhere else, the joint is measured again from scratch in that pose. An axis that two poses agree
on replaces the one from the start pose. A part is hung on the joint under which the measurements
from different poses agree, and if that puts it above a joint it was thought to ride on, the two
change places. A joint that fits nowhere is left out with the reason. Too little seen is not a
verdict either way.

The model is the skeleton plus the surface. Every point the cameras saw in the start pose is filed
under the last joint that carries it, small parts from the closest look taken of them. To say where
a point is now, the joints between it and the base are applied one after the other, each about its
own axis by what its encoder reads. There are no masses or forces in it.

Reaching runs the model the other way: damped least squares inside the travel each joint was seen
to have, from several starting guesses, rounded to whole ticks because that is what a servo takes.
If a turn is asked for, how far the part is turned from it is one more thing to bring to zero,
weighed by the size of the part so that turning it and moving it are counted in the same units.

Before it moves it looks at the space the limb will sweep. Points that stand well clear of its own
surface, in a clump and not as specks, are things. With none, it takes the answer that moves the
joints least among those that pass clear of the robot, goes straight, and if a motor stops short it
backs out and goes another way round, or moves the joints one at a time in another order. With
things, it plans (`lamportos/plan.py`): two trees grown towards each other in the limb's joint
space, where a pose is free if the limb's surface there stays a margin away from every point seen.
The way is shortened, followed in small steps, and the limb halts at the first stop. Where it was
stopped is remembered and planned around. If no way is found it does not move.

Then it looks. The cameras move in on the end of the limb, the model's idea of that part is fitted
onto what they see, and that says where the end really is and how it is turned. A few ticks further
on the model is off by nearly the same amount, so it is aimed that far to the other side and a small
second move takes the gap out. Later looks average what all of them say the model is off by. If a
look says the last correction made things worse, the correction is taken back.

## Run it

```sh
pip install -e ".[dev]"
pytest

python bench/robot.py path/to/robot.xml                 # skeleton of one model, joint by joint
python bench/reach.py path/to/robot.xml model.npz       # learn it, keep the model, reach with every limb
python bench/reach.py path/to/robot.xml model.npz 10 turn      # and arrive turned
python bench/clutter.py path/to/robot.xml model.npz     # the same reaches with loose things around
python bench/many.py 100 reach                          # random bodies, one process per core
python bench/picture.py path/to/robot.xml out.png
python bench/film.py path/to/robot.xml model.npz out.gif
```

Add `stereo` to `robot.py`, `reach.py` or `many.py` for the camera you can buy. A model learned
with one camera should not be used with the other.

The robot models are not in this repo. The ones in the table are from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie); any MJCF or URDF that
MuJoCo loads will do. `bench/bodies.py` makes the random ones.

MIT.
