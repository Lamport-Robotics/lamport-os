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
| Franka Panda, arm and gripper | 9 | 9 | 9 of 9 | 9 of 9 | 0.05° (0.19°), 0.42 mm | 0.12 % (0.24 %) |
| Unitree G1 | 29 | 27 | 27 of 27 | 27 of 27 | 0.08° (0.70°), 0.17 mm | 0.08 % (0.27 %) |
| Shadow Hand | 24 | 24 | 24 of 24 | 24 of 24 | 0.16° (0.97°), 0.02 mm | 0.03 % (0.97 %) |
| 100 random bodies | 805 | 783 | 783 of 783 | 783 of 783 | 0.08° (2.50°), 0.17 mm | 0.07 % (2.11 %) |

"Reported" is how many motors it was willing to give an answer for. The G1's two ankle rolls turn a
part about its own length and are not seen. In the random bodies the 22 that are missing are nearly
all joints jammed against another part in the start pose. "Rides on" is graded against the nearest
joint up the chain that was reported. In 82 of the 100 random bodies every joint was reported and
right; over all of them the 95th percentile is 0.28° on the axis and 0.34 % on the units.

A skeleton measured in one pose can be wrong in ways that pose cannot show. So every joint is tried
again in four other poses, and what the skeleton says a step will do either happens there or it does
not. What that changed:

- Shadow Hand. The two joints at the base of the thumb come out of the first pass in the wrong
  order. In another pose that shows, and they change places. All 24 are right.
- Panda and G1. Every joint held. Nothing was changed.
- Random bodies. Three joints in two bodies come out of the first pass wrong. One has its axis
  taken from another pose. One is a slider riding on a slider, which moves the same way whichever
  of the two carries it: it is hung where its part was seen to be once both had moved. One fits
  nowhere, is left out, and it says so. Nothing with the wrong parent or an axis more than 3° off
  gets through, the worst axis left is 2.5°, and no joint that was right was changed or left out.

A part can come back from a test move caught on its neighbour, a few degrees short of the start
pose, and everything after that would be measured from there. Discovery reads the encoders on the
way back, and if it is not back it goes out again and returns until it is. That happened once on
the G1 and 13 times on the Shadow Hand, and every time the part came free.

The G1 took 716 looks, the Panda 164, the Shadow Hand 1094.

The picture is the G1 as it came out: grey is what never moved, each colour is what one joint carries,
each line is an axis. One run each, camera noise seeded, so the last digit moves from run to run.

### Reaching

Each limb is sent to points it is only shown. A target is made by sending the limb somewhere at
random, asking the simulator where its end really is, and going back to the start pose; the reach
gets that point and nothing else. Poses the limb cannot get to without running into the robot are
drawn again. The miss is the simulator's: how far the end of the limb really is from the point.

| body | limbs | reaches | without looking, median (worst) | one look | two looks |
|---|---|---|---|---|---|
| Franka Panda | 2 fingertips | 60 | 2.01 mm (6.57) | 0.07 mm (0.17) | 0.06 mm (0.17) |
| Unitree G1, 1.45 m across | 2 hands, 2 feet | 60 | 2.21 mm (11.27) | 0.13 mm (0.36) | 0.12 mm (0.29) |
| Shadow Hand | 5 fingertips | 60 | 0.18 mm (0.44) | 0.03 mm (0.13) | 0.03 mm (0.12) |
| 100 random bodies, about 0.78 m across | 266 | 1064 | 0.25 mm (66.11) | 0.09 mm (1.17) | 0.08 mm (1.02) |

"Without looking" is the model alone: solve, move, done. A look is one close-up of the end of the
limb and one small move to take out the gap it shows. After one look the 95th percentile is 0.15 mm
on the Panda, 0.31 on the G1, 0.08 on the Shadow Hand and 0.25 on the random bodies.

No reach in the table is more than 1.17 mm out after a look. On the random bodies the model alone
leaves 22 of the 1064 more than 2 mm out, and the look brings in every one of them.

A limb with joints to spare has many ways to hold its end on the same point, and the shortest one
on paper can end inside the robot. When a motor stops short the limb backs out and takes the next
way, and only when none goes straight does it move its joints one at a time. That happened 109
times in the 1064 reaches, and 29 times in the G1's 60. None of them ended short.

<p align="center"><img src="media/hand.gif" alt="Shadow Hand putting one fingertip after another on points it is shown" width="420"></p>

### Arriving turned the right way

A target can also say how the part should be turned when it gets there. The same reaches, with the
turn the limb had in the pose the target was made from:

| body | reaches | without looking | one look | two looks |
|---|---|---|---|---|
| Franka Panda | 60 | 1.96 mm, 0.26° | 0.12 mm, 0.09° | 0.10 mm, 0.08° |
| Unitree G1 | 60 | 2.86 mm, 0.50° | 0.16 mm, 0.07° | 0.14 mm, 0.07° |
| Shadow Hand | 60 | 0.19 mm, 0.17° | 0.05 mm, 0.12° | 0.04 mm, 0.11° |
| 100 random bodies | 1064 | 0.25 mm, 0.09° | 0.10 mm, 0.04° | 0.09 mm, 0.04° |

Medians. After one look the worst on the Panda is 0.34 mm and 0.23°, on the Shadow Hand 0.20 mm and
0.32°, on the G1 1.43 mm and 0.30°. On the random bodies the 95th percentile is 0.31 mm and 0.13°,
the worst 1.55 mm and 0.63°.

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
| Franka Panda | 40 | 39 | 1 | 0 | 1 |
| Unitree G1 | 32 | 31 | 0 | 1 | 0 |
| Shadow Hand | 20 | 20 | 0 | 0 | 0 |

The same reaches without the look, going straight and trying another way when stopped:

| body | reaches | got there, touched nothing | got there, touched something | did not get there | times an object was hit |
|---|---|---|---|---|---|
| Franka Panda | 40 | 11 | 29 | 0 | 5902 |
| Unitree G1 | 32 | 17 | 15 | 0 | 2254 |
| Shadow Hand | 20 | 7 | 10 | 3 | 27528 |

"Got there" is under 2 mm after the looks. Where it found no way it stayed where it was instead of
pushing. That happened once, on the G1: every way of holding that point puts the limb within a
grain of an object, which it takes for touching. Where it got there the miss is the same as with
nothing around.

With things about, which way the limb ends up matters more than which is shortest. It works out up
to 64 ways of holding its end on the point, keeps the ones that leave it the most room, and looks
for a way to all of them at once.

In the film every frame is what the cameras see at that moment. The colours come from the model:
each point takes the colour of the joint the model says carries the surface there, and what the
model cannot place on the robot is pale. The number is the simulator's.

### With a depth camera you can buy

The numbers above are the plain camera's: it moves in as close as it likes and its error is a
thousandth of the distance. `STEREO` in `lamportos/sim.py` is a stereo depth camera as the small
ones are sold, on a rig that stays where it is put:

- nothing closer than 25 cm, 640 pixels across 60°
- depth noise of 2.5 mm at a metre in one frame, growing with the square of the distance
- a look is 16 frames averaged while nothing moves, and three tenths of the noise is taken to be
  the same in every frame, so it does not average out
- every placement is known to a millimetre and a tenth of a degree, and two looks from the same
  place are off by the same amount

These are assumptions taken from data sheets, not measurements of one camera.

| body | joints reported | rides on | axis, median (worst) | reach after one look, median (worst) |
|---|---|---|---|---|
| test arm, 5 joints | 5 of 5 | 5 of 5 | 0.09° (0.42°) | 1.00 mm (2.26) |
| Franka Panda | 9 of 9 | 9 of 9 | 0.13° (0.74°) | 1.20 mm (17.85) |
| Unitree G1 | 29 of 29 | 29 of 29 | 0.24° (0.60°) | 1.41 mm (3.24) |
| Shadow Hand | 23 of 24 | 20 of 23 | 2.23° (42°) | 1.48 mm (5.53) |
| 100 random bodies | 772 of 805 | 771 of 772 | 0.25° (14.85°) | 0.98 mm (17.83) |

Everything in a row is with this camera: the skeleton, the model built from it, and the looks. The
test arm is the small one in `tests/arm.py`.

What that says:

- An arm and a humanoid come out whole. The G1's ankle rolls, which the plain camera misses, are
  found here. In 74 of the 100 random bodies every joint was reported and right, against 82 with
  the plain camera.
- Reaching lands about a millimetre from the point, ten times the plain camera. That is how well
  the camera's own place is known, and a look cannot do better than that. On the random bodies one
  look is no better than the model alone, 0.98 mm against 0.88 mm in the median. What it buys is
  the tail: the 95th percentile goes from 4.15 mm to 2.12.
- Five joints in the random bodies are 3 to 15° off and pass the check in other poses. What the
  check can tell apart is set by the camera's noise.
- A hand is at the edge of what this camera resolves. A finger joint is a few centimetres long and
  the camera cannot come closer than 25 cm. 23 of the Shadow Hand's 24 joints are found, three of
  them hang on the wrong parent, and the axes are a few degrees off.

`HANDHELD` is the same camera used the hard way: one frame for a look, and put down afresh for
every look, so no two looks share their placement error. The test arm still comes out whole, its
axes 0.75° off in the median and 3.8° at worst, and the Panda loses one finger. Nothing lines the
pictures up with each other yet, the way scanning a robot with a phone would need, so this is
where it is weakest.

### What is not solved

- A joint that is jammed in the start pose is not measured, and is not tried again in the other
  poses: 22 of 805 in the random bodies.
- Travel is measured from the start pose, so it stops early where the robot would hit itself
  there. On the G1 the travel is right for 15 of the 27 joints.
- A pose within a grain of a thing, about 5 mm on an arm, counts as touching it: at that distance
  the model cannot tell the two apart. A point that can only be held that way is not gone to.
- Things are seen once, before the move. Nothing that moves afterwards is noticed.
- With the stereo camera a joint a few degrees off still passes the check, and a hand is not
  measured well enough to use.
- A camera carried by hand, with nothing to line its pictures up.

What the simulation leaves out, and a real robot will not:

- Servos here are ideal. No sag under load, no backlash, no missed steps.
- The robot is held by its base. A legged robot has to be on a stand.
- The camera rig is calibrated and sees from twenty sides.
- One motor moves one joint. Coupled joints and tendons are not handled.
- A round part turning about its own length looks the same to a depth camera. If nothing off-centre
  rides on it, that motor is reported as not seen.
- A servo here checks for contact every 0.002 rad. A part can still slip past a thin edge one way
  and catch on it coming back, which is how the caught parts above happened.

## How it works

One motor at a time. Step it a little, look, step further, until the motion is easy to measure. Fit the
rigid motion of whatever left its place (point-to-plane ICP, so a surface is free to slide along
itself), then read the joint out of that motion: a rotation gives a hinge and its axis, a pure
translation gives a slider. The encoder change over the same step gives the units.

Small parts get a second, closer look. On a humanoid a finger is a few pixels from afar, so the
cameras move in on whatever moved and the measurement is repeated there. If the measurement from
afar was too poor to follow up close, the close one starts from nothing.

A part that moves over its neighbour hides a strip of it, and a strip that went missing looks like
one that left. So the looks taken on the way are kept, and one more is taken with the joint turned
the other way. What any of them shows still in its place was not carried, and the motion is fitted
again without it.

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
move: the ones that buy it more travel. What was held aside was not in its view, so it says nothing
about whether it carries that.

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

Each of the four poses is also looked at whole. How a joint moves does not always say what it rides
on: a slider on a slider goes the same way whichever of the two carries it. Where its part is once
both have moved does, so a joint is hung elsewhere if that is where its part was seen in two poses
or more.

The model is the skeleton plus the surface. Every point the cameras saw in the start pose is filed
under the last joint that carries it, small parts from the closest look taken of them. To say where
a point is now, the joints between it and the base are applied one after the other, each about its
own axis by what its encoder reads. There are no masses or forces in it. The end of a limb is picked
among points that moved into empty space when their joint was measured. A face that slides along
itself looks the same as a neighbour's face the part moved over, and neither is taken for an end.

Reaching runs the model the other way: damped least squares inside the travel each joint was seen
to have, from several starting guesses, rounded to whole ticks because that is what a servo takes.
If a turn is asked for, how far the part is turned from it is one more thing to bring to zero,
weighed by the size of the part so that turning it and moving it are counted in the same units.

Before it moves it looks at the space the limb will sweep. Points that stand well clear of its own
surface, in a clump and not as specks, are things. With none, it keeps every way of holding the
point there that the model expects to land, and tries them straight, the shortest move first. If a
motor stops short it backs out and takes the next. Only when none goes straight does it move the
joints one at a time, in one order after another. With things, it plans (`lamportos/plan.py`): two
trees grown towards each other in the limb's joint space, where a pose is free if the limb's
surface there stays a margin away from every point seen. Of all the ways to hold the point it keeps
the ones with the most room around the limb, and the second tree grows from all of them, so the way
ends at whichever can be got to. It is shortened, followed in small steps, and the limb halts at
the first stop. Where it was stopped is remembered and planned around. A search that
gets nowhere is begun again from nothing and given longer. If there is still no way it does not
move.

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

Add `stereo` to `robot.py`, `reach.py` or `many.py` for the camera you can buy, or `handheld` for
that camera put down afresh for every look. A model learned with one camera should not be used with
another.

The robot models are not in this repo. The ones in the table are from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie); any MJCF or URDF that
MuJoCo loads will do. `bench/bodies.py` makes the random ones.

MIT.
