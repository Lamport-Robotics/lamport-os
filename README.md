# LamportOS

Put it on a robot it has never seen. It moves each motor a little, watches what happens through a
depth camera, and works out its own body: every joint, what rides on what, where its hands are.
After that any brain can drive it. A language model gets ten tools. A policy gets seven numbers.
Neither is told a joint name, because there are none.

<p align="center"><img src="media/reach.gif" alt="Unitree G1 putting each foot and each hand on a point it is shown, as the depth cameras see it" width="560"></p>

Every number here was measured in simulation unless it says otherwise. One real robot has been
reached so far, and only its motors: [On a real robot](#on-a-real-robot) says how far that went.
No real robot has been learned yet. The simulated robots sit
behind the same four calls a real one has to offer, the motors come in a shuffled order, and each
reports in ticks with its own scale, sign and zero, so nothing in the numbers gives the body away.
What the simulation leaves out is [listed below](#what-is-not-solved).

## Try it

No robot needed. The models are from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

```sh
git clone https://github.com/Lamport-Robotics/lamport-os && cd lamport-os
pip install -e .
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie

lamportos check sim:mujoco_menagerie/franka_emika_panda/panda.xml
lamportos learn sim:mujoco_menagerie/franka_emika_panda/panda.xml -o panda.npz
```

`learn` is the whole thing. It ends by saying what it found:

```
motor 0: hinge, moved it 0.436, measured from afar
motor 1: hinge, moved it 0.396, measured close up
motor 2: hinge, moved it 0.552, measured from afar
motor 3: hinge, moved it 0.476, measured close up
motor 4: hinge, moved it 0.601, measured close up
motor 5: hinge, moved it 0.388, measured from afar
motor 6: hinge, moved it 0.435, measured from afar
motor 7: slider, moved it 0.013, measured close up
motor 7: it moves another part too, a slider. That one goes by 8
4 pairs need a second look
185 looks and 248 moves: about 5 minutes on a robot that turns 1 rad/s and takes 0.5 s a look
9 joints, 3 limbs, about 0.82 m across
  joint  5  hinge  on the base  -2.899 to +2.899 rad
  joint  6  hinge  on joint 5   -1.764 to +1.764 rad
  joint  0  hinge  on joint 6   -2.900 to +2.900 rad
  joint  2  hinge  on joint 0   -1.502 to +1.319 rad
  joint  1  hinge  on joint 2   -2.899 to +2.899 rad
  joint  4  hinge  on joint 1   -2.183 to +1.353 rad
  joint  3  hinge  on joint 4   -3.683 to +2.112 rad
  joint  7  slider on joint 3   -0.040 to +0.000 m
  joint  8  slider on joint 3   -0.040 to +0.000 m, goes with joint 7: one motor moves both
  hand0: 7 joints, end at [0.5546, 0.0054, 0.5166], a hand that opens to 80 mm
  finger1: 8 joints, end at [0.6174, 0.0101, 0.556]
  finger2: 8 joints, end at [0.4993, 0.0104, 0.557]
worked out in 3.2 minutes of this computer's time, kept in panda.npz
```

Motor 7 is the gripper. One motor moves both fingers, and it found both. The file it wrote is all
there is to keep. From here:

```sh
lamportos show   panda.npz                 # the lines above again
lamportos export panda.npz panda_urdf/     # a URDF with meshes, for the tools that want one
python examples/any_brain.py panda.npz sim:mujoco_menagerie/franka_emika_panda/panda.xml
python bench/carry.py mujoco_menagerie/franka_emika_panda/panda.xml panda.npz
```

The last one sets a can on a shelf and has the robot find it, pick it up and put it on another
shelf, through the same calls a language model would make.

## Your robot

If its motors are Feetech or Dynamixel servos on a USB adapter, and you have a depth camera or
two to stand around it, there is nothing to write:

```sh
pip install -e ".[servos,realsense]"       # or oak, or iphone
lamportos find                             # what answers on the serial ports and on this network, which cameras are plugged in
lamportos learn auto -o robot.npz          # all of it, taken for one robot
```

Nobody measures where the cameras stand. The robot moves, each camera finds the lines its joints
turn about, and those lines are the same lines whoever looks at them. That path has been run from
end to end with a simulated robot behind the same bytes and the same pictures, and on no serial
bus and no camera yet. [docs/your-robot.md](docs/your-robot.md) says what it does to your servos first.

If the servos sit behind a ROS 2 controller and the bus cannot be got at, `lamportos.bridged`
reaches them through rosbridge, with nothing of ROS on your computer.
`examples/behind_ros.py` is the dozen lines it takes. `lamportos find` names such a robot too. It
tries every address of your own network once on the port rosbridge listens on, and moves nothing.
This is the one path that has met a real robot.

If the robot carries its depth camera, that one camera is enough and nothing has to stand around
it: `lamportos.aboard.Aboard`, and `examples/camera_on_the_arm.py` for a robot behind ROS 2.
[What that was worth](#a-camera-the-robot-carries) in simulation is below. It has not run on a real robot.

Anything else is one class with four things in it. It does not inherit from anything.

```python
class MyRobot:
    motors = 6                                  # how many answer on the bus
    def read(self): ...                         # where every motor is, in the servo's own ticks
    def command(self, ticks): ...               # send them all somewhere, return when they have stopped
    def see(self, centre=None, radius=None): ...   # (n, 3) points from the depth cameras, in metres

def connect():
    return MyRobot()
```

```sh
lamportos check my_robot:connect               # says in plain words what does not add up
lamportos learn my_robot:connect -o robot.npz
```

No URDF, no joint names, no units, no kinematics. [docs/your-robot.md](docs/your-robot.md) says what
each call has to get right, where to put the cameras, and what to set on the servos before the
first run so that a joint finding its end stop does no harm.

## Any brain

A learned robot is driven through `lamportos.Robot`. There are two ways in, and neither has a
joint in it.

**Tools, for a model that talks.** Ten of them: `describe`, `look`, `where`, `reach`, `nudge`,
`close`, `take`, `put`, `move`, `home`. `describe` is what the robot found out about itself:
its joints, its limbs, which limbs end in a hand and how wide that opens. `look` is what the cameras
see that is not the robot. The rest move it. Lengths are metres in the frame of the cameras.

```python
from lamportos import Robot, call, tools

robot = Robot(body, model)
tools("anthropic")          # the same ten as Claude wants them; "openai" and "mcp" are the others
call(robot, "take", {"limb": "hand0", "at": [0.51, -0.54, 0.26], "wide": 0.04})
```

What a brain sends is checked against the tool's own description before anything moves. A wrong
argument comes back as a sentence saying what was wrong.

Without writing a loop at all:

```sh
lamportos mcp   robot.npz my_robot:connect     # a Model Context Protocol server on stdin and stdout
lamportos serve robot.npz my_robot:connect     # the same tools over HTTP: GET /tools, POST /call
```

`claude mcp add robot -- lamportos mcp robot.npz my_robot:connect` puts the robot's tools next to
Claude's own. `examples/claude_brain.py` is the loop with the Anthropic SDK,
`examples/openai_brain.py` the same for anything that answers on `/v1/chat/completions` (Ollama,
llama.cpp, vLLM, OpenAI), and `examples/any_brain.py` the loop with the model left out, which runs
with no key.

**Seven numbers, for a policy that steers.** `lamportos.Steer` is the hand as the open robot
policies drive one: three numbers for how far to move it, three for how far to turn it, one for
how far shut. Out comes where it is, in the same seven.

```python
from lamportos import Steer

hand = Steer(robot)
hand.act(policy(hand.see(), camera_image))
```

Neither set of numbers has a joint in it, so a policy can be put on another arm with nothing
changed. [What that was worth](#one-policy-many-arms) when it was measured is below.

## What was measured

The robot in every number below is a MuJoCo model behind the four calls (`lamportos/sim.py`).
The cameras are ray-cast depth sensors with noise. Unless a line says otherwise it is the plain
one, which can go as close as it likes. A stereo camera as they are sold is [further
down](#with-a-depth-camera-you-can-buy). One run each, noise seeded, so the last digit moves from
run to run.

The numbers were not all taken at one commit. Where a section does not say: reaching and
arriving turned are from `bdd5570` and `5dda4b4`, the random bodies from `ba1a53e`, the stereo
camera's three robots from `5dda4b4`. What changed from there to `591d8fc` is for cameras that
stand still, and leaves the other cameras' pictures the same to the bit. `ab23162` and `1f69781`
changed the learning itself: parts chained on one motor, and the time a robot with many motors
takes. The [63 robots](#63-robots) were all learned again after that, in one run at `1ba2c7c`, and
the cans in their last column are from that same run. [Imago](#imago) is from `1f69781`.

### 63 robots

Every model in MuJoCo Menagerie that has joints and is not driven by muscles, learned from
nothing, one after the other, with no setting changed between them.

All 63 were learned. Between them they have 987 motors, which move 1030 parts. 916 of those parts
were found and 885 are right: the right kind of joint, on the right part, its axis within 3°. 40
robots came out whole, with every part found and right.

"Robot time" is what the moves and looks would take on a robot that turns one radian a second and
needs half a second for a look. Most arms are 3 to 6 minutes and the Unitree G1 is 18. Four of
the 63 are over half an hour: Stretch 32 minutes, ToddlerBot 38, Talos 49, and the fruit fly, with
102 joints, two and a half hours.

| robot | motors | parts found, of those that move | right | robot time | reach after one look | carried |
|---|---|---|---|---|---|---|
| **arms** | | | | | | |
| AgileX Piper | 7, moving 8 parts | 8 of 8 | 8 | 4 min | 0.11 mm (0.21) | 3 of 3 |
| ARX L5 | 7, moving 8 parts | 8 of 8 | 8 | 4 min | 0.09 mm (0.15) | 3 of 3 |
| Dynamixel 2R | 2 | 2 of 2 | 2 | 1 min | 0.26 mm (0.37) |  |
| Fanuc CRX-5iA | 6 | 6 of 6 | 6 | 5 min | 0.08 mm (0.11) |  |
| Flexiv Rizon 4 | 7 | 6 of 7 | 6 | 4 min | 0.07 mm (0.13) |  |
| Franka Panda | 8, moving 9 parts | 9 of 9 | 9 | 5 min | 0.06 mm (0.12) | 3 of 3 |
| Franka FR3 | 7 | 7 of 7 | 7 | 5 min | 0.10 mm (0.15) |  |
| Google Robot | 9 | 9 of 9 | 9 | 6 min | 0.09 mm (0.22) | 3 of 3 |
| I2RT YAM | 7, moving 8 parts | 8 of 8 | 8 | 4 min | 0.09 mm (0.15) | 3 of 3 |
| Kinova Gen3 | 7 | 7 of 7 | 7 | 4 min | 0.05 mm (0.10) |  |
| KUKA iiwa 14 | 7 | 6 of 7 | 6 | 4 min | 0.15 mm (0.42) |  |
| Low-cost robot arm | 6 | 6 of 6 | 6 | 3 min | 0.04 mm (0.04) | 3 of 3 |
| Rethink Sawyer | 7 | 7 of 7 | 7 | 6 min | 0.10 mm (0.12) |  |
| Robotis OMY | 6 | 5 of 6 | 5 | 5 min | 0.08 mm (0.15) |  |
| SO-101 | 6 | 6 of 6 | 6 | 3 min | 0.03 mm (0.04) | 3 of 3 |
| Seeed reBot arm | 7, moving 8 parts | 8 of 8 | 8 | 3 min | 0.08 mm (0.18) | no place to try |
| Trossen ViperX 300 S | 7, moving 8 parts | 8 of 8 | 8 | 4 min | 0.09 mm (0.25) | 3 of 3 |
| Trossen WidowX 250 S | 7, moving 8 parts | 8 of 8 | 8 | 4 min | 0.05 mm (0.11) | 3 of 3 |
| Trossen WidowX AI | 7, moving 8 parts | 8 of 8 | 8 | 4 min | 0.05 mm (0.06) | 3 of 3 |
| SO-ARM100 | 6 | 6 of 6 | 6 | 3 min | 0.04 mm (0.05) | 3 of 3 |
| UFactory Lite 6 | 7, moving 8 parts | 8 of 8 | 8 | 5 min | 0.29 mm (0.90) | 2 of 3 |
| UFactory xArm 7 | 12, moving 13 parts | 12 of 13 | 12 | 9 min | 0.13 mm (0.19) | 3 of 3 |
| Unitree Z1 | 7 | 7 of 7 | 7 | 3 min | 0.11 mm (0.13) | 3 of 3 |
| UR5e | 6 | 5 of 6 | 5 | 5 min | 0.10 mm (0.16) |  |
| UR10e | 6 | 5 of 6 | 5 | 5 min | 0.14 mm (0.22) |  |
| **two arms** | | | | | | |
| ALOHA 2 | 14, moving 16 parts | 16 of 16 | 16 | 9 min | 0.25 mm (1.53) | 3 of 3 |
| Franka FR3, two arms | 14 | 14 of 14 | 14 | 9 min | 0.22 mm (0.51) |  |
| **hands and grippers** | | | | | | |
| LEAP Hand | 16 | 16 of 16 | 16 | 8 min | 0.03 mm (0.08) |  |
| Robotiq 2F-85 | 7, moving 8 parts | 8 of 8 | 7 | 3 min | 0.02 mm (0.19) |  |
| Shadow DEX-EE | 12 | 10 of 12 | 8 | 11 min | 0.28 mm (1.03) |  |
| Shadow Hand | 24 | 23 of 24 | 23 | 14 min | 0.03 mm (0.06) | no place to try |
| Sharpa Wave | 22 | 22 of 22 | 22 | 12 min | 0.03 mm (0.08) |  |
| Tetheria Aero Hand | 11, moving 16 parts | 16 of 16 | 16 | 7 min | 0.03 mm (8.23) | no place to try |
| UMI gripper | 8 | 4 of 8 | 2 | 18 min | 0.04 mm (0.06) |  |
| Allegro Hand | 16 | 16 of 16 | 16 | 8 min | 0.04 mm (0.10) |  |
| **four legs** | | | | | | |
| ANYmal B | 12 | 12 of 12 | 12 | 7 min | 0.25 mm (0.44) |  |
| ANYmal C | 12 | 12 of 12 | 12 | 10 min | 0.47 mm (3.98) |  |
| Google Barkour v0 | 12 | 12 of 12 | 12 | 6 min | 0.27 mm (0.69) |  |
| Google Barkour vB | 12 | 12 of 12 | 12 | 6 min | 0.16 mm (0.41) |  |
| Boston Dynamics Spot | 12 | 12 of 12 | 12 | 5 min | 0.36 mm (0.58) |  |
| Spot with its arm | 19 | 19 of 19 | 19 | 11 min | 0.23 mm (0.77) | 0 of 3 |
| Unitree A1 | 12 | 12 of 12 | 12 | 6 min | 0.17 mm (0.41) |  |
| Unitree Go1 | 12 | 12 of 12 | 12 | 6 min | 0.15 mm (0.52) |  |
| Unitree Go2 | 12 | 12 of 12 | 12 | 5 min | 0.14 mm (0.45) |  |
| **two legs** | | | | | | |
| Agility Cassie | 20 | 18 of 20 | 17 | 20 min | 0.18 mm (3.69) | no place to try |
| Apptronik Apollo | 32 | 32 of 32 | 30 | 23 min | 0.17 mm (0.66) | no place to try |
| Berkeley Humanoid | 12 | 12 of 12 | 12 | 5 min | 0.12 mm (0.17) |  |
| Booster T1 | 23 | 23 of 23 | 23 | 12 min | 0.17 mm (0.28) |  |
| dyna Taku | 31, moving 33 parts | 28 of 33 | 28 | 27 min | 0.10 mm (12.43) | 1 of 3 |
| Fourier N1 | 23 | 23 of 23 | 23 | 14 min | 0.21 mm (0.44) | no place to try |
| PAL Talos | 38, moving 44 parts | 26 of 44 | 22 | 49 min | 0.24 mm (0.88) | no place to try |
| PNDbotics Adam Lite | 25 | 23 of 25 | 23 | 25 min | 0.29 mm (0.57) | no place to try |
| Robotis OP3 | 20 | 20 of 20 | 20 | 11 min | 0.07 mm (5.10) |  |
| ToddlerBot | 35, moving 44 parts | 34 of 44 | 33 | 38 min | 0.04 mm (8.62) | no place to try |
| Unitree G1 | 29 | 29 of 29 | 29 | 18 min | 0.14 mm (0.80) |  |
| Unitree G1 with hands | 43 | 41 of 43 | 41 | 24 min | 0.10 mm (0.39) | 3 of 3 |
| Unitree H1 | 19 | 19 of 19 | 19 | 10 min | 0.24 mm (0.41) | no place to try |
| **on wheels** | | | | | | |
| Hello Robot Stretch 3 | 15, moving 20 parts | 9 of 20 | 7 | 32 min | 0.19 mm (4.71) |  |
| PAL TIAGo | 22 | 16 of 22 | 16 | 24 min | 0.03 mm (39.55) | 3 of 3 |
| PAL TIAGo, two arms | 25 | 20 of 25 | 20 | 18 min | 0.14 mm (4.93) | 2 of 3 |
| Rainbow Robotics RBY1 | 26, moving 28 parts | 24 of 28 | 24 | 19 min | 0.15 mm (0.56) | 2 of 3 |
| Stanford TidyBot | 17, moving 18 parts | 10 of 18 | 9 | 20 min | 0.11 mm (0.45) | 3 of 3 |
| **not a robot** | | | | | | |
| Fruit fly | 102 | 74 of 102 | 59 | 150 min | 0.04 mm (6.36) | no place to try |

"Reach" is a few points per limb, shown and gone to, median and worst after one look. "Carried" is
the bench in the next section. Every row, cans included, is from one run of all 63 at `1ba2c7c`.

Where it falls short, and it says so itself in every case but the wrong joints:

- **A round wrist.** UR5e, UR10e, KUKA iiwa, Flexiv Rizon and Robotis OMY end in a bare flange that
  turns about its own length. The motor turns, nothing is seen to move, and it is listed as not seen.
  A camera the robot carries [does see it](#a-camera-the-robot-carries).
  Wheels and casters are the same: 14 of the parts missing on the five robots that drive, and four
  more in the wheeled base under dyna Taku.
- **One motor, a chain of parts.** The linkage grippers on TidyBot and Talos, two fingers on RBY1,
  the telescoping arm on Stretch, a plantar rod and a foot crank on Cassie, the drive gears on nine
  of ToddlerBot's joints. These parts are missing.
- **Talos.** 26 of its 44 parts were found and 22 are right. 13 motors were measured, did not do in
  other poses what the measurement said, and were left out. That is the check working, and a robot
  it cannot drive.
- **Joints that are wrong.** 31, on ten robots, and these it does not know about: 15 on the fruit
  fly, 4 on Talos, 2 each on Apollo, the Shadow DEX-EE, Stretch and the UMI gripper, and 1 each on
  Cassie, the Robotiq gripper, TidyBot and ToddlerBot. Apollo's are two joints of its left wrist.
  ToddlerBot's is one of the two motors that turn its waist together, and the other was not found.
- **Small hands.** Two joints of one finger of the Shadow DEX-EE were not found, beside its two
  wrong ones. One thumb joint of the Shadow Hand and the first thumb joint of each hand on the G1
  were not seen.
- **The UMI gripper** is a gripper held in the air on six joints that all sit in one place. 4 of
  its 8 joints were found and 2 are right.
- **The fruit fly** is not a robot and is in the collection. 74 of its 102 joints were found and 59
  are right. The 15 wrong ones are in the abdomen, the head and two legs. The 28 not found are the
  wings, the antennae, the mouthparts and, for most of the rest, the last segments of the legs.

The worst reach in a row is one point on one limb. It is millimetres where a joint in the limb is
wrong or missing, 12 mm on dyna Taku and 9 on ToddlerBot. It is also millimetres on three robots
whose found joints are all right: 8 mm on the Aero Hand, 5 on the Robotis OP3 and 40 on TIAGo.
Those three have not been looked into.

### Imago

Imago is our own humanoid: 1.5 m tall, 42 motors. It is not in Menagerie and LamportOS was not
built against it. It was learned once, hung on a stand, with no setting changed.

| robot | motors | parts found, of those that move | right | robot time | reach after one look | carried |
|---|---|---|---|---|---|---|
| Lamport Imago | 42, moving 52 parts | 52 of 52 | 51 | 26 min | 0.13 mm (0.51) | 3 of 3 |

Every part was found, and nothing was reported that is not there: the legs, the waist, the neck,
both arms and the hands. Each hand has six motors, and five of them bend a finger whose second
knuckle is tied to the first. All twelve finger motors are right, to 0.1 mm and 0.5°. All ten tied
knuckles were found as joints on their own fingers, within 0.2 mm of where they are. Nine have
their axis within 2.1°. The tenth is 3.8° off, and the count above takes 3° as right: a tied
knuckle is measured over a tenth of a radian, which is little to take a direction from.

Both feet, the head and all ten fingertips went to the points they were shown to within 0.5 mm.
The can was taken from one place and put down at another three times out of three, and stood 2 to
14 mm from where it was meant to.

The two joints furthest out are the left shoulder's turn about the arm's own length, 12.7 mm, and
the right hip's turn about the leg's, 10.9 mm and 4% in its rate. A limb hanging straight turns
about its own length there and shows little of it. A look at the hand or the foot makes up for
that, which is why the reach above is what it is.

One run, at commit 1f69781, 26 minutes of robot time. The run before it, at 33fe832, took 77. It
found 41 of the 52 parts, had three finger joints wrong and seven tied knuckles unnoticed, reported
a slide at the right shoulder that is not there, and the can did not stay in the hand once. Of the
51 minutes saved, 19 were looks at pairs of joints to see which carries which, and 28 were joints
measured again from scratch in other poses. The twelve finger motors were also measured on their
own under four different draws of camera noise. All 88 parts were found, the worst of them 0.2 mm
and 3.4° off.

### Picking something up

<p align="center">
<img src="media/carry.gif" alt="Franka Panda taking a can off one shelf and setting it on another, as the depth cameras see it" width="400">
<img src="media/humanoid.gif" alt="Unitree G1 doing the same with a three-finger hand" width="400">
</p>

A can stands on a small shelf, and there is a second shelf with nothing on it. The bench puts both
where this robot's hand can get to from above, which it works out from the learned model, and
sizes the can to the hand. After that the robot is on its own: it looks, finds the can, takes it
and puts it down, through the calls a language model gets. The simulator says where the can ended
up. Done means let go of and standing on the other shelf, within 20 mm of the mark.

Three scenes for every robot that has a hand on an arm, in the last column of the table above.
22 robots had somewhere to try. Of 66 scenes 58 were done, and 17 robots did all three. Where the
can was put down it stands 2.6 mm from the mark in the median, 12.7 mm at the 95th percentile and
19.4 at worst. "No place to try" is the bench's: it found no spot that hand can come down on from
above. Spot's arm did none of its three.

A hand here is whatever the model shows can close on something: two fingers that meet, three, or
one jaw against a palm. The G1's is three fingers with two joints each, and its motors come in the
same shuffled order as every other.

What the simulation does not do is squeeze. The can goes with the hand from the moment two parts
press on it from opposite sides, and stays behind when they stop. Whether a real grip would hold
is not in these numbers.

### One policy, many arms

The other way in. A policy is shown where the top of the can and the goal are from the hand and
how far shut the hand is, and answers with how far to move the hand and whether to shut it,
through `lamportos.Steer`. The scene is the one above, sized and placed for each hand. Each arm is
first brought over its can by `reach`. From there to letting go, every move is the policy's.

Two policies were put on every arm with a two-finger hand that had a place to try, four scenes
each, with nothing changed from one arm to the next:

- **A rule**, forty lines written by hand in `bench/policy.py`. Nothing in it is about an arm.
- **A small net**, two layers, shown that rule carrying the can 40 times on the Panda: 1979
  moves. After training its move is 1.75 mm from the rule's and it has the hand right 99.8 % of
  the time.

| arm | the rule | the net |
|---|---|---|
| Franka Panda, the one the net was shown | 4 of 4 | 2 of 4 |
| AgileX Piper | 4 of 4 | 1 of 4 |
| ALOHA 2 | 4 of 4 | 2 of 4 |
| dyna Taku | 4 of 4 | 0 of 4 |
| I2RT YAM | 4 of 4 | 0 of 4 |
| Stanford TidyBot | 4 of 4 | 0 of 4 |
| Trossen ViperX 300 S | 4 of 4 | 3 of 4 |
| Trossen WidowX 250 S | 4 of 4 | 1 of 4 |
| ARX L5 | 2 of 4 | 0 of 4 |
| Google Robot | 2 of 4 | 0 of 4 |
| Rainbow Robotics RBY1 | 2 of 4 | 1 of 4 |
| Trossen WidowX AI | 2 of 4 | 2 of 4 |
| PAL TIAGo | 0 of 4 | 0 of 4 |
| PAL TIAGo, two arms | 0 of 4 | 0 of 4 |
| UFactory Lite 6 | 0 of 4 | 0 of 4 |
| 15 arms | 40 of 60 | 12 of 60 |

The rule is the result. The same forty lines carried the can on eight arms every time and on
twelve at least twice, arms with six joints and with seven, because what it reads and what it
sends has no joint in it. It goes in straight lines and plans nothing, so it does worse than
`take` and `put` do on the same arms. Why it carried nothing on three of them has not been looked
into.

The net is not one. It does not do the task on the arm it was shown, 2 of 4, and so says nothing
about going from one arm to another. A move that is 1.75 mm out changes what it sees next, and
after a few of those it is somewhere the 40 carries never were. No open policy, pi0 or GR00T or
SmolVLA, has been put through `Steer`.

The models are the ones learned at 9c311ea, the bench is at ba1a53e.

### A language model

The same task, and nothing to go on but the tools: *"There is a can standing on a shelf near you,
and a second shelf with nothing on it. Put the can on the empty shelf, then go back to the pose you
started in."* The brain is not told what robot it has, what a can looks like to a depth camera or
where anything is. When it hangs up, the simulator says where the can is. What the model says it did
is not counted.

| brain | robot | scenes | can on the other shelf and robot back in its start pose | tool calls |
|---|---|---|---|---|
| Claude Haiku 5.5 | Franka Panda | 3 | 3 of 3 | 11 to 12 |
| Claude Sonnet 5.5 | Franka Panda | 3 | 3 of 3 | 8 to 9 |
| Claude Opus 5.5 | Franka Panda | 3 | 3 of 3 | 8 to 11 |
| Claude Haiku 5.5 | SO-101, Google Robot, ALOHA 2 | 1 each | 3 of 3 | 9 to 14 |
| Claude Sonnet 5.5 | SO-101, Google Robot, ALOHA 2 | 1 each | 3 of 3 | 7 to 8 |
| Claude Haiku 5.5, Sonnet 5.5, Opus 5.5 | Unitree G1 with its three-finger hands | 1, the same for each | 3 of 3 | 8, 7 and 14 |
| qwen2.5vl:7b, on this computer | Franka Panda | 10 | 2 of 10 | |

Claude was a fresh agent in Claude Code for every scene, with no sight of this repo: it was given
the address of `lamportos serve` and the task, and told to use `GET /tools` and `POST /call` and
nothing else. Eighteen runs, eighteen done, the can 0.7 to 5.2 mm from the mark. The models were not
told which limb is a hand or which thing is the can. On the G1 they had ten limbs to choose from,
two of them hands, and legs they left alone.

That is not the loop in `examples/claude_brain.py`. That one goes through the Anthropic API, its tool
format is tested here, and it has not been run against the API: there was no key at hand.

The local model is `qwen2.5vl:7b` on Ollama, through `examples/openai_brain.py`, on ten scenes it
was not tried on before. It did 2 of the 10. The wording it is given was settled on five other
scenes first, where the same model did anything from none to three of five from one run to the
next. The tools answered it correctly every time. A 7B model is not a
brain to hand a robot to, and these tools do not make it one.

Every brain was asked afterwards what in the tools had been unclear, and that went back into them:
`look` says which hands fit a thing, how far a can stands up from its shelf and what is the robot's
own surface, `describe` says where every joint is now, and a tool that could not do what it was
asked says why. So the runs were not all on one commit. Between them the tools' wording changed,
and before the G1 runs the way a hand of many joints shuts.

### Reaching

Each limb is sent to points it is only shown. A target is made by sending the limb somewhere at
random, asking the simulator where its end really is, and going back to the start pose. The reach
gets that point and nothing else. The miss is the simulator's.

| body | limbs | reaches | without looking, median (worst) | one look | two looks |
|---|---|---|---|---|---|
| Franka Panda | 2 fingertips | 60 | 1.36 mm (4.28) | 0.06 mm (0.18) | 0.05 mm (0.16) |
| Unitree G1, 1.45 m across | 2 hands, 2 feet | 60 | 1.84 mm (6.67) | 0.12 mm (0.44) | 0.09 mm (0.43) |
| Unitree G1 with hands | 2 feet, 6 fingertips | 48 | 1.68 mm (7.22) | 0.08 mm (1.62) | 0.06 mm (1.16) |
| Shadow Hand | 5 fingertips | 60 | 0.12 mm (0.71) | 0.03 mm (0.10) | 0.03 mm (0.07) |
| 100 random bodies, about 0.78 m across | every limb end | 1112 | 0.28 mm (66.11) | 0.09 mm (42.41) | 0.08 mm (42.41) |

"Without looking" is the model alone: solve, move, done. A look is one close-up of the end of the
limb and one small move to take out the gap it shows. After one look the 95th percentile is 0.16 mm
on the Panda, 0.26 on the G1, 0.25 on the G1 with hands and 0.09 on the Shadow Hand.

A limb with joints to spare has many ways to hold its end on the same point, and the shortest one
on paper can end inside the robot. When a motor stops short the limb backs out and takes the next
way, and only when none goes straight does it move its joints one at a time.

<p align="center"><img src="media/hand.gif" alt="Shadow Hand putting one fingertip after another on points it is shown" width="420"></p>

### Arriving turned the right way

A target can also say how the part should be turned when it gets there. The same reaches, with the
turn the limb had in the pose the target was made from:

| body | reaches | without looking | one look | two looks |
|---|---|---|---|---|
| Franka Panda | 60 | 1.66 mm, 0.28° | 0.08 mm, 0.10° | 0.08 mm, 0.09° |
| Unitree G1 | 60 | 1.95 mm, 0.39° | 0.17 mm, 0.08° | 0.15 mm, 0.08° |
| Unitree G1 with hands | 48 | 1.42 mm, 0.32° | 0.11 mm, 0.10° | 0.08 mm, 0.09° |
| Shadow Hand | 60 | 0.12 mm, 0.19° | 0.04 mm, 0.13° | 0.04 mm, 0.13° |
| 100 random bodies | 1112 | 0.28 mm, 0.09° | 0.11 mm, 0.04° | 0.10 mm, 0.04° |

Medians. After one look the worst on the Panda is 0.24 mm and 0.32°, on the G1 0.43 mm and 0.16°,
on the G1 with hands 0.52 mm and 0.27°, on the Shadow Hand 0.16 mm and 0.36°.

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
| Franka Panda | 40 | 40 | 0 | 0 | 0 |
| Unitree G1 | 32 | 30 | 0 | 2 | 0 |
| Shadow Hand | 20 | 19 | 1 | 0 | 1 |

The same reaches without the look, going straight and trying another way when stopped:

| body | reaches | got there, touched nothing | got there, touched something | did not get there | times an object was hit |
|---|---|---|---|---|---|
| Franka Panda | 40 | 22 | 18 | 0 | 2917 |
| Unitree G1 | 32 | 20 | 12 | 0 | 1315 |
| Shadow Hand | 20 | 7 | 10 | 3 | 14072 |

"Got there" is under 2 mm after the looks. Where it found no way it stayed where it was instead of
pushing. That happened twice, both on the G1. Where it got there the miss is the same as with
nothing around: 0.06 mm in the median on the Panda, 0.11 on the G1, 0.03 on the Shadow Hand.

These are from commit 6278d5b. Two commits before it the first table was worse, 11 of 20 on the
Shadow Hand and 5910 hits: a rule that keeps the robot from taking a side of itself it had not
seen for a thing was also throwing away every thing that lay against it. What it asks now is
whether the thing stays inside the outline of the part it touches (`tests/test_plan.py`).

With things about, which way the limb ends up matters more than which is shortest. It works out up
to 64 ways of holding its end on the point, keeps the ones that leave it the most room, and looks
for a way to all of them at once.

In the film every frame is what the cameras see at that moment. The colours come from the model:
each point takes the colour of the joint the model says carries the surface there, and what the
model cannot place on the robot is pale. The number is the simulator's.

### 100 random bodies

The robots above were all designed by somebody. `bench/bodies.py` makes bodies nobody designed: a
random tree of 3 to 12 joints, hinges and sliders, on a fixed base. A hundred of them, 805 joints.

| | |
|---|---|
| joints found | 803 of 805 |
| the right kind, hinge or slider | 802 |
| on the right part | 798 |
| bodies with every joint found, the right kind, on the right part, and no part that is not there | 90 of 100 |
| axis direction | 0.08° median, 0.34° at the 95th percentile, 93° worst |
| axis position | 0.18 mm median, 0.92 mm at the 95th, 25 mm worst |
| what a tick is worth | 0.08 % median, 0.40 % at the 95th, 68 % worst |
| looks per joint | 21.5 |

A skeleton measured in one pose can be wrong in ways that pose cannot show, so every joint is
tried again in other poses, and what the skeleton says a step will do either happens there or
does not. Here that mended one joint and left out four parts, and all four were parts that are
not there. Eleven more parts that are not there stayed in, in six bodies. Ten joints in eight
bodies are still wrong and were not noticed: the wrong part, the wrong kind, or an axis more than
3° off.

The reaches on these bodies are the last row of the two tables above. After one look 31 of the
1112 end more than 2 mm from the point, the worst 42 mm. In the 90 bodies that came out whole it
is 4 reaches and after a second look 2, the worst 5.8 mm.

### With a depth camera you can buy

The numbers above are the plain camera's: it moves in as close as it likes and its error is a
thousandth of the distance. `STEREO` in `lamportos/sim.py` is a stereo depth camera as the small
ones are sold:

- nothing closer than 25 cm, 640 pixels across 60°
- depth noise of 2.5 mm at a metre in one frame, growing with the square of the distance
- a look is 16 frames averaged while nothing moves, and three tenths of the noise is taken to be
  the same in every frame, so it does not average out
- where each camera stands is known to a millimetre and a tenth of a degree, it reads all its
  depths 0.2 % long or short, and two looks from the same place are off by the same amount

These are assumptions taken from data sheets, not measurements of one camera. In this section
there are still twenty of them and they still move in, as near as 25 cm. Cameras that stand
still, and that nobody has placed, are the [next section](#cameras-on-stands-that-nobody-measured).

| body | parts found | right | axis, median (worst) | robot time | reach after one look, median (95th, worst) |
|---|---|---|---|---|---|
| Franka Panda | 9 of 9 | 9 | 0.11° (0.71°) | 5 min | 1.91 mm (39.81, 42.13) |
| Unitree G1 | 29 of 29 | 29 | 0.23° (1.03°) | 20 min | 1.29 mm (2.45, 3.65) |
| Shadow Hand | 19 of 24 | 11 | 2.10° (13.65°) | 27 min | 1.19 mm (2.65, 6.19) |
| 100 random bodies | 802 of 805 | 781 | 0.26° (42.39°) | | 1.01 mm (2.40, 55.55) |

Everything in a row is with this camera: the skeleton, the model built from it, and the looks.

- An arm and a humanoid come out whole, in the time they took with the plain camera. The Panda
  carried the can 3 times of 3 with it.
- Reaching lands a millimetre or two from the point, where the plain camera lands a tenth of
  one. That is how well the camera's own place is known, and a look cannot do better than that.
  On the random bodies one look is no better than none in the median, 1.01 mm against 0.91. What
  it buys is the tail: the 95th percentile goes from 4.79 mm to 2.40, and to 2.11 with a second
  look. 286 of the 1100 reaches were made worse by a look, by more than half a millimetre.
- The Panda's second finger. One motor moves both. The first ends 1.1 mm from the point in the
  median and 2.7 at worst, the second 13.8 mm and 42. With the plain camera both are right. Why
  is not known yet.
- 89 of the 100 random bodies come out whole, against 90, but 21 joints are wrong and not
  noticed, against 10. What the check in other poses can tell apart is set by the camera's noise.
- A hand is past what this camera resolves. A finger joint is a few centimetres long and the
  camera cannot come nearer than 25 cm. 19 of the Shadow Hand's 24 joints are found, 11 are right,
  and it carried nothing.

### Cameras on stands that nobody measured

`TRIPODS` in `lamportos/sim.py` is what somebody with a robot on a bench can set up: one, two or
three of the stereo cameras above, on stands round the robot, looking down on it by 35°. They are 2.2
times the robot's reach from its middle, which is 0.6 m for the test arm, 0.7 m for the SO-101
1.6 m for the Panda and 1.9 m for the G1. They never move. Each gives its picture in its own frame, and nothing
is told about where any of them stands. With a floor and a wall, the robot stands on a floor
20 mm under its lowest point and there is a wall three reaches behind it, and both are in every
picture.

`bench/tripods.py` works out where the cameras stand from the robot's own joints, learns the
robot through them, and reaches with it. What comes out is laid over the simulator through the
first camera: where it really stands, and how long it really reads its depths.

| robot | cameras | floor and wall | the others put the robot's middle | parts found | right | axis off, median (worst) | hinge line off | reach with no look, median (95th, worst) | after one look |
|---|---|---|---|---|---|---|---|---|---|
| test arm | 1 | yes | | 5 of 5 | 5 | 0.09° (1.87°) | 0.53 mm (0.98) | 0.90 mm (1.69, 2.10) | 0.85 mm (1.97, 2.10) |
| test arm | 2 | yes | 0.2 mm | 5 of 5 | 5 | 0.07° (0.66°) | 0.27 mm (0.52) | 0.33 mm (0.78, 0.83) | 0.32 mm (0.78, 0.83) |
| test arm | 3 | yes | 0.2 and 0.2 mm | 5 of 5 | 5 | 0.06° (0.85°) | 0.26 mm (0.57) | 0.51 mm (0.77, 0.79) | 0.60 mm (1.29, 1.48) |
| test arm | 2 | no | 0.3 mm | 5 of 5 | 5 | 0.11° (0.68°) | 0.21 mm (0.67) | 0.36 mm (0.92, 1.14) | 0.50 mm (1.15, 1.40) |
| SO-101 | 1 | yes | | 6 of 6 | 6 | 0.10° (0.22°) | 0.16 mm (0.50) | 0.52 mm (1.39, 1.85) | 0.38 mm (1.37, 1.85) |
| SO-101 | 2 | yes | 0.7 mm | 6 of 6 | 6 | 0.16° (0.43°) | 0.47 mm (0.63) | 0.96 mm (2.39, 2.74) | 1.09 mm (1.89, 1.95) |
| SO-101 | 3 | yes | 0.4 and 0.6 mm | 6 of 6 | 6 | 0.11° (0.69°) | 0.40 mm (1.55) | 0.64 mm (2.53, 2.55) | 0.84 mm (2.14, 2.55) |
| SO-101 | 2 | no | 0.2 mm | 6 of 6 | 6 | 0.12° (1.04°) | 0.31 mm (0.89) | 0.65 mm (1.27, 1.30) | 0.72 mm (1.31, 1.32) |
| Franka Panda | 1 | yes | | 8 of 9 | 8 | 0.34° (1.07°) | 0.73 mm (2.07) | 4.41 mm (9.34, 9.74) | 4.41 mm (12.66, 12.79) |
| Franka Panda | 2 | yes | 2.2 mm | 8 of 9 | 8 | 0.29° (2.39°) | 1.57 mm (4.10) | 4.41 mm (7.85, 8.04) | 3.86 mm (7.07, 7.63) |
| Franka Panda | 3 | yes | 1.1 and 1.0 mm | 8 of 9 | 8 | 0.14° (1.86°) | 0.74 mm (5.72) | 3.31 mm (5.35, 5.53) | 3.39 mm (7.81, 8.40) |
| Franka Panda | 3 | no | 1.4 and 1.3 mm | 8 of 9 | 8 | 0.30° (0.86°) | 0.69 mm (2.92) | 3.44 mm (11.97, 12.96) | 2.68 mm (10.53, 12.96) |
| Unitree G1 | 3 | yes | 2.1 and 2.1 mm | 24 of 29 | 24 | 0.47° (2.77°) | 1.49 mm (5.16) | 4.93 mm (23.30, 47.79) | 2.85 mm (19.93, 47.79) |

- For the arms the cameras are placed with 76 to 132 looks each and the robot is learned with
  78 to 260 more. The G1 takes 665 and 1081. Every joint of the two small arms is found, with
  the right kind and the right parent.
- One camera is enough for these arms. There is nothing to place then: it tells the robot from
  the room, finds the floor, and its own frame is the frame. A robot with parts that hide behind
  its own body from every side but one would not come out whole that way. None of these three
  is one.
- The Panda's second finger is not found. One motor moves both, and from 1.6 m a finger is a
  couple of hundred points. The arm reaches all the same. Whether it could still pick something
  up was not tried.
- The cameras agree on where the robot is to 0.2 to 2.2 mm. Measured the other way, as where
  each camera stands, they are 2.8 to 9.1 mm out. Most of that is not the placing. Each camera
  reads all its depths up to 0.2 % long or short, so two of them 1 to 2.7 m apart cannot both be
  right about where the other one is, and the robot does not care.
- A small arm reaches to under a millimetre in the median with no look at all. The Panda is seen
  from 1.6 m, where one frame's depth noise is over 6 mm, and reaches 3 to 4 mm out.
- A look buys little here. It is the same cameras from the same distance the robot was learned
  at. The median after one look is better by more than a tenth in four of the thirteen rows,
  the G1's among them, and the same or worse in the rest. So through cameras that stand still
  a look may only nudge the model, by three grains at most, and one that wants more is not
  believed. Before that rule two Panda reaches in ten were carried 23 and 41 mm off by a look.
- A part swinging over its neighbour hides a strip of it, and a camera that cannot look from a
  second side took that strip for a second part on the same motor, on 2 of 5 runs of the test
  arm. Through such cameras a second part now has to be a tenth the size of the first. 8 of 8
  runs came out with five parts on five motors after that, and a test arm with two fingers on
  one motor still came out with both, 2 runs of 2. A real second part smaller than a tenth of
  the first would be missed.
- The five joints of the G1 that are not found are the three of its left wrist and the roll of
  each ankle.
- Not tried through these cameras: picking something up, a hand, and anything in the way.
- A humanoid is past what three of these cameras show from 1.9 m. 24 of the G1's 29 joints are
  found, where the camera that moves in finds all 29. The 24 are right. Its hands and feet land
  5 mm from the point in the median and 48 mm at worst.
- A camera that rides on the robot's own arm is not placed by any of this. That is the
  [next section](#a-camera-the-robot-carries).

Seed 0 throughout, at commit `34c9969`, the one-camera rows at `968c9f6`. One run a row. The
reaches are 20 for the test arm, 10 for the SO-101 and the Panda, and 40 for the G1.

### A camera the robot carries

Many robots already have a depth camera, on the hand or for a head. `lamportos/aboard.py` learns
through that one alone, and nothing has to stand around the robot. When a motor moves the camera the
whole room goes the other way, and how the room went is how the joint turned.

One stereo camera as above, 320 pixels across, screwed beside the flange or where the maker's
model has one. The robot stands in a room with walls and with boxes and cans about, out of its
reach. Nothing says where on the robot the camera sits. Then the camera is sent to 20 points.

| robot | joints between base and camera, found and right | axis off, median (worst) | hinge line off | robot time | camera from the point, median (95th, worst) |
|---|---|---|---|---|---|
| SO-101 | 5 of 5 | 0.02° (0.02°) | 0.14 mm (0.21) | 4 min | 0.25 mm (0.58, 0.73) |
| Unitree Z1 | 6 of 6 | 0.02° (0.04°) | 0.10 mm (0.17) | 5 min | 0.87 mm (1.28, 1.31) |
| ARX L5 | 6 of 6 | 0.01° (0.02°) | 0.24 mm (0.34) | 6 min | 1.03 mm (1.54, 1.59) |
| UFactory Lite 6 | 6 of 6 | 0.01° (0.02°) | 0.06 mm (0.13) | 11 min | 0.84 mm (0.99, 1.00) |
| UR5e | 6 of 6 | 0.03° (0.03°) | 0.26 mm (0.43) | 12 min | 0.90 mm (1.57, 1.72) |
| UR10e | 6 of 6 | 0.02° (0.05°) | 0.19 mm (0.51) | 12 min | 1.68 mm (2.14, 2.28) |
| Franka Panda | 7 of 7 | 0.01° (0.01°) | 0.07 mm (0.14) | 10 min | 1.02 mm (1.40, 1.40) |
| UFactory xArm 7, no hand | 7 of 7 | 0.01° (0.02°) | 0.11 mm (0.28) | 13 min | 1.37 mm (1.83, 1.96) |
| Kinova Gen3 | 7 of 7 | 0.02° (0.03°) | 0.36 mm (0.67) | 10 min | 1.35 mm (1.60, 1.72) |
| Flexiv Rizon 4 | 7 of 7 | 0.01° (0.02°) | 0.23 mm (0.42) | 10 min | 1.39 mm (1.84, 2.06) |
| KUKA iiwa 14 | 7 of 7 | 0.01° (0.01°) | 0.07 mm (0.19) | 9 min | 1.43 mm (1.69, 1.97) |
| Pincer1, the four joints under its head | 4 of 4 | 0.00° (0.02°) | 0.37 mm (0.52) | 4 min | 0.49 mm (0.91, 0.92) |

- The round wrists that no camera beside the robot saw turn, on the UR5e, the UR10e, the KUKA and
  the Flexiv, are found like any other joint: they turn the picture.
- Pincer1 was also tried with servos as rough as its real ones were seen to be: deaf to a step under
  5 counts, stopping up to 4 short, a count off when read, and a camera twice as noisy. All four
  joints are still right, the worst axis 0.4° off, and the camera lands 5 mm from the point in the
  median and 15 mm at worst. The floor was not made out in that run, so it did not know which way
  is up, and said so.
- A look at the end of a reach helps only where the camera then sees something with a shape. It is
  not believed where it sees bare floor, or when it differs from the joints by less than it is off
  itself. In the table no look changed anything. With the rough servos two of the 20 were
  believed, and one of those put right a reach that was 15.7 mm out, to 1.8.
- Fingers are left out. They are seen from one side and run out of the picture, and on the ARX L5
  two that slide were taken for one that turns. Without them there is nothing to `take` with.
- The arm does not see itself, so its shape is not in the model and it cannot plan its elbow round
  a thing. The room has to hold still, and a room with nothing in it does not work.

One run a row, `python bench/aboard.py`, at commit `5dc76ad`. The Pincer1 model is our own and is not in Menagerie.

## On a real robot

One robot so far, and only its motors. Pincer1 is our six-legged robot with a four-joint arm. Its
servos sit behind a ROS 2 controller, and a laptop reached them over wifi through rosbridge. No
depth camera has looked at it yet, so nothing has been learned: no skeleton, no reach, nothing
picked up. What is below is at `92b241e`.

- `lamportos find` found it on the network in 2 seconds and named the 23 servos that answer. The
  controller's list names 24.
- The controller's list of where the servos are repeats where they were last sent. A move of
  half a second read as finished after 40 ms. Positions are now asked of the servo board, and
  reading four servos twice over takes 141 to 171 ms.
- Three of the arm's four joints were moved through `lamportos.bridged` and read back. The pan
  joint, asked for 60 and 150 counts each way, went 57, 59, 146 and 151, in 1.2 to 3.1 seconds.
  The elbow, asked for 20 each way, went 19 and 20. The shoulder stood at the top of its range
  and went 20 down when asked. Nothing else moved by more than a count.
- A servo does not answer a step of 2 counts, and asked for 8 it went 5. Learning began every
  motor with a step of 2 and took no answer for an end stop, so through such servos it would
  have found nothing. A body now says how far its motors may stop short, and learning starts
  above that (`tests/test_slack.py`).
- The fourth joint stood outside the range given for it, and a move of 20 counts dragged it
  300 counts into that range. It was not stopped on the way. The driver now refuses to open on
  a servo that is outside its range.

Not done on it: learning its body through a camera, a reach, anything in a hand, and its legs.
The pace of a move and how far behind counts as stopped have not been tuned on it.

## What is not solved

No real robot has been learned by it. One has had the joints of its arm moved through it, and
[that is all so far](#on-a-real-robot). That comes first, and everything below is on top of it.

What it gets wrong in simulation:

- **A joint that is wrong and passes.** 10 of 805 in the random bodies, and 31 of the 916 parts
  found on the 63 robots. The check in other poses catches some. A limb with such a joint in it
  reaches centimetres out and nothing says so until it looks.
- **Parts it cannot see move.** A round flange turning about its own length, a wheel, a caster.
  They are listed as not seen. Bolt the tool on first.
- **One motor, a chain of parts.** Two fingers on one motor are found, and so is a finger whose
  second knuckle is geared to its first. A linkage gripper, a telescoping arm and a tendon hand
  are found in part or not at all.
- **Talos.** 26 of its 44 parts. The check left 13 motors out. Why has not been looked into.
- **Travel.** It is measured from the start pose, so it stops early where the robot would hit
  itself there. It is right for 670 of the 916 parts, and for 17 of the G1's 29.
- **A place right against a thing.** A pose within a grain of something, about 5 mm on an arm,
  counts as touching it. A point that can only be held that way is not gone to. Twice on the G1.
- **Things are seen once,** before the move. What moves afterwards is not noticed.
- **No learned policy has driven it.** A rule written by hand carries a can on 12 of 15 arms
  through the seven numbers. A small net shown that rule did not learn it well enough to use, on
  the arm it was shown or any other, and no open policy has been tried.
- **A small language model cannot drive it.** 2 of 10 with a 7B model on this computer.
- **With a stereo camera** reaches are a millimetre or two out, a small hand is not measured well
  enough to use, and the Panda's second finger is 14 mm out for a reason not yet found.
- **With cameras that stand still** there is no close look. A big arm seen from 1.6 m reaches
  3 to 4 mm out and its second finger is not found. A humanoid seen from 1.9 m comes out with 24
  of its 29 joints. Picking something up has not been tried.
- **With a camera the robot carries** only the joints that move the camera are learned: no fingers,
  no legs, and not the shape of the arm.
- **A camera carried by hand,** with nothing to line its pictures up, is not in these tables.

What the simulation leaves out, and a real robot will not:

- Servos here are ideal. No sag under load, no backlash, no missed steps, no heat.
- A grip is a rule: two parts press on a thing from opposite sides and it goes with them. Nothing
  slips and nothing is squeezed.
- The robot is held by its base. A legged robot has to hang, or stand on a frame.
- A servo here checks for contact every 0.002 rad. A part can still slip past a thin edge one way
  and catch on it coming back.
- The serial bus and camera code has talked to stand-ins that answer with the right bytes and
  pictures, and to no servo bus and no camera. The controller code has moved one real arm, and
  what that changed is under [On a real robot](#on-a-real-robot). How fast to step a servo
  behind a controller, and how far behind counts as stuck, are still first guesses.

## How it works

One motor at a time. Step it a little, look, step further, until the motion is easy to measure. Fit the
rigid motion of whatever left its place (point-to-plane ICP, so a surface is free to slide along
itself), then read the joint out of that motion: a rotation gives a hinge and its axis, a pure
translation gives a slider. The encoder change over the same step gives the units. If the joint was
stopped before two looks could tell the same story, the other direction gets its turn.

Small parts get a second, closer look. On a humanoid a finger is a few pixels from afar, so the
cameras move in on whatever moved and the measurement is repeated there. If the measurement from
afar was too poor to follow up close, the close one starts from nothing.

One motor can move more than one part: two fingers geared to one servo. Then no single motion fits
what left its place. So patches of it are fitted on their own, each small enough to be all one
part, and the plainest motion that takes a fair share along is the one to follow. What else left
its place and does not go with that is fitted the same way, until nothing that moved is unexplained.
Each further part becomes a joint of its own that goes by the same motor, with its own axis and its
own rate. Two fingers alike moving apart can also be read as one finger turned right round onto the
other, so until two looks agree, every look is also read from nothing and the plainer reading kept.

The parts of one motor can also hang on each other: a finger whose second knuckle is geared to the
first. Seen from outside, the far part turns about a line that itself moves, and no one joint does
that. At the step it was measured at nothing can tell riding from not riding, because any motion
can be written as riding on any other there. So the motor is sent to where the two accounts put the
part furthest apart, and one look is taken: the part is in one of those places. A part found to
ride on another is written down as a joint on that part, with its own axis and its own rate there.
Nothing can move one of the two without the other, so in other poses such a part is tried with its
mate left out of the looks.

A part that moves over its neighbour hides a strip of it, and a strip that went missing looks like
one that left. So the looks taken on the way are kept, and one more is taken with the joint turned
the other way. What any of them shows still in its place was not carried, and the motion is fitted
again without it.

The tree comes from what each joint carries. A joint further down the chain moves a subset of what
its ancestors move. When two joints carry exactly the same parts (a shoulder with three axes through
one point), both are moved and we check whose axis got dragged along. That takes two looks a pair,
and on a robot with forty motors there are many pairs. So the pairs most alike in what they carry
are settled first, and whatever follows from them is not looked at: what is above a joint is above
everything under it, and a joint that was seen to leave a part alone is not above it.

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
somewhere else, the joint is measured again from scratch in that pose. A joint far down a chain is
wherever everything above it has put it, so where its part did what the joint says, only about a
line a little to one side, that counts neither for it nor against it. An axis that two poses agree
on replaces the one from the start pose. The look that got that axis wrong had the joint's part
wrong too, and the model files surface by that look, so what the joint carries is then measured
again in the start pose, close up, now that it is known where its part lies. A part is hung on
the joint under which the measurements from different poses agree, and if that puts it above a
joint it was thought to ride on, the two change places. A joint that fits nowhere is left out with
the reason. Too little seen is not a verdict either way.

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

Hands come out of the model too (`lamportos/hands.py`). Two ends that hang on the same part, and
that the joints between them and that part can bring together, are fingers, and the part is their
palm. Where they meet, the line they close along, how far they open and which way the hand points
are all read off where the model says their surfaces are over the travel of those joints. An end
on one joint that closes against the part it hangs on is a finger too, with that part for the other
jaw. This is geometry and nothing more: four legs that can touch under a trunk come out as a hand as
well.

Reaching runs the model the other way: damped least squares inside the travel each joint was seen
to have, from several starting guesses, rounded to whole ticks because that is what a servo takes.
If a turn is asked for, how far the part is turned from it is one more thing to bring to zero,
weighed by the size of the part so that turning it and moving it are counted in the same units.

Before it moves it looks at the space the limb will sweep. Points that stand well clear of its own
surface, in a clump and not as specks, are things. A clump that lies against the robot is a thing
too, unless nearly all of it stays inside the outline of the part it touches: that is a side of
the robot the cameras had not seen before. With none, it keeps every way of holding the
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

Taking a thing is those pieces in a row (`lamportos/robot.py`): over it with the hand pointing down,
from a pose the joints can come straight down from, down, shut, up. The hand knows it has something
because the fingers stopped before they were shut, and that is all it knows. Fingers that go by one
motor stop together when the first one touches, so such a hand then feels for the middle: it opens a
little, moves a step across, shuts again, and keeps going the way it shuts further. Fingers with
motors of their own go on shutting one after the other once the first has touched. Putting down is
the same in reverse, down until something stops it. Where the top of a thing is comes from the
upper tenth of its highest points. The single highest one is noise, and a few millimetres too high
is enough for fingers to close on the rim.

Cameras that stand still and that nobody placed are put into one frame first
(`lamportos/cameras.py`). Every motor is run to one end and the other. A point a camera saw that
is gone afterwards, with the camera now seeing further along that line, was the robot. Something
that only got hidden was the room. Round the robot, the biggest flat thing that passes close by
it is what it stands on, and each camera drops that from its own picture. A part moving over a
table hides one strip of it and bares another, and a camera that cannot look from a second side
takes those for the part.

Then each camera measures the joints by itself, in its own frame, the same way learning does. A
joint's axis is a line in space, and two cameras that both measured it have the same line in two
frames. Any two joints that point different ways say how one frame is turned from the other, and
the answer most of the other joints agree with is kept. The table, which both see whole, is one
more direction. The hinge lines then say where the frame is. A joint a camera saw badly has its
direction out and its line out, so a line counts for as much as its direction agreed, and for
less the further it lies from where the others put the frame. Up is away from the table.

What the cameras see of the robot standing still is not used for this. A thin arm seen from the
front and from behind is two surfaces a few centimetres apart, and laying one picture over the
other pulled cameras as much as 20 mm out when it was tried.

A camera that rides on the robot is told apart by its picture: a motor that carries it changes all
of it (`lamportos/aboard.py`). Each look is laid on the room as it is known so far, and where it
fits is where the camera was. Most of a picture is often one floor, which lies on itself wherever it
is slid to, so the points are taken evenly over the ways the surfaces face, and a look that could
still be slid some way is not used. What shows in the same place in every picture is the robot's own
hand and is left out. Which joint rides on which comes from moving two at once, since the camera ends up
somewhere else if a carries b than if b carries a. Then all looks and all joints are fitted together,
and the robot is sent to poses it has not been in to see whether the camera is where the joints say.
If it is not, nothing is kept. The room is kept in the file with the joints.

A servo bus is spoken to byte by byte (`lamportos/servos.py`), with no maker's library in
between: find who is there, read where they are, send them all somewhere in one packet, wait
until nothing moves, and tell a motor that was held up to stay where it got to. Servos behind a
ROS 2 controller are reached through rosbridge (`lamportos/bridged.py`). There is no torque to
turn down there, so a move goes out in small steps and a servo that falls behind is stopped.
Where a servo is, is asked of the board and not read off the controller's list: on the first
real robot that list repeated where the servos had been sent.

## Run it yourself

```sh
pip install -e ".[dev]"
pytest                                                  # about ten minutes

python bench/robot.py path/to/robot.xml                 # skeleton of one model, joint by joint
python bench/zoo.py path/to/mujoco_menagerie            # the table above; a robot's name after it for just that one
python bench/reach.py path/to/robot.xml model.npz       # learn it, keep the model, reach with every limb
python bench/reach.py path/to/robot.xml model.npz 10 turn      # and arrive turned
python bench/clutter.py path/to/robot.xml model.npz     # the same reaches with loose things around
python bench/carry.py path/to/robot.xml model.npz       # a can from one shelf to another
python bench/policy.py path/to/mujoco_menagerie bench/out/zoo   # one steering rule on every arm the zoo learned
python bench/many.py 100 reach                          # random bodies, one process per core
python bench/tripods.py path/to/robot.xml 3 640 room reach     # three cameras on stands that nobody placed
python bench/picture.py path/to/robot.xml out.png
python bench/film.py path/to/robot.xml model.npz out.gif
python bench/film.py path/to/robot.xml model.npz out.gif carry   # the can going across, as the cameras see it
```

Add `stereo` to `robot.py`, `zoo.py`, `reach.py` or `many.py` for the camera you can buy, or
`handheld` for that camera put down afresh for every look. A model learned with one camera should
not be used with another.

The robot models are not in this repo. Any MJCF or URDF that MuJoCo loads will do.
`bench/bodies.py` makes the random ones.

MIT.
