"""The robot the tests learn."""
# a small arm: turntable, shoulder, elbow, and a two finger gripper where one
# finger slides and the other swings
ARM = """
<mujoco><compiler angle="radian"/><worldbody>
 <body pos="0 0 0.1">
  <geom type="box" size="0.08 0.06 0.03"/>
  <body name="turret" pos="0 0 0.05">
   <joint name="turn" axis="0 0 1" range="-2 2"/>
   <geom type="box" size="0.03 0.04 0.03" pos="0.01 0 0.03"/>
   <body name="upper" pos="0 0 0.07">
    <joint name="shoulder" axis="0 1 0" range="-1.5 1.5"/>
    <geom type="box" size="0.02 0.025 0.09" pos="0 0 0.09"/>
    <geom type="box" size="0.012 0.01 0.03" pos="0.03 0 0.05"/>
    <body name="fore" pos="0 0 0.19">
     <joint name="elbow" axis="0 1 0" range="-2 2"/>
     <geom type="box" size="0.07 0.018 0.015" pos="0.07 0 0"/>
     <geom type="box" size="0.02 0.008 0.012" pos="0.05 0.026 0"/>
     <body name="left" pos="0.15 0.012 0">
      <joint name="slide" type="slide" axis="0 1 0" range="0 0.03"/>
      <geom type="box" size="0.025 0.004 0.012" pos="0.025 0 0"/>
     </body>
     <body name="right" pos="0.15 -0.014 0">
      <joint name="swing" axis="0 0 1" range="-0.8 0.2"/>
      <geom type="box" size="0.025 0.004 0.012" pos="0.025 0 0"/>
     </body>
    </body>
   </body>
  </body>
 </body>
</worldbody></mujoco>
"""

# the same arm with the gripper most arms have: one motor, and both fingers slide apart on it
GEARED = ARM.replace(
    """<joint name="slide" type="slide" axis="0 1 0" range="0 0.03"/>""", """<joint name="open" type="slide" axis="0 1 0" range="0 0.03"/>"""
).replace(
    """<joint name="swing" axis="0 0 1" range="-0.8 0.2"/>""", """<joint name="other" type="slide" axis="0 -1 0" range="0 0.03"/>"""
).replace("</worldbody>", """</worldbody><equality><joint joint1="other" joint2="open"/></equality>""")

# the same arm with a finger of two bones in place of the one that swings: one motor curls it, and its
# second knuckle is geared to its first, as on a hand with fewer servos than joints
TIED = ARM.replace(
    """<joint name="swing" axis="0 0 1" range="-0.8 0.2"/>
      <geom type="box" size="0.025 0.004 0.012" pos="0.025 0 0"/>""",
    """<joint name="curl" axis="0 0 1" range="-0.9 0.1"/>
      <geom type="box" size="0.014 0.004 0.012" pos="0.014 0 0"/>
      <body name="tip" pos="0.03 0 0">
       <joint name="knuckle" axis="0 0 1" range="-0.9 0.1"/>
       <geom type="box" size="0.012 0.004 0.011" pos="0.012 0 0"/>
      </body>""",
).replace("</worldbody>", """</worldbody><equality><joint joint1="knuckle" joint2="curl"/></equality>""")

# a trunk with an arm hanging straight down at its side: the first joint turns the arm about its own length
STRAIGHT = """
<mujoco><compiler angle="radian"/><worldbody>
 <body pos="0 0 0.9">
  <geom type="box" size="0.11 0.16 0.3"/>
  <geom type="box" size="0.07 0.08 0.09" pos="0.01 0 0.39"/>
  <geom type="box" size="0.06 0.05 0.3" pos="0 -0.08 -0.6"/>
  <geom type="box" size="0.06 0.05 0.3" pos="0 0.08 -0.6"/>
  <body name="upper" pos="0 0.21 0.24">
   <joint name="twist" axis="0 0 1" range="-1.2 1.2"/>
   <geom type="capsule" size="0.035" fromto="0 0 0 0 0 -0.24"/>
   <geom type="box" size="0.012 0.03 0.04" pos="0.035 0 -0.1"/>
   <body name="fore" pos="0 0 -0.27">
    <joint name="elbow" axis="0 1 0" range="-1.6 0"/>
    <geom type="capsule" size="0.03" fromto="0 0 0 0 0 -0.2"/>
    <geom type="box" size="0.014 0.04 0.05" pos="0.005 0 -0.27"/>
   </body>
  </body>
 </body>
</worldbody></mujoco>
"""
