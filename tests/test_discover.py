import numpy as np
import pytest

from lamportos import discover
from lamportos.sim import SimBody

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


@pytest.fixture(scope="module")
def run():
    body = SimBody(ARM, seed=3, cameras=14, pixels=160)
    return discover(body), body.truth()


def test_every_motor_is_found(run):
    skeleton, truth = run
    assert all(j.seen for j in skeleton.joints)


def test_who_rides_on_whom(run):
    skeleton, truth = run
    assert [j.parent for j in skeleton.joints] == truth["parent"]


def test_hinges_and_sliders_are_told_apart(run):
    skeleton, truth = run
    assert [j.kind == "hinge" for j in skeleton.joints] == list(truth["hinge"])


def test_axes_and_units(run):
    skeleton, truth = run
    for j in skeleton.joints:
        i = j.motor
        angle = np.degrees(np.arccos(np.clip(j.axis @ truth["axis"][i], -1, 1)))
        assert angle < 3, (truth["name"][i], angle)
        assert abs(j.per_tick / truth["per_tick"][i] - 1) < 0.03, truth["name"][i]
        if j.kind == "hinge":
            off = truth["point"][i] - j.point
            assert np.linalg.norm(off - (off @ j.axis) * j.axis) < 0.004, truth["name"][i]


def test_travel_comes_from_the_encoder(run):
    skeleton, truth = run
    for j in skeleton.joints:
        lo, hi = sorted((truth["lo"][j.motor], truth["hi"][j.motor]))
        assert lo - 1 <= j.lo <= 0 <= j.hi <= hi + 1


def test_the_body_gives_nothing_away():
    """Two bodies built from the same model disagree on order, sign and scale."""
    a, b = SimBody(ARM, seed=1, cameras=2, pixels=8), SimBody(ARM, seed=2, cameras=2, pixels=8)
    assert a.truth()["name"] != b.truth()["name"]
    assert not np.allclose(a.read(), b.read())
