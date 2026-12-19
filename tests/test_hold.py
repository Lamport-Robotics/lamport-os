"""Holding things in the stand-in world: pinched from two sides and carried, let go and it comes down."""
import numpy as np

from lamportos.sim import SimBody

# two fingers that slide towards each other, on a block that slides up and down
GRIPPER = """
<mujoco><worldbody>
 <body name="lift" pos="0 0 0.3">
  <joint name="up" type="slide" axis="0 0 1" range="-0.2 0.2"/>
  <geom type="box" size="0.06 0.02 0.01"/>
  <body name="left" pos="-0.04 0 -0.04">
   <joint name="l" type="slide" axis="1 0 0" range="0 0.04"/>
   <geom type="box" size="0.005 0.01 0.03"/>
  </body>
  <body name="right" pos="0.04 0 -0.04">
   <joint name="r" type="slide" axis="-1 0 0" range="0 0.04"/>
   <geom type="box" size="0.005 0.01 0.03"/>
  </body>
 </body>
</worldbody></mujoco>
"""


def make():
    body = SimBody(GRIPPER, things=[dict(box=[0.05, 0.05, 0.005]), dict(can=[0.012, 0.03])])
    body.scatter([[0, 0, 0.2], [0, 0, 0.235]])  # a shelf, and a can standing on it between the open fingers
    names = [body._m.joint(j).name for j in body._jnt]
    to = lambda **want: body.command(body.read() + [want.get(n, 0) * body._per[i] for i, n in enumerate(names)])
    return body, to


def test_pinched_from_two_sides_it_is_carried():
    body, to = make()
    to(l=0.04, r=0.04)
    assert body.held() == [1]
    assert body.knocks["things"] >= 1  # the fingers were stopped by it
    before = body.thing(1)
    to(up=0.1)
    assert np.allclose(body.thing(1) - before, [0, 0, 0.1], atol=1e-3)


def test_one_finger_is_not_a_grip():
    body, to = make()
    to(l=0.04)
    assert body.held() == []
    before = body.thing(1)
    to(up=0.1)
    assert np.allclose(body.thing(1), before)


def test_let_go_and_it_comes_straight_down():
    body, to = make()
    to(l=0.04, r=0.04)
    to(up=0.1)
    to(l=-0.04, r=-0.04)
    assert body.held() == []
    at = body.thing(1)
    assert np.allclose(at, [0, 0, 0.235], atol=2e-3)  # back on the shelf, and it did not go along with a finger


def test_a_finger_that_is_in_what_it_holds_can_still_let_go():
    body, to = make()
    to(l=0.04, r=0.04)
    assert body.held() == [1]
    shut = body.read()
    left, right = ([body._m.joint(j).name for j in body._jnt].index(n) for n in "lr")
    # Set by hand a little further in than a servo would be let. A touch is never measured to the hair,
    # and a finger that finds itself this deep must not be stuck there for good.
    deep = shut.copy()
    deep[left] += round(0.0006 * body._per[left])
    body.put(deep)
    assert body._depths()
    to(l=0.001)  # it is still not let any deeper
    assert np.abs(body.read() - deep).max() <= 1
    to(l=-0.001, r=-0.001)  # but out it can go, by as little as it likes
    assert (deep - body.read())[[left, right]].min() > 0.0005 * body._per[[left, right]].min()
    to(l=-0.04, r=-0.04)
    assert body.held() == []
    assert (shut - body.read())[[left, right]].min() > 100  # both came off
    assert np.allclose(body.thing(1), [0, 0, 0.235], atol=2e-3)


def test_with_nothing_under_it_it_falls_to_the_floor():
    body, to = make()
    body.floor = 0.0
    to(l=0.04, r=0.04)
    to(up=0.1)
    body.scatter([None, list(body.thing(1))])  # the shelf is taken away
    body._held = {}
    body._drop(1)
    assert abs(body.thing(1)[2] - 0.03) < 2e-3


def test_what_it_carries_stops_on_what_is_in_the_way():
    body, to = make()
    to(l=0.04, r=0.04)
    to(up=0.1)
    to(up=-0.15)  # down again, further than the shelf allows
    assert abs(body.thing(1)[2] - 0.235) < 2e-3
    assert body.held() == [1]
