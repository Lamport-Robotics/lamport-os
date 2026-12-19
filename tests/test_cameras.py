"""Cameras on stands that nobody measured, placed by what the robot's joints did in front of them."""
from types import SimpleNamespace

import numpy as np
import pytest
from arm import ARM
from scipy.spatial.transform import Rotation

from lamportos.cameras import Joined, Rig, _flat, _from_joints, _left, _One, _under, points, steady
from lamportos.geometry import apply, inverse
from lamportos.sim import TRIPODS, SimBody


def frame(seed) -> np.ndarray:
    rng, T = np.random.default_rng(seed), np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.random(random_state=seed).as_matrix(), rng.uniform(-1, 1, 3)
    return T


def joints(n, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    axes = rng.standard_normal((n, 3))
    return {m: SimpleNamespace(kind="hinge", axis=a / np.linalg.norm(a), point=rng.uniform(-0.3, 0.3, 3), per_tick=0.001) for m, a in enumerate(axes)}


def seen_from(ours, T, wrong=()) -> dict:
    """The same joints as another camera has them, standing at T from ours. The wrong ones it got 12 degrees and 3 cm out."""
    back, out = inverse(T), {}
    for m, j in ours.items():
        axis, point = back[:3, :3] @ j.axis, apply(back, j.point[None])[0]
        if m in wrong:
            axis, point = Rotation.from_rotvec(np.radians(12) * np.array([0.0, 0.6, 0.8])).apply(axis), point + 0.03
        turned = -1 if m % 2 else 1  # written down the other way round: the same joint
        out[m] = SimpleNamespace(kind=j.kind, axis=turned * axis, point=point + 0.2 * axis, per_tick=turned * j.per_tick * 1.02)  # anywhere along the line
    return out


def apart(T, real) -> tuple:
    off = inverse(real) @ T
    return np.degrees(np.arccos(np.clip((np.trace(off[:3, :3]) - 1) / 2, -1, 1))), np.linalg.norm(off[:3, 3])


def test_a_depth_picture_becomes_points_in_front_of_the_camera():
    depth = np.zeros((4, 6))
    depth[1, 2], depth[3, 5] = 2.0, 1.0
    assert np.allclose(points(depth, 100, 100, 3, 2), [[-0.02, -0.02, 2.0], [0.02, 0.01, 1.0]])
    assert len(points(depth * 10, 100, 100, 3, 2)) == 0  # 20 m and 10 m off: not what a depth camera sees


def test_several_pictures_of_a_still_scene_give_the_middle_of_what_each_pixel_read():
    shots = np.array([[[1.00, 0.0, 2.0]], [[1.02, 0.0, 0.0]], [[1.01, 3.0, 0.0]], [[5.00, 0.0, 2.2]]])
    assert np.allclose(steady(shots), [[1.01, 0.0, 0.0]])  # read every time; once in four; twice, which is not most


def test_joints_two_cameras_both_saw_say_where_one_stands_from_the_other():
    ours, real = joints(5), frame(1)
    T, agreed, slides = _from_joints(ours, seen_from(ours, real))
    assert agreed == 5 and not slides
    deg, m = apart(T, real)
    assert deg < 1e-4 and m < 1e-6


def test_a_joint_one_camera_got_wrong_is_outvoted():
    ours, real = joints(5), frame(2)
    T, agreed, _ = _from_joints(ours, seen_from(ours, real, wrong=[3]))
    assert agreed == 4
    deg, m = apart(T, real)
    assert deg < 1e-4 and m < 1e-6


def test_of_two_lines_that_disagree_the_one_whose_direction_agreed_is_believed():
    # Most of an arm's hinges run the same way and say nothing about where the frame is along them.
    # Two others do, and one camera had one of the two a degree and 8 mm out.
    ours, real = joints(6), frame(5)
    for m in (0, 1, 3, 4):
        ours[m].axis = np.array([0.6, 0.0, 0.8])
    ours[2].axis, ours[5].axis = np.array([0.8, 0.0, -0.6]), np.array([0.0, 1.0, 0.0])
    theirs = seen_from(ours, real)
    theirs[2].axis = Rotation.from_rotvec(np.radians(1.0) * np.array([0.0, 1.0, 0.0])).apply(theirs[2].axis)
    theirs[2].point = theirs[2].point + 0.008 * (inverse(real)[:3, :3] @ ours[0].axis)
    T, agreed, free = _from_joints(ours, theirs)
    assert agreed == 6 and free is None
    assert apart(T, real)[1] < 0.001


def test_the_table_both_cameras_see_says_how_the_frame_is_turned():
    rng = np.random.default_rng(3)
    ours, real = joints(5, seed=4), frame(6)
    theirs = seen_from(ours, real)
    for j in theirs.values():  # each joint a few tenths of a degree out, as a camera on a stand has them
        j.axis = Rotation.from_rotvec(np.radians(0.4) * rng.standard_normal(3)).apply(j.axis)
    up = np.array([0.0, 0.6, 0.8])
    tables = ((up, -0.3), (inverse(real)[:3, :3] @ up, -0.5))
    lean = lambda T: np.degrees(np.arccos(min(1.0, up @ T[:3, :3] @ tables[1][0])))  # how far it has the table tipped
    without, with_it = _from_joints(ours, theirs)[0], _from_joints(ours, theirs, tables)[0]
    assert lean(with_it) < 0.5 * lean(without) and apart(with_it, real)[0] < apart(without, real)[0]
    tilted = ((up, -0.3), (inverse(real)[:3, :3] @ np.array([0.0, 0.8, 0.6]), -0.5))  # not the same flat thing: left out
    assert np.allclose(_from_joints(ours, theirs, tilted)[0], without)


def test_hinges_that_all_run_one_way_leave_the_frame_free_along_them():
    ours, real = joints(4), frame(7)
    for m in (0, 1, 2):
        ours[m].axis = np.array([0.0, 0.0, 1.0])
    ours[3].kind, ours[3].axis = "slider", np.array([1.0, 0.0, 0.0])  # says how the frame is turned, and not where it is
    T, agreed, free = _from_joints(ours, seen_from(ours, real))
    assert agreed == 4 and abs(free @ [0.0, 0.0, 1.0]) > 0.999
    assert apart(T, real)[0] < 1e-4


def test_joints_that_all_point_one_way_do_not_say():
    ours = joints(4)
    for j in ours.values():
        j.axis = np.array([0.0, 0.0, 1.0])
    assert _from_joints(ours, seen_from(ours, frame(3))) is None


def test_what_moved_away_is_told_from_what_got_hidden():
    g = np.stack(np.meshgrid(np.linspace(-0.3, 0.3, 80), np.linspace(-0.3, 0.3, 80)), -1).reshape(-1, 2)
    wall = np.c_[g, np.full(len(g), 2.0)]
    near = np.abs(g).max(1) < 0.1
    part = np.c_[g[near] / 2, np.full(near.sum(), 1.0)]  # in front of the middle of the wall, hiding it
    before, after = np.vstack([wall[~near], part]), wall  # then the part is gone
    gone = _left(before, after, 1e-4)
    assert len(gone) > 0.9 * len(part) and np.allclose(gone[:, 2], 1.0)  # the part left: the wall is seen where it was
    assert len(_left(after, before, 1e-4)) == 0  # seen the other way round, wall got hidden and nothing left


def test_the_flat_thing_most_points_lie_on_is_found():
    rng = np.random.default_rng(0)
    n = np.array([0.2, -0.5, 0.84])
    n /= np.linalg.norm(n)
    on = rng.uniform(-1, 1, (3000, 3))
    on -= np.outer(on @ n - 0.4, n)
    found = _flat(np.vstack([on + 0.001 * rng.standard_normal(on.shape), rng.uniform(-1, 1, (1500, 3))]), 0.004)
    assert abs(found[0] @ n) > 0.9999 and abs(abs(found[1]) - 0.4) < 0.002
    assert _flat(rng.uniform(-1, 1, (3000, 3)), 0.004) is None


def test_a_camera_drops_what_the_robot_stands_on_from_its_own_picture():
    rng = np.random.default_rng(1)
    T = frame(4)  # the camera's own frame: the table is tilted in it
    table = np.c_[rng.uniform(-1, 1, (6000, 2)), 0.001 * rng.standard_normal(6000)]
    wall = np.c_[np.full(1500, -0.9), rng.uniform(-1, 1, 1500), rng.uniform(0, 1, 1500)]
    robot = [0, 0, 0.12] + 0.07 * rng.standard_normal((800, 3))
    ball = (apply(T, np.array([[0, 0, 0.12]]))[0], 0.3)
    n, d = _under(apply(T, np.vstack([table, wall, robot])), ball, 0.004)
    assert n @ T[:3, 2] > 0.9999  # the normal is on the robot's side of it
    assert abs(n @ ball[0] + d - 0.12) < 0.002
    one = _One(SimpleNamespace(motors=0, read=None, command=None), lambda: apply(T, np.vstack([table, robot])), ball)
    assert len(one.see()) > 1000  # the table inside the ball is most of the picture
    one.table = (n, d, 0.006)
    left = apply(inverse(T), one.see())
    assert len(left) > 700 and left[:, 2].min() > 0.005
    assert _under(apply(T, np.vstack([wall, robot])), ball, 0.004) is None  # a wall off to one side is not under it


@pytest.fixture(scope="module")
def stood():
    body = SimBody(ARM, seed=3, cameras=2, pixels=320, camera=TRIPODS)
    eyes, said = body.eyes(), []
    rig = Rig(eyes)
    rig.place(body, say=said.append)
    return body, eyes, rig, said


def test_two_cameras_on_stands_are_placed_by_the_robot_moving(stood):
    body, eyes, rig, said = stood
    assert rig.used == [True, True]
    deg, m = apart(rig.at[1], inverse(eyes[0].truth) @ eyes[1].truth)  # the simulator knows where it put them
    assert deg < 1.0
    middle = apply(inverse(eyes[1].truth), body.see().mean(0)[None])  # the robot, as the second camera has it
    assert np.linalg.norm(apply(rig.at[1], middle) - apply(inverse(eyes[0].truth) @ eyes[1].truth, middle)) < 0.015
    assert any("placed by" in line for line in said)
    assert any("which way is up is not known" in line for line in said)  # there is no floor in sight here


def test_what_the_placed_cameras_see_is_the_robot_in_one_frame(stood, tmp_path):
    body, eyes, rig, _ = stood
    body.reset()
    seen, real = Joined(body, rig).see(), apply(inverse(eyes[0].truth), body.see())
    assert len(seen) > 0.9 * len(real)
    from scipy.spatial import cKDTree

    assert np.median(cKDTree(real).query(seen)[0]) < 0.004  # the two pictures lie on each other
    centre = seen.mean(0)
    near = rig.see(centre, 0.05)
    assert 0 < len(near) < len(seen) and np.linalg.norm(near - centre, axis=1).max() <= 0.05
    rig.save(tmp_path / "cameras.npz")
    again = Rig(eyes)
    again.load(tmp_path / "cameras.npz")
    assert np.allclose(again.at, rig.at) and np.allclose(again.ball[0], rig.ball[0]) and again.floor == rig.floor
    with pytest.raises(ValueError, match="cameras"):
        Rig(eyes[:1]).load(tmp_path / "cameras.npz")
