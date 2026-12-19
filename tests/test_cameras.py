"""Cameras on stands that nobody measured, placed by what the robot's joints did in front of them."""
from types import SimpleNamespace

import numpy as np
import pytest
from arm import ARM
from scipy.spatial.transform import Rotation

from lamportos.cameras import Joined, Rig, _flat, _from_joints, _left, points, steady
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
