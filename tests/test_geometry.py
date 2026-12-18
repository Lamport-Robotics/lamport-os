import numpy as np
from scipy.spatial import cKDTree

from lamportos.geometry import align, apply, fit, inverse, screw, slide, turn


def box(n=4000, seed=0):
    """Points on the surface of a lopsided box."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(-1, 1, (n, 3))
    face = rng.integers(0, 3, n)
    p[np.arange(n), face] = rng.choice([-1, 1], n)
    return p * [0.10, 0.04, 0.02] + [0.3, 0.1, 0.2]


def test_fit_recovers_a_known_motion():
    T = turn(np.array([0, 0.6, 0.8]), np.array([0.1, 0.2, 0.3]), 0.4)
    T[:3, 3] += [0.01, -0.02, 0.03]
    p = box()
    assert np.allclose(fit(p, apply(T, p)), T, atol=1e-9)
    assert np.allclose(apply(inverse(T), apply(T, p)), p)


def test_screw_reads_back_the_hinge():
    axis, point = np.array([0.6, 0, 0.8]), np.array([0.2, -0.1, 0.05])
    angle, got_axis, got_point, along = screw(turn(axis, point, 0.3))
    assert abs(angle - 0.3) < 1e-9 and abs(along) < 1e-9
    assert np.allclose(got_axis, axis)
    off = point - got_point  # any point on the same line will do
    assert np.linalg.norm(off - (off @ axis) * axis) < 1e-9


def test_screw_reads_back_a_slide():
    angle, axis, _, travel = screw(slide([0, 1, 0], 0.05))
    assert angle == 0 and np.allclose(axis, [0, 1, 0]) and abs(travel - 0.05) < 1e-12


def test_align_finds_a_turn_from_scratch():
    before = box(seed=1)
    T = turn(np.array([0, 0, 1.0]), np.array([0.2, 0.1, 0.2]), 0.05)
    after = apply(T, box(seed=2))  # same surface, sampled at different points
    got, miss = align(before, after, cKDTree(after), np.eye(4), reach=0.05)
    assert miss < 0.005
    assert abs(screw(got)[0] - 0.05) < 0.004
    assert np.abs(apply(got, before) - apply(T, before)).max() < 0.003
