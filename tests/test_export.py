"""The URDF has to say the same thing the model does."""
import json

import mujoco
import numpy as np

from lamportos.export import export
from lamportos.geometry import apply
from lamportos.model import Model


def test_the_urdf_moves_like_the_model(learned, tmp_path):
    _, skeleton = learned
    model = Model(skeleton)
    path = export(model, tmp_path, "arm")
    there = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(there)
    joints = json.loads((tmp_path / "joints.json").read_text())["joints"]
    assert len(joints) == there.njnt == int(model.known.sum())
    rng = np.random.default_rng(0)
    for _ in range(20):
        ticks = model.home.copy()
        for row in joints:
            j = row["motor"]
            ticks[j] += np.round(rng.uniform(model.lo[j], model.hi[j]))
            data.qpos[there.joint(row["joint"]).qposadr[0]] = (ticks[j] - row["ticks_at_zero"]) * row["per_tick"]
        mujoco.mj_kinematics(there, data)
        frames = model.frames(ticks)
        for row in joints:
            j = row["motor"]
            body = there.body(f"link{j}").id
            spot = model.point[j] if model.hinge[j] else np.median(model.cloud[model.link == j].astype(float), 0)
            assert np.allclose(data.xpos[body], apply(frames[j], spot), atol=1e-5)
            assert np.allclose(data.xmat[body].reshape(3, 3), frames[j][:3, :3], atol=1e-5)


def test_limits_and_units_are_written_down(learned, tmp_path):
    _, skeleton = learned
    model = Model(skeleton)
    export(model, tmp_path)
    said = json.loads((tmp_path / "joints.json").read_text())
    assert {r["kind"] for r in said["joints"]} == {"revolute", "prismatic"}
    for r in said["joints"]:
        assert r["lower"] < r["upper"] and r["per_tick"] > 0
    assert (tmp_path / "meshes" / "base.stl").stat().st_size > 84
