"""A MuJoCo robot standing in for a real one.

The model stays behind the Body interface. Motor order is shuffled and every
motor reports in its own made up ticks (scale, sign and zero are random), so
nothing in the numbers hints at the chain. The cameras are a ring of depth
sensors done with ray casts, with noise.

There are two kinds of camera. The plain one gets as close as it likes, always
fills its picture with what it is asked to look at, and is off by a thousandth
of the distance. STEREO is what a depth camera you can buy does, see below,
and HANDHELD is that camera used the hard way.

Servos are ideal: they go where they are told unless a joint limit or another
part of the robot is in the way, and then they stop there. No sag, no backlash.
"""
import zlib

import mujoco
import numpy as np

HINGE, SLIDE = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)
FINE = 0.002  # radians between a servo's checks for contact, a tenth of that in metres for a slider

# Stereo depth cameras. These are assumptions, set to what the common small ones are
# sold as, not measurements of any one of them:
STEREO = dict(
    nearest=0.25,  # metres: closer than this it gives nothing, so small parts fill only part of the picture
    pitch=np.radians(60) / 640,  # one pixel: a 60 degree view, 640 across
    noise=0.0025,  # depth error of one frame at one metre, in metres. It grows with the square of the distance
    frames=16,  # frames averaged into a look while nothing moves
    stuck=0.3,  # the share of a frame's error that is the same in every frame and does not average out
    scale=0.002,  # each placement reads all its depths long or short by about this share
    shift=0.001,  # metres: how well it is known where the camera stands
    tilt=np.radians(0.1),  # and which way it points
    stays=True,  # the cameras are left where they are for as long as they look at the same thing
)
# The same camera carried by hand: put down afresh for every single look, one frame each.
HANDHELD = dict(STEREO, frames=1, stuck=0.0, stays=False)
CAMERAS = {"stereo": STEREO, "handheld": HANDHELD}


class SimBody:
    def __init__(self, model, seed=0, cameras=20, pixels=256, noise=0.001, key="home", things=0, camera=None):
        self._m = _load(model, things, key)
        m, self._d = self._m, mujoco.MjData(self._m)
        d, rng = self._d, np.random.default_rng(seed)
        self._rng, self._seed = rng, seed
        k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, key)
        if k >= 0:
            mujoco.mj_resetDataKeyframe(m, d, k)
        elif things:
            d.qpos[:] = _start(model, key)
        mujoco.mj_forward(m, d)

        jnt = [j for j in range(m.njnt) if m.jnt_type[j] in (HINGE, SLIDE)]
        self._jnt = rng.permutation(np.array(jnt, int))
        self._adr = m.jnt_qposadr[self._jnt]
        self._home = d.qpos[self._adr].copy()
        hinge = self._hinge = m.jnt_type[self._jnt] == HINGE
        n = len(jnt)
        self._per = np.where(hinge, rng.uniform(200, 1400, n), rng.uniform(4e3, 4e4, n))
        self._per *= rng.choice([-1.0, 1.0], n)
        self._zero = rng.integers(0, 4096, n).astype(float)
        free = np.where(hinge, np.pi, 0.1)
        lim = m.jnt_limited[self._jnt].astype(bool)
        self._lo = np.where(lim, m.jnt_range[self._jnt, 0], self._home - free)
        self._hi = np.where(lim, m.jnt_range[self._jnt, 1], self._home + free)
        self._touching = self._contacts()
        self.knocks = {"own": 0, "things": 0}  # bench only: how often a servo was stopped, and by what

        # what the cameras can see: the visual geoms if the model separates them
        vis = (m.geom_contype == 0) & (m.geom_conaffinity == 0)
        groups = set(m.geom_group[vis]) if vis.any() and not vis.all() else set(m.geom_group)
        self._groups = np.array([g in groups for g in range(6)], np.uint8)
        self._whole = _ball(m, d)
        self.things = int(m.nmocap)  # loose things parked out of sight until a bench puts them somewhere
        self._cameras, self._pixels, self._noise = cameras, pixels, noise
        self._camera = camera  # None for the plain one, or a dict like STEREO

    @property
    def motors(self) -> int:
        return len(self._jnt)

    def read(self) -> np.ndarray:
        q = self._d.qpos[self._adr]
        return np.round(self._zero + self._per * (q - self._home))

    def command(self, ticks) -> None:
        m, d = self._m, self._d
        goal = self._home + (np.round(np.asarray(ticks, float)) - self._zero) / self._per  # a servo takes whole ticks
        goal = np.clip(goal, self._lo, self._hi)
        for i in np.flatnonzero(np.abs(goal - d.qpos[self._adr]) > 1e-9):
            # each servo runs to its target on its own and stops if something is in the way
            adr, start = self._adr[i], d.qpos[self._adr[i]]
            fine = FINE if self._hinge[i] else FINE / 10  # radians or metres between contact checks
            steps = max(1, int(np.ceil(abs(goal[i] - start) / fine)))
            for s in range(1, steps + 1):
                before = d.qpos[adr]
                d.qpos[adr] = start + (goal[i] - start) * s / steps
                mujoco.mj_kinematics(m, d)
                mujoco.mj_collision(m, d)
                new = self._contacts() - self._touching
                if new:
                    loose = any(m.body_mocapid[m.geom_bodyid[g]] >= 0 for pair in new for g in pair)
                    self.knocks["things" if loose else "own"] += 1
                    d.qpos[adr] = before
                    break
        mujoco.mj_forward(m, d)

    def see(self, centre=None, radius=None) -> np.ndarray:
        m, d, out, cam = self._m, self._d, [], self._camera or {}
        if centre is None:
            rig = _rig(*self._whole, 1.5, self._cameras, self._pixels, cam)
        else:
            rig = _rig(np.asarray(centre, float), radius, 1.1, self._cameras, self._pixels, cam)
        view = zlib.crc32(np.round(np.r_[centre, radius] * 1e6).astype(np.int64).tobytes()) if centre is not None else 0
        for i, (origin, vec) in enumerate(rig):
            n = len(vec)
            geom, dist = np.zeros(n, np.int32), np.zeros(n)
            mujoco.mj_multiRay(m, d, origin, vec.ravel(), self._groups, 1, -1, geom, dist, None, n, 1e3)
            hit = dist > cam.get("nearest", 0)
            if not cam:
                far = dist[hit] * (1 + self._noise * self._rng.standard_normal(hit.sum()))
                out.append(origin + vec[hit] * far[:, None])
                continue
            noise = cam["noise"] * np.sqrt(1 / cam.get("frames", 1) + cam.get("stuck", 0) ** 2)
            far = dist[hit] + noise * dist[hit] ** 2 * self._rng.standard_normal(hit.sum())
            # The picture is put into the common frame from where the camera is thought to be, which is
            # a little off. A camera left in its place is off the same way in every look from there.
            off = np.random.default_rng([self._seed, view, i]) if cam.get("stays") else self._rng
            far *= 1 + cam["scale"] * off.standard_normal()
            lean = cam["tilt"] * off.standard_normal(3)
            seen = vec[hit] * far[:, None]
            out.append(origin + cam["shift"] * off.standard_normal(3) + seen + np.cross(lean, seen))
        out = np.concatenate(out)
        if centre is not None:
            out = out[np.linalg.norm(out - centre, axis=1) <= radius]
        return out

    def _contacts(self) -> set:
        d = self._d
        return {(c.geom1, c.geom2) for c in d.contact[: d.ncon] if c.dist < -1e-3}

    def reset(self) -> None:
        """Scoring only. Put every joint back where it started, the way a person would by hand."""
        self._d.qpos[self._adr] = self._home
        mujoco.mj_forward(self._m, self._d)

    def scatter(self, places) -> None:
        """Bench only. Put the loose things down: a position for each, or None to park it out of sight.

        Seven numbers instead of three also turn it: position, then a quaternion.
        """
        for i in range(self.things):
            at = places[i] if i < len(places) and places[i] is not None else [1e3 * (i + 1), 0, 0]
            self._d.mocap_pos[i] = at[:3]
            if len(at) == 7:
                self._d.mocap_quat[i] = np.asarray(at[3:]) / np.linalg.norm(at[3:])
        mujoco.mj_forward(self._m, self._d)

    def touching(self) -> bool:
        """Bench only. Is anything in contact that was not when the robot was switched on?"""
        return bool(self._contacts() - self._touching)

    def put(self, ticks) -> None:
        """Scoring only. Set the joints by hand, anywhere, between two ticks as well."""
        self._d.qpos[self._adr] = self._home + (np.asarray(ticks, float) - self._zero) / self._per
        mujoco.mj_forward(self._m, self._d)

    def follow(self, points, turns=False):
        """Scoring only. Glue points to the parts they sit on now; the result says where they are later.

        With turns it also says how each of those parts has turned since.
        """
        m, d = self._m, self._d
        off = 0.01 * self._whole[1]
        ways = np.array([v for v in np.ndindex(3, 3, 3) if v != (1, 1, 1)], float) - 1
        ways /= np.linalg.norm(ways, axis=1, keepdims=True)
        part, local, geom = [], [], np.zeros(1, np.int32)
        for p in np.atleast_2d(points):
            best, body = np.inf, 0
            for w in ways:  # the surface right under the point is hit from just outside it
                dist = mujoco.mj_ray(m, d, p + off * w, -w, self._groups, 1, -1, geom)
                if dist >= 0 and abs(dist - off) < best:
                    best, body = abs(dist - off), int(m.geom_bodyid[geom[0]])
            part.append(body)
            local.append(d.xmat[body].reshape(3, 3).T @ (p - d.xpos[body]))
        part, local = np.array(part), np.array(local)
        then = d.xmat[part].reshape(-1, 3, 3).copy()
        where = lambda: d.xpos[part] + np.einsum("nij,nj->ni", d.xmat[part].reshape(-1, 3, 3), local)
        if not turns:
            return where
        return lambda: (where(), d.xmat[part].reshape(-1, 3, 3) @ then.transpose(0, 2, 1))

    def truth(self) -> dict:
        """The answer sheet, for scoring only. Discovery never calls this."""
        m, d = self._m, self._d
        q = d.qpos.copy()
        d.qpos[self._adr] = self._home
        mujoco.mj_forward(m, d)
        slot = {int(j): i for i, j in enumerate(self._jnt)}
        parent = []
        for j in self._jnt:
            b, found = m.jnt_bodyid[j], None
            mine = [x for x in range(m.body_jntadr[b], j) if x in slot]
            if mine:
                found = slot[mine[-1]]
            while found is None and b != 0:
                b = m.body_parentid[b]
                a, k = m.body_jntadr[b], m.body_jntnum[b]
                up = [x for x in range(a, a + k) if x in slot] if a >= 0 else []
                found = slot[up[-1]] if up else None
            parent.append(found)
        out = dict(
            parent=parent,
            hinge=(m.jnt_type[self._jnt] == HINGE),
            axis=d.xaxis[self._jnt] * np.sign(self._per)[:, None],
            point=d.xanchor[self._jnt].copy(),
            per_tick=1 / np.abs(self._per),
            lo=self._per * (self._lo - self._home),
            hi=self._per * (self._hi - self._home),
            name=[m.joint(int(j)).name for j in self._jnt],
        )
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        return out


def _start(model, key):
    """Joint positions of the start pose, read from the model as it was before anything was added to it."""
    text = str(model).lstrip().startswith("<")
    plain = mujoco.MjModel.from_xml_string(model) if text else mujoco.MjModel.from_xml_path(str(model))
    d = mujoco.MjData(plain)
    k = mujoco.mj_name2id(plain, mujoco.mjtObj.mjOBJ_KEY, key)
    if k >= 0:
        mujoco.mj_resetDataKeyframe(plain, d, k)
    return d.qpos.copy()


def _ball(m, d):
    """The smallest ball we bother to find around the robot itself: centre and radius."""
    own = m.body_mocapid[m.geom_bodyid] < 0
    lo = (d.geom_xpos[own] - m.geom_rbound[own, None]).min(0)
    hi = (d.geom_xpos[own] + m.geom_rbound[own, None]).max(0)
    return (lo + hi) / 2, np.linalg.norm(hi - lo) / 2


def _load(model, things, key):
    """The robot's model. With things, a few loose objects are added, parked far away until a bench places them."""
    if isinstance(model, mujoco.MjModel):
        return model
    text = str(model).lstrip().startswith("<")
    plain = mujoco.MjModel.from_xml_string(model) if text else mujoco.MjModel.from_xml_path(str(model))
    if not things:
        return plain
    d = mujoco.MjData(plain)
    k = mujoco.mj_name2id(plain, mujoco.mjtObj.mjOBJ_KEY, key)
    if k >= 0:
        mujoco.mj_resetDataKeyframe(plain, d, k)
    mujoco.mj_forward(plain, d)
    size = _ball(plain, d)[1]
    # they have to show up in the cameras and stop a limb, whichever geoms the model uses for either
    vis = (plain.geom_contype == 0) & (plain.geom_conaffinity == 0)
    group = int(plain.geom_group[vis][0]) if vis.any() and not vis.all() else int(plain.geom_group[0])
    bits = int(np.bitwise_or.reduce(plain.geom_contype | plain.geom_conaffinity)) or 1
    spec = mujoco.MjSpec.from_string(model) if text else mujoco.MjSpec.from_file(str(model))
    for key_ in list(spec.keys):
        spec.delete(key_)  # a keyframe would have to place the things too; the start pose is set from the plain model instead
    rng = np.random.default_rng(things)
    for i in range(things):
        body = spec.worldbody.add_body(name=f"thing{i}", mocap=True, pos=[1e3 * (i + 1), 0, 0])
        kind = i % 3
        if kind == 0:
            shape = dict(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[size * rng.uniform(0.05, 0.09), 0, 0])
        elif kind == 1:
            shape = dict(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(size * rng.uniform(0.04, 0.1, 3)))
        else:
            shape = dict(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[size * 0.03, size * rng.uniform(0.3, 0.5), 0])
        body.add_geom(group=group, contype=bits, conaffinity=bits, **shape)
    return spec.compile()


def _rig(centre, radius, wide, cameras, pixels, cam):
    """Depth cameras spread over a sphere around a ball, all looking in.

    The plain camera stands three radii off and spends all its pixels on the
    ball. One with a nearest distance stays that far from the ball, and with
    a fixed pixel size a small ball then gets few of them. Its error grows
    fast with distance, so it stands as close as its field of view lets it.
    """
    reach, half = max(3.0 * radius, cam.get("nearest", 0) + radius), wide * radius
    if "pitch" in cam:
        reach = max(2.2 * radius, cam["nearest"] + radius)
        half = min(wide, 1.2) * radius  # at 2.2 radii that is a view 57 degrees across
        pixels = int(np.clip(np.ceil(2 * np.arctan(half / reach) / cam["pitch"]), 8, pixels))
    g = np.linspace(-1, 1, pixels) * half / reach
    gx, gy = np.meshgrid(g, g)
    for i in range(cameras):
        z = 1 - 2 * (i + 0.5) / cameras
        a = i * np.pi * (3 - np.sqrt(5))
        out = np.array([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z])
        side = np.cross(out, [0, 0, 1.0] if abs(out[2]) < 0.9 else [1.0, 0, 0])
        side /= np.linalg.norm(side)
        up = np.cross(side, out)
        vec = -out + gx[..., None] * side + gy[..., None] * up
        vec = (vec / np.linalg.norm(vec, axis=-1, keepdims=True)).reshape(-1, 3)
        yield centre + out * reach, vec
