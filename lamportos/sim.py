"""A MuJoCo robot standing in for a real one.

The model stays behind the Body interface. Motor order is shuffled and every
motor reports in its own made up ticks (scale, sign and zero are random), so
nothing in the numbers hints at the chain. The cameras are a ring of depth
sensors done with ray casts, with noise.

Servos are ideal: they go where they are told unless a joint limit or another
part of the robot is in the way, and then they stop there. No sag, no backlash.
"""
import mujoco
import numpy as np

HINGE, SLIDE = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)


class SimBody:
    def __init__(self, model, seed=0, cameras=20, pixels=256, noise=0.001, key="home"):
        if isinstance(model, mujoco.MjModel):
            self._m = model
        elif str(model).lstrip().startswith("<"):
            self._m = mujoco.MjModel.from_xml_string(model)
        else:
            self._m = mujoco.MjModel.from_xml_path(str(model))
        m, self._d = self._m, mujoco.MjData(self._m)
        d, rng = self._d, np.random.default_rng(seed)
        self._rng = rng
        k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, key)
        if k >= 0:
            mujoco.mj_resetDataKeyframe(m, d, k)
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

        # what the cameras can see: the visual geoms if the model separates them
        vis = (m.geom_contype == 0) & (m.geom_conaffinity == 0)
        groups = set(m.geom_group[vis]) if vis.any() and not vis.all() else set(m.geom_group)
        self._groups = np.array([g in groups for g in range(6)], np.uint8)
        lo = (d.geom_xpos - m.geom_rbound[:, None]).min(0)
        hi = (d.geom_xpos + m.geom_rbound[:, None]).max(0)
        self._whole = (lo + hi) / 2, np.linalg.norm(hi - lo) / 2
        self._cameras, self._pixels, self._noise = cameras, pixels, noise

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
            fine = 0.01 if self._hinge[i] else 0.001  # radians or metres between contact checks
            steps = max(1, int(np.ceil(abs(goal[i] - start) / fine)))
            for s in range(1, steps + 1):
                before = d.qpos[adr]
                d.qpos[adr] = start + (goal[i] - start) * s / steps
                mujoco.mj_forward(m, d)
                if self._contacts() - self._touching:
                    d.qpos[adr] = before
                    break
        mujoco.mj_forward(m, d)

    def see(self, centre=None, radius=None) -> np.ndarray:
        m, d, out = self._m, self._d, []
        if centre is None:
            rig = _rig(*self._whole, 1.5, self._cameras, self._pixels)
        else:
            rig = _rig(np.asarray(centre, float), radius, 1.1, self._cameras, self._pixels)
        for origin, vec in rig:
            n = len(vec)
            geom, dist = np.zeros(n, np.int32), np.zeros(n)
            mujoco.mj_multiRay(m, d, origin, vec.ravel(), self._groups, 1, -1, geom, dist, None, n, 1e3)
            hit = dist > 0
            far = dist[hit] * (1 + self._noise * self._rng.standard_normal(hit.sum()))
            out.append(origin + vec[hit] * far[:, None])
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

    def follow(self, points):
        """Scoring only. Glue points to the parts they sit on now; the result says where they are later."""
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
        return lambda: d.xpos[part] + np.einsum("nij,nj->ni", d.xmat[part].reshape(-1, 3, 3), local)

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


def _rig(centre, radius, wide, cameras, pixels):
    """Depth cameras spread over a sphere around a ball, all looking in."""
    reach, half = 3.0 * radius, wide * radius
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
