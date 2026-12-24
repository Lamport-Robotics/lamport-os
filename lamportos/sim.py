"""A MuJoCo robot standing in for a real one.

The model stays behind the Body interface. Motor order is shuffled and every
motor reports in its own made up ticks (scale, sign and zero are random), so
nothing in the numbers hints at the chain. The cameras are a ring of depth
sensors done with ray casts, with noise.

There are two kinds of camera. The plain one gets as close as it likes, always
fills its picture with what it is asked to look at, and is off by a thousandth
of the distance. STEREO is what a depth camera you can buy does, see below,
and HANDHELD is that camera used the hard way.

Servos are ideal: they go where they are told, all together, unless a joint
limit or another part of the robot is in the way, and then the one that is
held up stops there. No sag, no backlash.
"""
import zlib

import mujoco
import numpy as np

HINGE, SLIDE = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)
FINE = 0.002  # radians between a servo's checks for contact, a tenth of that in metres for a slider
TOUCH = 0.003  # metres: a part that has stopped this close to a thing is pressing on it. Nothing here is pushed that last bit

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
# The same camera on stands around the robot, as a few of them on a bench would be: put down once,
# a little above the robot and looking down at it, and never moved. A closer look is the same
# picture with less of it kept.
TRIPODS = dict(STEREO, fixed=True)
# A stereo camera made to be carried on a hand: the same, and it can read what the hand holds.
CLOSE = dict(STEREO, nearest=0.07)
CAMERAS = {"stereo": STEREO, "handheld": HANDHELD, "tripods": TRIPODS}


class SimBody:
    def __init__(self, model, seed=0, cameras=20, pixels=256, noise=0.001, key="home", things=0, camera=None, tied=True):
        self._m = _load(model, things, key)
        m, self._d = self._m, mujoco.MjData(self._m)
        d, rng = self._d, np.random.default_rng(seed)
        self._rng, self._seed = rng, seed
        k = _key(m, key)
        if k >= 0:
            mujoco.mj_resetDataKeyframe(m, d, k)
        elif things:
            d.qpos[:] = _start(model, key)
        mujoco.mj_forward(m, d)

        jnt = [j for j in range(m.njnt) if m.jnt_type[j] in (HINGE, SLIDE)]
        # With tied, joints the model gears to another joint have no motor of their own, as on the
        # real robot: one motor, and every part it moves goes with it.
        follow = {f: v for f, v in (_ties(m) if tied else {}).items() if f in jnt and v[0] in jnt}
        jnt = [j for j in jnt if j not in follow]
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
        slot = {int(j): i for i, j in enumerate(self._jnt)}
        self._also = []  # for each joint that is led: its place in qpos, the motor that leads it, how far it goes for one of that motor's, where it started, which joint it is
        for f, (lead, ratio) in follow.items():
            at = float(d.qpos[m.jnt_qposadr[f]])
            self._also.append((int(m.jnt_qposadr[f]), slot[lead], ratio, at, f))
            if m.jnt_limited[f]:  # a motor stops where the first of its parts does
                ends = self._home[slot[lead]] + (m.jnt_range[f] - at) / ratio
                self._lo[slot[lead]] = max(self._lo[slot[lead]], ends.min())
                self._hi[slot[lead]] = min(self._hi[slot[lead]], ends.max())
        inside = np.clip(self._home, self._lo, self._hi)
        if np.any(inside != self._home):  # a model can be saved a hair past one of its own stops. A joint cannot be
            self._home = inside
            d.qpos[self._adr] = inside
            self._lead()
            mujoco.mj_forward(m, d)
        self._touching = self._contacts()
        self._rest = {}  # how deep each touch was the last time the robot stood still
        self.knocks = {"own": 0, "things": 0}  # bench only: how often a servo was stopped, and by what

        # what the cameras can see: the visual geoms if the model separates them
        vis = (m.geom_contype == 0) & (m.geom_conaffinity == 0)
        groups = set(m.geom_group[vis]) if vis.any() and not vis.all() else set(m.geom_group)
        # Some models give most parts a shape to look at and a shape to collide with, and a few
        # parts just one shape for both. Those parts are there to be seen as well: a viewer draws them.
        alpha = m.geom_rgba[:, 3].copy()
        if m.nmat:
            alpha[m.geom_matid >= 0] = m.mat_rgba[m.geom_matid[m.geom_matid >= 0], 3]
        for b in range(1, m.nbody):
            mine = np.flatnonzero(m.geom_bodyid == b)
            if len(mine) and not np.isin(m.geom_group[mine], list(groups)).any():
                m.geom_group[mine[(m.geom_group[mine] <= 2) & (alpha[mine] > 0)]] = min(groups)
        self._groups = np.array([g in groups for g in range(6)], np.uint8)
        self._whole = _ball(m, d)
        self.things = int(m.nmocap)  # loose things parked out of sight until a bench puts them somewhere
        loose = [b for b in range(m.nbody) if m.body_mocapid[b] >= 0]
        self._thing = sorted(loose, key=lambda b: m.body_mocapid[b])  # the body of each thing
        self._solid = [g for g in range(m.ngeom) if m.body_mocapid[m.geom_bodyid[g]] < 0 and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self._held = {}  # thing -> (the part that carries it, where it sits on that part, the other part, where that is from the first)
        self._loose = []  # things let go of during a move, to come down when it is over
        self.floor = None  # with a height here, a thing that is let go comes down to it if nothing else is under it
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
        start = d.qpos[self._adr].copy()
        move = np.flatnonzero(np.abs(goal - start) > 1e-9)
        if len(move):
            # The servos run together and get there together. One that is held up stops where it
            # is; the rest go on. Contact is looked for every FINE of the one with furthest to go.
            adr, fine = self._adr[move], np.where(self._hinge[move], FINE, FINE / 10)
            steps = int(np.ceil(np.abs(goal[move] - start[move]) / fine).max())
            live = np.ones(len(move), bool)
            for s in range(1, steps + 1):
                before = d.qpos[adr].copy()
                want = np.where(live, start[move] + (goal[move] - start[move]) * s / steps, before)
                hit = self._put(adr, want)
                if hit is None:
                    continue
                # something is in the way. Whichever servo it lets through when that one alone
                # holds still is the one being held up. If no single one is, they all are.
                for k in np.flatnonzero(live):
                    without = want.copy()
                    without[k] = before[k]
                    if self._put(adr, without) is None:
                        live[k] = False
                        break
                else:
                    live[:] = False
                    self._put(adr, before)
                self.knocks["things" if hit else "own"] += 1
                if not live.any():
                    break
        mujoco.mj_forward(m, d)
        if self.things:
            self._grasp()

    def fits(self, ticks) -> bool:
        """For a bench that has to set a fair task: could the robot be in this pose at all? Nothing is moved."""
        d, q = self._d, self._d.qpos.copy()
        goal = self._home + (np.round(np.asarray(ticks, float)) - self._zero) / self._per
        held = np.clip(goal, self._lo, self._hi)
        ok = bool(np.abs((held - goal) * self._per).max() <= 2) and self._put(self._adr, held) is None  # a tick or two past a stop is at the stop
        d.qpos[:] = q
        mujoco.mj_forward(self._m, d)
        return ok

    def _lead(self) -> None:
        """Every joint that is geared to a motor goes where the motor is."""
        q = self._d.qpos
        for adr, lead, ratio, at, _ in self._also:
            q[adr] = at + ratio * (q[self._adr[lead]] - self._home[lead])

    def _put(self, adr, q):
        """Set some joints. None if nothing new is touching; otherwise whether what is touching is a loose thing."""
        m, d = self._m, self._d
        d.qpos[adr] = q
        self._lead()
        mujoco.mj_kinematics(m, d)
        bumped = self._carry()
        mujoco.mj_collision(m, d)
        # News is a touch that was not there, or one that has got deeper. A part that already rests on
        # something can come off it, or it could never let go of what it held.
        deep = self._depths()
        new = {pair for pair, far in deep.items() if pair not in self._touching and far < self._rest.get(pair, 0.0) - 1e-5}
        if self._held:  # what holds a thing touches it, and that is not news
            grip = {frozenset((self._thing[i], part)) for i, h in self._held.items() for part in (h[0], h[2])}
            new = {pair for pair in new if frozenset(int(m.geom_bodyid[g]) for g in pair) not in grip}
        if not new and not bumped:
            self._rest = deep
            return None
        return bool(bumped or any(m.body_mocapid[m.geom_bodyid[g]] >= 0 for pair in new for g in pair))

    def see(self, centre=None, radius=None) -> np.ndarray:
        cam = self._camera or {}
        if centre is None or cam.get("fixed"):
            rig, view = _rig(*self._whole, 1.5, self._cameras, self._pixels, cam), 0
        else:
            rig = _rig(np.asarray(centre, float), radius, 1.1, self._cameras, self._pixels, cam)
            view = zlib.crc32(np.round(np.r_[centre, radius] * 1e6).astype(np.int64).tobytes())
        out = np.concatenate([self._shot(i, origin, vec, view) for i, (origin, vec) in enumerate(rig)])
        if centre is not None:
            out = out[np.linalg.norm(out - centre, axis=1) <= radius]
        return out

    def _shot(self, i, origin, vec, view, placed=True) -> np.ndarray:
        """What one camera sees, in the frame every camera reports in. Without placed, as if it were known exactly where the camera stands."""
        m, d, cam, n = self._m, self._d, self._camera or {}, len(vec)
        geom, dist = np.zeros(n, np.int32), np.zeros(n)
        mujoco.mj_multiRay(m, d, origin, vec.ravel(), self._groups, 1, -1, geom, dist, None, n, 1e3)
        hit = dist > cam.get("nearest", 0)
        if not cam:
            far = dist[hit] * (1 + self._noise * self._rng.standard_normal(hit.sum()))
            return origin + vec[hit] * far[:, None]
        noise = cam["noise"] * np.sqrt(1 / cam.get("frames", 1) + cam.get("stuck", 0) ** 2)
        far = dist[hit] + noise * dist[hit] ** 2 * self._rng.standard_normal(hit.sum())
        # The picture is put into the common frame from where the camera is thought to be, which is
        # a little off. A camera left in its place is off the same way in every look from there.
        off = np.random.default_rng([self._seed, view, i]) if cam.get("stays") else self._rng
        far *= 1 + cam["scale"] * off.standard_normal()
        lean, shift = cam["tilt"] * off.standard_normal(3), cam["shift"] * off.standard_normal(3)
        seen = vec[hit] * far[:, None]
        return origin + shift + seen + np.cross(lean, seen) if placed else origin + seen

    def eyes(self) -> list:
        """The cameras one at a time, for a rig nobody has measured: each gives what it sees in a frame of its own."""
        return [_Eye(self, i) for i in range(self._cameras)]

    def aboard(self, part, at=(0, 0, 0), ahead=(0, 0, 1), down=(0, 1, 0), camera=None, size=(320, 240)) -> "_Aboard":
        """One depth camera screwed to a part of the robot, by the part's name. at, ahead and down are in that part's own frame."""
        return _Aboard(self, part, at, ahead, down, STEREO if camera is None else camera, size)

    # Holding things. There is no weight and no friction here, only this: a thing touched from two
    # opposite sides by two parts of the robot goes where they go, and when they let go it comes
    # straight down onto whatever is under it. It is never pushed, tipped or slid.

    def _pose(self, body):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self._d.xmat[body].reshape(3, 3), self._d.xpos[body]
        return T

    def _set(self, i, T) -> None:
        self._d.mocap_pos[i] = T[:3, 3]
        mujoco.mju_mat2Quat(self._d.mocap_quat[i], T[:3, :3].ravel())

    def _apart(self, a, b, most=0.02) -> float:
        """The least distance between the geoms of two bodies, below zero if one is in the other."""
        m, pair = self._m, np.zeros(6)
        ga = range(m.body_geomadr[a], m.body_geomadr[a] + m.body_geomnum[a])
        gb = range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
        return min((mujoco.mj_geomDistance(m, self._d, x, y, most, pair) for x in ga for y in gb), default=most)

    def _carry(self) -> bool:
        """Take the held things along. Says whether one of them ran into another thing on the way."""
        if not self._held:
            return False
        for i, (part, seat, other, grip) in list(self._held.items()):
            # the two parts that hold it have moved against each other: they are letting go, and it stays behind
            if np.abs(np.linalg.inv(self._pose(part)) @ self._pose(other) - grip)[:3].max() > 2e-4:
                del self._held[i]
                self._loose.append(i)
            else:
                self._set(i, self._pose(part) @ seat)
        mujoco.mj_kinematics(self._m, self._d)
        return any(self._apart(self._thing[i], self._thing[k]) < -1e-3 for i in self._held for k in range(self.things) if k != i)

    def _pinched(self, i):
        """The part that would carry a thing, if two parts hold it between them."""
        m, d, pair, sides = self._m, self._d, np.zeros(6), []
        centre = d.xpos[self._thing[i]]
        for mine in range(m.body_geomadr[self._thing[i]], m.body_geomadr[self._thing[i]] + m.body_geomnum[self._thing[i]]):
            for g in self._solid:
                dist = mujoco.mj_geomDistance(m, d, g, mine, 0.01, pair)
                if dist < TOUCH:
                    # which way the part presses: out of its own surface, towards the thing
                    way = (pair[3:] - pair[:3]) / dist if abs(dist) > 1e-6 else centre - pair[:3]
                    sides.append((int(m.geom_bodyid[g]), way / max(np.linalg.norm(way), 1e-9)))
        for k, (a, u) in enumerate(sides):
            for b, v in sides[k + 1 :]:
                if a != b and u @ v < -0.5:
                    return a, b
        return None

    def _grasp(self) -> None:
        """After a move: what is pinched now is held, what no longer is comes down."""
        d = self._d
        for i in range(self.things):
            if d.mocap_pos[i][0] > 500:  # parked
                continue
            parts = self._pinched(i)
            if parts and i not in self._held:
                back = np.linalg.inv(self._pose(parts[0]))
                self._held[i] = (parts[0], back @ self._pose(self._thing[i]), parts[1], back @ self._pose(parts[1]))
            elif not parts and i in self._held:
                del self._held[i]
                self._loose.append(i)
        for i in self._loose:
            if i not in self._held:
                self._drop(i)
        self._loose = []

    def _drop(self, i) -> None:
        m, d, body = self._m, self._d, self._thing[i]
        others = [self._thing[k] for k in range(self.things) if k != i]

        def lowest(g) -> float:
            turn, box = d.geom_xmat[g].reshape(3, 3), m.geom_aabb[g]
            return float((d.geom_xpos[g] + turn @ box[:3])[2] - np.abs(turn[2]) @ box[3:])

        def rests() -> bool:
            low = min(lowest(g) for g in range(m.body_geomadr[body], m.body_geomadr[body] + m.body_geomnum[body]))
            return (self.floor is not None and low <= self.floor) or any(self._apart(body, o) < 5e-4 for o in others)

        for step in (5e-3, 5e-4):
            while not rests() and d.mocap_pos[i][2] > -10:
                d.mocap_pos[i][2] -= step
                mujoco.mj_kinematics(m, d)
            if step > 1e-3:  # back up once, and come down again slowly
                d.mocap_pos[i][2] += step
                mujoco.mj_kinematics(m, d)
        mujoco.mj_forward(m, d)

    def held(self) -> list:
        """Bench only. Which things the robot has hold of."""
        return sorted(self._held)

    def thing(self, i) -> np.ndarray:
        """Bench only. Where a thing is."""
        return self._d.mocap_pos[i].copy()

    def _depths(self) -> dict:
        """Every pair of shapes that are in each other by more than a millimetre, and how far."""
        d, out = self._d, {}
        for c in d.contact[: d.ncon]:
            if c.dist < -1e-3:
                out[(c.geom1, c.geom2)] = min(c.dist, out.get((c.geom1, c.geom2), 0.0))
        return out

    def _contacts(self) -> set:
        return set(self._depths())

    def reset(self) -> None:
        """Scoring only. Put every joint back where it started, the way a person would by hand."""
        self._d.qpos[self._adr] = self._home
        self._lead()
        self._held, self._loose, self._rest = {}, [], {}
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
        self._lead()
        mujoco.mj_forward(self._m, self._d)
        self._rest = self._depths()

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
        self._lead()
        mujoco.mj_forward(m, d)
        slot = {int(j): i for i, j in enumerate(self._jnt)}
        slot.update({f: len(self._jnt) + k for k, (*_, f) in enumerate(self._also)})  # led joints are numbered after the motors
        parent = []
        for j in list(self._jnt) + [f for *_, f in self._also]:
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
        n = len(self._jnt)
        also = [
            dict(
                motor=lead, name=m.joint(f).name, hinge=bool(m.jnt_type[f] == HINGE), parent=parent[n + k],
                axis=d.xaxis[f] * np.sign(self._per[lead] * ratio), point=d.xanchor[f].copy(), per_tick=abs(ratio / self._per[lead]),
            )
            for k, (_, lead, ratio, _, f) in enumerate(self._also)
        ]
        out = dict(
            also=also,  # what else each motor moves, if the body is tied
            parent=parent[:n],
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


def _key(m, key) -> int:
    """Which of a model's saved poses it starts in, or -1 for the pose it was built in.

    The one called key, if it has one. But a model can be built in a pose no
    robot could be in, two arms run through each other, with the pose it does
    rest in saved under some other name. A robot is never switched on with
    its parts inside one another: if they are in the built pose and a saved
    pose has none of that, the saved pose is where it starts.
    """
    k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, key)
    if k >= 0 or not m.nkey:
        return k
    d = mujoco.MjData(m)

    def inside(q) -> int:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        return sum(c.dist < -1e-3 for c in d.contact[: d.ncon])

    if inside(m.qpos0):
        for k in range(m.nkey):
            if not inside(m.key_qpos[k]):
                return k
    return -1


def _start(model, key):
    """Joint positions of the start pose, read from the model as it was before anything was added to it."""
    text = str(model).lstrip().startswith("<")
    plain = mujoco.MjModel.from_xml_string(model) if text else mujoco.MjModel.from_xml_path(str(model))
    d = mujoco.MjData(plain)
    k = _key(plain, key)
    if k >= 0:
        mujoco.mj_resetDataKeyframe(plain, d, k)
    return d.qpos.copy()


def _ball(m, d):
    """The smallest ball we bother to find around the robot itself: centre and radius."""
    own = m.body_mocapid[m.geom_bodyid] < 0
    lo = (d.geom_xpos[own] - m.geom_rbound[own, None]).min(0)
    hi = (d.geom_xpos[own] + m.geom_rbound[own, None]).max(0)
    return (lo + hi) / 2, np.linalg.norm(hi - lo) / 2


def _ties(m) -> dict:
    """Joints the model gears to another: for each, the joint that leads it and how far it goes for one of the leader's."""
    pairs = {}
    for e in range(m.neq):
        if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_active0[e] and m.eq_obj2id[e] >= 0:
            c = m.eq_data[e]
            if abs(c[1]) > 1e-9 and np.abs(c[2:5]).max() < 1e-9:  # geared straight: so much of one for so much of the other
                pairs[int(m.eq_obj1id[e])] = (int(m.eq_obj2id[e]), float(c[1]))
    out = {}
    for f in pairs:
        lead, ratio, seen = f, 1.0, {f}
        while lead in pairs and pairs[lead][0] not in seen:
            lead, ratio = pairs[lead][0], ratio * pairs[lead][1]
            seen.add(lead)
        if lead not in pairs:  # a ring of joints each led by the next has no motor to start from
            out[f] = (lead, ratio)
    return out


def _load(model, things, key):
    """The robot's model. With things, a few loose objects are added, parked far away until a bench places them."""
    if isinstance(model, mujoco.MjModel):
        return model
    text = str(model).lstrip().startswith("<")
    plain = mujoco.MjModel.from_xml_string(model) if text else mujoco.MjModel.from_xml_path(str(model))
    if not things:
        return plain
    d = mujoco.MjData(plain)
    k = _key(plain, key)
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
    if not isinstance(things, int):  # a bench that wants particular things says what they are
        for i, t in enumerate(things):
            body = spec.worldbody.add_body(name=f"thing{i}", mocap=True, pos=[1e3 * (i + 1), 0, 0])
            if "box" in t:
                shape = dict(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(t["box"]))
            elif "can" in t:
                shape = dict(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[t["can"][0], t["can"][1], 0])
            else:
                shape = dict(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[t["ball"], 0, 0])
            body.add_geom(group=group, contype=bits, conaffinity=bits, **shape)
        return spec.compile()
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
    Cameras on stands are not all round the ball but in a ring, above it.
    """
    reach, half = max(3.0 * radius, cam.get("nearest", 0) + radius), wide * radius
    if "pitch" in cam:
        reach = max(2.2 * radius, cam["nearest"] + radius)
        half = min(wide, 1.2) * radius  # at 2.2 radii that is a view 57 degrees across
        pixels = int(np.clip(np.ceil(2 * np.arctan(half / reach) / cam["pitch"]), 8, pixels))
    g = np.linspace(-1, 1, pixels) * half / reach
    gx, gy = np.meshgrid(g, g)
    for i in range(cameras):
        side, up, out = _stand(i, cameras, cam.get("fixed"))
        vec = -out + gx[..., None] * side + gy[..., None] * up
        vec = (vec / np.linalg.norm(vec, axis=-1, keepdims=True)).reshape(-1, 3)
        yield centre + out * reach, vec


def _stand(i, cameras, ring=False):
    """Which way camera i is from the middle of what it looks at, and its own right and up."""
    if ring:
        a, high = 2 * np.pi * (i + 0.25) / cameras, np.radians(35)
        out = np.array([np.cos(high) * np.cos(a), np.cos(high) * np.sin(a), np.sin(high)])
    else:
        z = 1 - 2 * (i + 0.5) / cameras
        a = i * np.pi * (3 - np.sqrt(5))
        out = np.array([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z])
    side = np.cross(out, [0, 0, 1.0] if abs(out[2]) < 0.9 else [1.0, 0, 0])
    side /= np.linalg.norm(side)
    return side, np.cross(side, out), out


class _Eye:
    """One of a simulated body's cameras on its own. What it sees comes in its own frame: x to its right, y up, z the way it looks."""

    def __init__(self, body: SimBody, i: int):
        self._body, self._i = body, i
        cam = body._camera or {}
        origin, self._vec = list(_rig(*body._whole, 1.5, body._cameras, body._pixels, cam))[i]
        side, up, out = _stand(i, body._cameras, cam.get("fixed"))
        self.truth = np.eye(4)  # scoring only: from this camera's frame to the one see() reports in
        self.truth[:3, :3], self.truth[:3, 3] = np.c_[side, up, -out], origin
        # scoring only as well: every depth this camera reads comes out this many times too long
        self.long = 1 + cam["scale"] * np.random.default_rng([body._seed, 0, i]).standard_normal() if cam.get("stays") else 1.0

    def look(self) -> np.ndarray:
        seen = self._body._shot(self._i, self.truth[:3, 3], self._vec, 0, placed=False)
        return (seen - self.truth[:3, 3]) @ self.truth[:3, :3]


class _Aboard:
    """A depth camera that rides on a part of a simulated robot. Its frame is the usual one: x to the right, y down, z ahead."""

    def __init__(self, body: SimBody, part, at, ahead, down, cam, size):
        self._body, self._cam, self._part = body, cam, mujoco.mj_name2id(body._m, mujoco.mjtObj.mjOBJ_BODY, part)
        if self._part < 0:
            raise ValueError(f"no part is called {part}")
        z = np.asarray(ahead, float) / np.linalg.norm(ahead)
        y = np.asarray(down, float) - (np.asarray(down, float) @ z) * z
        y /= np.linalg.norm(y)
        self._seat = np.eye(4)  # where it sits on the part
        self._seat[:3, :3], self._seat[:3, 3] = np.c_[np.cross(y, z), y, z], at
        self._wide, high = size
        f = 320 / np.tan(320 * cam["pitch"]) * self._wide / 640  # the same view whatever the size of the picture
        u, v = np.meshgrid(np.arange(self._wide) - (self._wide - 1) / 2, np.arange(high) - (high - 1) / 2)
        ray = np.stack([u / f, v / f, np.ones_like(u)], -1).reshape(-1, 3)
        self._ray = ray / np.linalg.norm(ray, axis=1, keepdims=True)
        self._rng = np.random.default_rng([body._seed, 77])
        self.long = 1 + cam["scale"] * self._rng.standard_normal()  # scoring only: every depth it reads comes out this many times too long

    @property
    def truth(self) -> np.ndarray:
        """Scoring only: from this camera's frame to the simulator's, as the robot stands now."""
        return self._body._pose(self._part) @ self._seat

    def look(self) -> np.ndarray:
        body, cam, T, n = self._body, self._cam, self.truth, len(self._ray)
        geom, dist = np.zeros(n, np.int32), np.zeros(n)
        mujoco.mj_multiRay(body._m, body._d, T[:3, 3], (self._ray @ T[:3, :3].T).ravel(), body._groups, 1, -1, geom, dist, None, n, 1e3)
        dist[dist < 0] = 1e3  # nothing there: further than it can read
        # A pixel on the edge of something in front of something else reads somewhere between the two
        grid = dist.reshape(-1, self._wide)
        beside = np.roll(grid, 1, 1).ravel()
        edge = np.abs(beside - dist) > 0.05 * dist
        dist[edge] += self._rng.uniform(0, 1, edge.sum()) * (beside - dist)[edge]
        hit = (dist > cam["nearest"]) & (dist < 6)
        noise = cam["noise"] * np.sqrt(1 / cam["frames"] + cam["stuck"] ** 2)
        far = dist[hit] + noise * dist[hit] ** 2 * self._rng.standard_normal(hit.sum())
        return self._ray[hit] * (self.long * far)[:, None]
