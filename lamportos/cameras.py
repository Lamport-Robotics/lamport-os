"""Depth cameras that stand where they were put, made into the robot's eyes.

A camera gives points in a frame of its own, and most of what it sees is the
room. A body has to give points on the robot, in one frame that stays put.
Nobody measures where the cameras stand. The robot moves a joint, every
camera that can see it finds the line that joint turns about, and that line
is the same line whoever looks at it. A few joints seen by two cameras say
where the one stands from the other.
"""
import numpy as np
from scipy.spatial import cKDTree

from .discover import _Counted, _Eyes, _grain, _probe
from .geometry import align, apply


class Rig:
    """Some cameras, each with a look() that gives (n, 3) metres in its own frame."""

    still = True  # they cannot move in or look from a new side, and learning is told so

    def __init__(self, cameras):
        self.cameras = list(cameras)
        self.at = [np.eye(4) for _ in self.cameras]  # each camera's frame in the frame of the first one that is used
        self.used = [True] * len(self.cameras)
        self.ball = None  # where the robot is, centre and radius in that frame. What lies outside is the room
        self.floor = None  # how thick a slice at z = 0 is the flat thing the robot stands on, once that has been found
        self.joints = []  # what each camera made of each motor while it was being placed
        self.tables = []  # what the robot stands on as each camera has it in its own frame, or None

    def see(self, centre=None, radius=None) -> np.ndarray:
        out = np.vstack([apply(T, cam.look()) for cam, T, use in zip(self.cameras, self.at, self.used, strict=True) if use])
        for middle, far in ((self.ball or (None, None)), (centre, radius)):
            if middle is not None:
                out = out[np.linalg.norm(out - middle, axis=1) <= far]
        if self.floor is not None:
            out = out[out[:, 2] > self.floor]  # the table is not the robot and not a thing on it
        return out

    def save(self, path) -> None:
        """Keep where the cameras were found to stand. While nobody moves one, the robot need not be moved for it again."""
        np.savez(path, at=np.array(self.at), used=np.array(self.used), ball=np.r_[self.ball], floor=np.nan if self.floor is None else self.floor)

    def load(self, path) -> None:
        kept = np.load(path)
        if len(kept["at"]) != len(self.cameras):
            raise ValueError(f"{path} is for {len(kept['at'])} cameras and there are {len(self.cameras)} now. Remove it and they are placed afresh")
        self.at, self.used = list(kept["at"]), [bool(u) for u in kept["used"]]
        self.ball = (kept["ball"][:3], float(kept["ball"][3]))
        self.floor = None if np.isnan(kept["floor"]) else float(kept["floor"])

    def place(self, motors, say=None) -> None:
        """Work out where the cameras stand from each other and where the robot is in what they see.

        The robot is moved for it: every motor to both its ends, to see what
        is robot and what is room, and then one motor after another the way
        learning moves them, once for each camera, until every camera has
        enough joints in common with one that is already placed.
        """
        say = say or (lambda *_: None)
        self.at, self.ball, self.floor = [np.eye(4) for _ in self.cameras], None, None
        whole = [cam.look() for cam in self.cameras]
        balls = _stir(motors, [cam.look for cam in self.cameras])
        self.used = [ball is not None for ball in balls]
        for c, use in enumerate(self.used):
            if not use:
                say(f"camera {c}: nothing it sees moves with the robot. Left out")
        if not any(self.used):
            raise RuntimeError("no camera saw anything move when the motors were run. Are they pointed at the robot?")
        views, self.tables = [], [None] * len(self.cameras)
        for c, (cam, ball) in enumerate(zip(self.cameras, balls, strict=True)):
            if ball is None:
                views.append(None)
                continue
            # A part that moves over the table hides a strip of it and bares another, and a camera that
            # stands still has no second side to look from. So each camera first drops what it stands
            # on from its own picture: a joint is then measured on the robot alone.
            one = _One(motors, cam.look, ball)
            grain = _grain(one.see(), one.see())
            under = _under(whole[c], ball, 2 * grain) if np.isfinite(grain) else None
            if under is not None:
                one.table, self.tables[c] = (*under, 3 * grain), under
            views.append(_Eyes(_Counted(one)))
        first = self.used.index(True)
        found, placed = [{} for _ in self.cameras], {first: 0}
        self.joints = found
        for motor in range(motors.motors):
            for c, eyes in enumerate(views):
                if eyes is not None:
                    j = _probe(eyes, motor)
                    eyes.go({})
                    if j.seen:
                        found[c][motor] = j
        placed, loose = self._settle(found, first)
        for c, use in enumerate(self.used):
            if use and c not in placed:
                self.used[c] = False
                say(f"camera {c}: too few joints in common with the others to say where it stands. Left out")
        home = [eyes.cloud if use else None for eyes, use in zip(views, self.used, strict=True)]
        grain = max(eyes.grain for eyes, use in zip(views, self.used, strict=True) if use)
        centres = np.array([apply(self.at[c], balls[c][0][None])[0] for c in placed])
        middle = centres.mean(0)
        self.ball = (middle, max(np.linalg.norm(centres[k] - middle) + balls[c][1] for k, c in enumerate(placed)))
        for c in placed:
            if c != first:
                say(f"camera {c}: stands {np.linalg.norm(self.at[c][:3, 3]):.2f} m from camera {first}, placed by {placed[c]} joints both saw")
        say(f"the robot is within {self.ball[1]:.2f} m of a point {np.linalg.norm(middle):.2f} m in front of camera {first}")
        self._slide(home, sorted(placed, key=lambda c: c != first), grain, loose, self.ball[1])
        self._level(np.vstack([apply(self.at[c], whole[c]) for c in placed]), grain, say)

    def _level(self, room, grain, say) -> None:
        """Turn the frame so that z is up, with z = 0 on what the robot stands on.

        Nothing says which way is up but the room. Round the robot, further
        out than it ever reaches, the biggest flat thing close under it is
        taken to be the table or the floor it stands on. With none in sight
        the frame stays the first camera's, and up is not known.
        """
        middle, far = self.ball
        found = _under(room, self.ball, 2 * grain)
        if found is None:
            say("no table or floor seen under the robot: which way is up is not known. take and put need to be told")
            return
        n, d = found
        x = np.array([1.0, 0.0, 0.0]) - n[0] * n  # the first camera's right, laid flat
        x /= np.linalg.norm(x)
        T = np.eye(4)
        T[:3, :3] = np.array([x, np.cross(n, x), n])
        T[:3, 3] = -T[:3, :3] @ (middle - (n @ middle + d) * n)  # the point under the middle of the robot is where everything is counted from
        self.at = [T @ at for at in self.at]
        self.ball = (apply(T, middle[None])[0], far)
        self.floor = 3 * grain
        say(f"up is away from the flat surface the robot stands on, which the first camera looks down on by {np.degrees(np.arcsin(min(1.0, abs(n[2])))):.0f} degrees")

    def _settle(self, found, first):
        """Place every camera that can be placed from one that already is.

        Returns how many joints each was placed by, and for the cameras
        whose joints left them free to slide along one line, that line.
        """
        placed, frames, loose = {first: 0}, {first: np.eye(4)}, {}
        while True:
            best = None
            for c, joints in enumerate(found):
                if c in placed or not self.used[c]:
                    continue
                for r in placed:
                    got = _from_joints(found[r], joints, (self.tables[r], self.tables[c]) if self.tables else None)
                    if got and (best is None or (got[2] is None, got[1]) > (best[3] is None, best[2])):
                        best = (c, frames[r] @ got[0], got[1], None if got[2] is None else frames[r][:3, :3] @ got[2])
            if best is None:
                break
            c, frames[c], placed[c], along = best
            if along is not None:
                loose[c] = along
        for c, T in frames.items():
            self.at[c] = T
        return placed, loose

    def _slide(self, home, order, grain, loose, size) -> None:
        """A camera whose joints all turn about lines that run the same way is not held along them.

        What the cameras all see of the robot standing still has to say where
        it is on that line: its picture is slid along it, and no other way,
        onto what the rest see. Pictures from different sides do not lie on
        each other well enough to be trusted with more than that.
        """
        for c in order[1:]:
            if c not in loose:
                continue
            there = np.vstack([apply(self.at[o], home[o]) for o in order if o != c])
            mine, T = apply(self.at[c], home[c]), np.eye(4)
            for reach in (0.1 * size, 6 * grain, 3 * grain):
                T, miss = align(mine, there, cKDTree(there), T, reach, only_shift=True)
                T[:3, 3] = loose[c] * (loose[c] @ T[:3, 3])
            if np.isfinite(miss) and np.linalg.norm(T[:3, 3]) < 0.2 * size:
                self.at[c] = T @ self.at[c]  # one that wants to move it far has matched the wrong surfaces: leave it


class Joined:
    """A body out of two halves: something with motors, read() and command(), and something with see()."""

    def __init__(self, motors, eyes):
        self._motors, self.see = motors, eyes.see
        self.read, self.command = motors.read, motors.command
        self.still, self.slack = getattr(eyes, "still", False), getattr(motors, "slack", 0)

    @property
    def motors(self) -> int:
        return self._motors.motors


class _One:
    """The robot's motors with one camera to look through, and only the part of its picture the robot is in."""

    def __init__(self, motors, look, ball):
        self._motors, self._look, self._ball = motors, look, ball
        self.read, self.command, self.slack = motors.read, motors.command, getattr(motors, "slack", 0)
        self.table = None  # what the robot stands on, as this camera has it: a normal towards the robot, d, and how thick

    @property
    def motors(self) -> int:
        return self._motors.motors

    def see(self, centre=None, radius=None) -> np.ndarray:
        out = self._look()
        for middle, far in (self._ball, (centre, radius)):
            if middle is not None:
                out = out[np.linalg.norm(out - middle, axis=1) <= far]
        if self.table is not None:
            n, d, thick = self.table
            out = out[out @ n + d > thick]
        return out


def _stir(motors, looks) -> list:
    """Where the robot is in each camera's picture: a ball round everything that goes when a motor does.

    Every motor is run to one end and the other and brought back. A point
    counts if the camera sees further along that line afterwards than
    before: then something was there and left. The other way round counts
    for the look after. Something that only got hidden, or came into view
    behind what moved away, is the room.
    """
    home = np.asarray(motors.read(), float)
    still = [look() for look in looks]
    loose = [_scatter(a, look()) for a, look in zip(still, looks, strict=True)]
    mine = [[] for _ in looks]
    for motor in range(motors.motors):
        for sign in (1, -1):
            want = home.copy()
            want[motor] += sign * 1e7
            motors.command(want)
            for c, look in enumerate(looks):
                now = look()
                mine[c] += [_left(still[c], now, loose[c]), _left(now, still[c], loose[c])]
            motors.command(home)
    balls = []
    for pts in mine:
        pts = np.vstack(pts)
        if len(pts) < 200:
            balls.append(None)
            continue
        lo, hi = np.percentile(pts, [0.5, 99.5], axis=0)
        middle = (lo + hi) / 2
        balls.append((middle, 1.5 * float(np.percentile(np.linalg.norm(pts - middle, axis=1), 99.5))))  # room for poses it was not in
    return balls


def _under(room, ball, thick):
    """The flat thing a robot stands on, in whatever frame the points and the ball round the robot are in.

    Round the robot, further out than it ever reaches, the biggest flat thing
    that passes close by it. Given as a unit normal n on the robot's side and
    d, with n.p + d = 0 on it. None if there is none in sight.
    """
    middle, far = ball
    out = np.linalg.norm(room - middle, axis=1)
    ring = room[(out > far) & (out < 3 * far)]
    for _ in range(3):
        found = _flat(ring, thick) if len(ring) > 500 else None
        if found is None:
            return None
        n, d = found
        if abs(n @ middle + d) <= far:
            return (-n, -d) if n @ middle + d < 0 else (n, d)  # up is the side the robot is on
        ring = ring[np.abs(ring @ n + d) > 2 * thick]  # a wall behind it, or the floor far under its table: look past that
    return None


def _flat(points, thick, tries=300):
    """The plane most of some points lie on, as a unit normal n and d with n.p + d = 0. None if under a fifth of them do."""
    rng, best = np.random.default_rng(0), None
    few = points[rng.choice(len(points), min(len(points), 5000), replace=False)]
    for _ in range(tries):
        a, b, c = few[rng.choice(len(few), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        on = np.abs(few @ n - a @ n) < thick
        if best is None or on.sum() > best.sum():
            best = on
    if best is None or best.mean() < 1 / 5:
        return None
    middle = few[best].mean(0)
    n = np.linalg.svd(few[best] - middle)[2][2]
    return n, -float(n @ middle)


def _scatter(a, b) -> float:
    """How far apart two looks at the same still scene come out, as a share of the distance squared: a depth camera's error grows that way."""
    if min(len(a), len(b)) < 50:
        return np.inf
    return float(np.percentile(cKDTree(b).query(a)[0] / (a * a).sum(1), 99))


def _left(before, after, loose) -> np.ndarray:
    """Points of one look that are gone in another with nothing come in front of them."""
    if min(len(before), len(after)) < 50:
        return np.zeros((0, 3))
    far = np.linalg.norm(before, axis=1)
    gone = cKDTree(after).query(before)[0] > 4 * loose * far**2
    if not gone.any():
        return before[gone]
    # along the same line of sight, how far the other look sees
    ray = after / np.linalg.norm(after, axis=1, keepdims=True)
    tree = cKDTree(ray)
    pitch = float(np.median(tree.query(ray[:: max(1, len(ray) // 2000)], k=2)[0][:, 1]))
    apart, k = tree.query(before[gone] / far[gone, None], distance_upper_bound=3 * pitch)
    behind = np.full(gone.sum(), np.inf)  # no answer along that line at all: nothing there now
    behind[np.isfinite(apart)] = np.linalg.norm(after[k[np.isfinite(apart)]], axis=1)
    return before[gone][behind > far[gone] + 4 * loose * far[gone] ** 2]


def _from_joints(ours: dict, theirs: dict, tables=None):
    """Where another camera's frame is in ours, from the joints both measured. None if they do not say.

    Each joint gives a direction that is the same for both, and a hinge
    gives a line. A camera that saw little of a part can have its joint
    well out, so no single joint is believed. Every pair of joints that
    point different ways says how the frames are turned, and the answer
    most of the other joints agree with is kept. The hinge lines then say
    where the frame is, each counting for less the further it lies from
    where the rest put it and the worse its direction agreed. What the
    robot stands on, if both cameras made it out, is one
    more direction. It is not used for where the frame is: a camera that
    reads depth a little long has the table and the robot on it out by
    different amounts. Returns the frame, how many joints agreed on how it
    is turned, and the line the frame is free to slide along if the joints
    left it one.
    """
    both = [m for m in ours if m in theirs and ours[m].kind == theirs[m].kind and abs(abs(ours[m].per_tick / theirs[m].per_tick) - 1) < 0.15]
    # the way a joint goes when its motor's ticks go up, whichever way round each camera wrote it down
    a = np.array([ours[m].axis * np.sign(ours[m].per_tick) for m in both]).reshape(-1, 3)
    b = np.array([theirs[m].axis * np.sign(theirs[m].per_tick) for m in both]).reshape(-1, 3)
    out_by = lambda R: np.degrees(np.arccos(np.clip((a * (b @ R.T)).sum(1), -1, 1)))
    best = None
    for i in range(len(both)):
        for k in range(i + 1, len(both)):
            if abs(a[i] @ a[k]) > 0.94 or abs(b[i] @ b[k]) > 0.94:  # 20 degrees apart at least
                continue
            off = out_by(_turned(a[[i, k]], b[[i, k]]))
            fits = off < 3
            if fits.sum() >= 2 and (best is None or (fits.sum(), -off[fits].mean()) > (best[0].sum(), -best[1])):
                best = fits, off[fits].mean()
    if best is None:
        return None  # every joint they share points the same way
    fits = best[0]
    R = _turned(a[fits], b[fits])
    table = None
    if tables and tables[0] is not None and tables[1] is not None:
        table = tables[0][0], tables[1][0]
        if table[0] @ R @ table[1] < 0.9994:  # 2 degrees: not the same flat thing
            table = None
    # The joints that agreed do not agree equally well. Each counts for less the further it is out
    # against how far out most of them are, and the table, seen whole, for as much as all of them.
    for _ in range(4):
        off = out_by(R)[fits]
        weight = 1 / (1 + (off / max(np.median(off), 0.05)) ** 2)
        ways = (a[fits] * weight[:, None], b[fits])
        if table is not None:
            ways = (np.vstack([ways[0], weight.sum() * table[0]]), np.vstack([ways[1], table[1]]))
        R = _turned(*ways)
    hinges = [k for k in np.flatnonzero(fits) if ours[both[k]].kind == "hinge"]
    if not hinges:
        return None  # sliders alone do not say where anything is
    flat = {k: np.eye(3) - np.outer(a[k], a[k]) for k in hinges}
    gaps = {k: flat[k] @ (ours[both[k]].point - R @ theirs[both[k]].point) for k in hinges}

    def where(counts):
        A, y = sum(w * flat[k] for k, w in counts.items()), sum(w * gaps[k] for k, w in counts.items())
        return np.linalg.lstsq(A, y, rcond=1e-3)[0]

    out = lambda t: np.array([np.linalg.norm(flat[k] @ t - gaps[k]) for k in hinges])
    free = np.linalg.eigh(sum(flat.values()))
    # A joint a camera saw badly has its line out as well as its direction, so a line is believed
    # as far as its direction was. Along the way most of a robot's hinges run, only one or two
    # others may say where the frame is, and that is all there is to choose between them by.
    sure = dict(zip(np.flatnonzero(fits), weight, strict=True))
    fine = 0.002 * max(np.linalg.norm(ours[m].point) for m in both)  # lines this close cannot be told apart: 2 mm at a metre
    cost = lambda at: sum(sure[k] * np.log1p((o / fine) ** 2) for k, o in zip(hinges, out(at), strict=True))
    pairs = [(i, k) for at, i in enumerate(hinges) for k in hinges[at + 1 :] if abs(a[i] @ a[k]) < 0.94]
    t = min([where({k: sure[k] for k in hinges})] + [where(dict.fromkeys(pair, 1.0)) for pair in pairs], key=cost)
    for _ in range(6):
        off = out(t)
        t = where({k: sure[k] / (1 + (o / max(np.median(off), fine)) ** 2) for k, o in zip(hinges, off, strict=True)})
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T, int(fits.sum()), free[1][:, 0] if free[0][0] < 0.1 else None


def _turned(a, b) -> np.ndarray:
    """The rotation that takes directions b onto directions a as nearly as one rotation can."""
    u, _, vt = np.linalg.svd(a.T @ b)
    return u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt


# The cameras themselves. Each is a few lines around the maker's own library, which is only needed
# for the camera that is plugged in. None of these has been run on a camera yet: see the README.


def points(depth, fx, fy, cx, cy, nearest=0.05, farthest=8.0) -> np.ndarray:
    """A depth picture in metres, as points in the camera's own frame: x to the right, y down, z ahead."""
    depth = np.asarray(depth, float)
    v, u = np.nonzero((depth > nearest) & (depth < farthest))
    z = depth[v, u]
    return np.c_[(u - cx) * z / fx, (v - cy) * z / fy, z]


def steady(pictures) -> np.ndarray:
    """One depth picture out of several taken while nothing moved: for every pixel the middle of what it read.

    A pixel that read nothing in most of them reads nothing.
    """
    stack = np.asarray(pictures, float)
    stack[stack <= 0] = np.nan
    seen = np.isfinite(stack).sum(0)
    middle = np.take_along_axis(np.sort(stack, 0), np.clip((seen - 1) // 2, 0, None)[None], 0)[0]  # nothing sorts last
    return np.where(seen > len(stack) // 2, middle, 0.0)


class RealSense:
    """An Intel RealSense depth camera, through pyrealsense2."""

    def __init__(self, serial=None, frames=8, size=(640, 480)):
        import pyrealsense2 as rs

        self._pipe, config, self.frames = rs.pipeline(), rs.config(), frames
        if serial:
            config.enable_device(serial)
        config.enable_stream(rs.stream.depth, size[0], size[1], rs.format.z16, 30)
        profile = self._pipe.start(config)
        self._unit = profile.get_device().first_depth_sensor().get_depth_scale()
        k = rs.video_stream_profile(profile.get_stream(rs.stream.depth)).get_intrinsics()
        self._lens = (k.fx, k.fy, k.ppx, k.ppy)

    @staticmethod
    def found() -> list:
        import pyrealsense2 as rs

        return [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]

    def look(self) -> np.ndarray:
        shots = [np.asanyarray(self._pipe.wait_for_frames().get_depth_frame().get_data()) for _ in range(self.frames)]
        return points(steady(shots) * self._unit, *self._lens)

    def close(self) -> None:
        self._pipe.stop()


class Oak:
    """A Luxonis OAK stereo camera, through depthai 3. The depth picture is in millimetres."""

    def __init__(self, device=None, frames=8):
        import depthai as dai

        self.frames = frames
        info = next((i for i in dai.Device.getAllAvailableDevices() if i.deviceId == device), None) if device else None
        self._device = dai.Device(info) if info else dai.Device()
        self._pipe = dai.Pipeline(self._device)
        left = self._pipe.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
        right = self._pipe.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
        stereo = self._pipe.create(dai.node.StereoDepth)
        left.requestFullResolutionOutput().link(stereo.left)
        right.requestFullResolutionOutput().link(stereo.right)
        stereo.setRectification(True)
        stereo.setLeftRightCheck(True)
        self._queue = stereo.depth.createOutputQueue()
        self._pipe.start()
        self._lens = None

    @staticmethod
    def found() -> list:
        import depthai as dai

        return [i.deviceId for i in dai.Device.getAllAvailableDevices()]

    def look(self) -> np.ndarray:
        import depthai as dai

        shots = [self._queue.get().getFrame() for _ in range(self.frames)]
        if self._lens is None:
            # which of its two cameras the depth picture is laid over is left to the camera. The two lenses
            # are all but the same, so with the other one's numbers the points come out a hair askew, the
            # same way in every look
            high, wide = shots[0].shape
            k = np.array(self._device.readCalibration().getCameraIntrinsics(dai.CameraBoardSocket.CAM_C, wide, high))
            self._lens = (k[0, 0], k[1, 1], k[0, 2], k[1, 2])
        return points(steady(shots) * 1e-3, *self._lens)

    def close(self) -> None:
        self._pipe.stop()
        self._device.close()


class Record3D:
    """An iPhone or iPad with a LiDAR, through the Record3D app set to stream over USB.

    Its depth picture is small, 256 by 192, and is taken to be in metres.
    """

    def __init__(self, device=None, frames=8):
        import threading

        from record3d import Record3DStream

        phones = [d for d in Record3DStream.get_connected_devices() if device in (None, d.udid)]
        if not phones:
            raise RuntimeError("no phone is streaming. Open Record3D on it, choose USB streaming, and press record")
        self.frames, self._new, self._stream = frames, threading.Event(), Record3DStream()
        self._stream.on_new_frame = self._new.set
        self._stream.connect(phones[0])

    @staticmethod
    def found() -> list:
        from record3d import Record3DStream

        return [d.udid for d in Record3DStream.get_connected_devices()]

    def look(self) -> np.ndarray:
        shots = []
        while len(shots) < self.frames + 1:
            self._new.clear()
            if not self._new.wait(5):
                raise RuntimeError("the phone has stopped sending pictures")
            shots.append(np.array(self._stream.get_depth_frame(), float))
        depth, k = steady(shots[1:]), self._stream.get_intrinsic_mat()  # the first may be from before the robot stopped
        small = depth.shape[1] / self._stream.get_rgb_frame().shape[1]  # the lens numbers are for the colour picture, which is bigger
        return points(depth, k.fx * small, k.fy * small, k.tx * small, k.ty * small)

    def close(self) -> None:
        self._stream.disconnect()


class Topic:
    """A depth camera somebody else already drives: a ROS 2 topic of sensor_msgs/PointCloud2."""

    def __init__(self, topic, frames=4, nearest=0.05, farthest=8.0):
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2

        if not rclpy.ok():
            rclpy.init()
        self.frames, self._near, self._far, self._got = frames, nearest, farthest, []
        self._node = rclpy.create_node("lamportos_eye_" + "".join(c if c.isalnum() else "_" for c in topic))
        self._node.create_subscription(PointCloud2, topic, self._got.append, qos_profile_sensor_data)

    def look(self) -> np.ndarray:
        import rclpy
        from sensor_msgs_py import point_cloud2

        self._got.clear()  # what came in while the robot was still moving is no use
        while len(self._got) < self.frames + 1:
            rclpy.spin_once(self._node, timeout_sec=1.0)
        out = []
        for msg in self._got[1:]:  # the first may have been on its way already
            p = point_cloud2.read_points(msg, field_names=["x", "y", "z"], skip_nans=True)
            p = np.c_[p["x"], p["y"], p["z"]].astype(float)
            far = np.linalg.norm(p, axis=1)
            out.append(p[(far > self._near) & (far < self._far)])
        return np.vstack(out)

    def close(self) -> None:
        self._node.destroy_node()


def find() -> list:
    """Every depth camera that is plugged in and that one of the libraries on this computer can open: (kind, name)."""
    out = []
    for kind in (RealSense, Oak, Record3D):
        try:
            out += [(kind, name) for name in kind.found()]
        except ImportError:
            pass  # that maker's library is not here, so neither is a camera it could open
    return out
