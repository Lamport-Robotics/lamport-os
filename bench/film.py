"""Film a learned model sending its limbs to points in space.

    python bench/film.py path/to/robot.xml model.npz out.gif [azimuth] [elevation] [reaches per limb] [seed] [things]
    python bench/film.py path/to/robot.xml model.npz out.gif carry [azimuth] [elevation] [seed] [commands a frame]

Every frame is what the cameras see at that moment. The colours are the
model's: each point takes the colour of the joint the model says carries the
surface there, so a model that had the body wrong would smear. The number is
the simulator's: how far the end of the limb really is from the target.
With things, that many loose objects are put down around each reach, one of
them on the straight way to the target. What the model cannot place on the
robot is drawn pale.
With carry it is the can going from one shelf to the other, as bench/carry.py
sets it, and the number is how far the can is from where it should end up.
Needs ffmpeg for a small file; falls back to Pillow.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, ".")
from bench.clutter import strew
from bench.reach import shown
from lamportos.model import Model
from lamportos.reach import go, reach
from lamportos.sim import SimBody

INK, PAPER, MOST = "#e9e6df", "#0b0c0e", 26000


class Film:
    def __init__(self, body, model, azim, elev, size=5.6):
        self.body, self.model, self.azim, self.elev = body, model, azim, elev
        self.dir, self.count, self.rng = Path(tempfile.mkdtemp()), 0, np.random.default_rng(0)
        known = sorted(np.flatnonzero(model.known), key=lambda j: tuple(model.point[j] + model.axis[j]))
        tones = plt.get_cmap("turbo")(np.linspace(0.08, 0.95, max(len(known), 1)))
        self.tone = np.full((len(model.known) + 1, 4), matplotlib.colors.to_rgba("#5b5f66"))  # last row: the base
        self.tone[known] = tones
        self.pick = self.rng.choice(len(model.cloud), min(len(model.cloud), 30000), replace=False)
        self.fig = plt.figure(figsize=(size, size), dpi=100, facecolor=PAPER)
        self.room(model.cloud)

    def room(self, points):
        """Set the picture up so that all of these points fit in it."""
        lo, hi = points.min(0), points.max(0)
        self.centre, self.span = (lo + hi) / 2, 1.05 * (hi - lo).max()

    def shoot(self, target=None, tip=None, repeat=1):
        body, model = self.body, self.model
        cloud = body.see()
        if len(cloud) > MOST:
            cloud = cloud[self.rng.choice(len(cloud), MOST, replace=False)]
        guess = model.shape(body.read(), self.pick)  # where the model puts its surface: only used to pick colours
        far, near = cKDTree(guess).query(cloud)
        tone = self.tone[model.link[self.pick][near]]
        tone[far > 4 * model.grain] = matplotlib.colors.to_rgba(INK, 0.55)  # not the robot, as far as the model can tell
        fig = self.fig
        fig.clf()
        ax = fig.add_subplot(projection="3d", facecolor=PAPER)
        ax.scatter(*cloud.T, s=0.9, c=tone, linewidths=0)
        if target is not None:
            ax.scatter(*target, s=520, color=INK, alpha=0.08, linewidths=0, depthshade=False)
            ax.scatter(*target, s=150, color=INK, alpha=0.20, linewidths=0, depthshade=False)
            ax.scatter(*target, s=16, color="#ffffff", linewidths=0, depthshade=False)
            ax.plot(*np.array([tip, target]).T, color=INK, lw=0.9, alpha=0.7)
            off = np.linalg.norm(tip - target) * 1e3
            fig.text(0.06, 0.06, f"{off:.2f} mm" if off < 10 else f"{off:.0f} mm", color=INK, fontsize=15, family="Helvetica Neue")
        for set_lim, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), self.centre, strict=True):
            set_lim(c - self.span / 2, c + self.span / 2)
        ax.set_box_aspect((1, 1, 1), zoom=1.7)
        ax.view_init(elev=self.elev, azim=self.azim + 0.15 * self.count)
        ax.set_axis_off()
        fig.subplots_adjust(0, 0, 1, 1)
        for _ in range(repeat):
            fig.savefig(self.dir / f"{self.count:05d}.png", facecolor=PAPER)
            self.count += 1

    def write(self, out, fps=15):
        frames = str(self.dir / "%05d.png")
        if shutil.which("ffmpeg"):
            look = "split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", frames, "-vf", look, str(out)], check=True)
            mp4 = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", str(Path(out).with_suffix(".mp4"))]
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", frames, *mp4], check=True)
        else:
            from PIL import Image

            shots = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in sorted(self.dir.glob("*.png"))]
            shots[0].save(out, save_all=True, append_images=shots[1:], duration=1000 // fps, loop=0)
        shutil.rmtree(self.dir)


def main(path, keep, out, azim=-60, elev=15, per_limb=1, seed=0, things=0):
    model = Model.load(keep)
    body = model.wire(SimBody(path, things=things))
    film, rng, home = Film(body, model, azim, elev), np.random.default_rng(seed), model.home
    moves = model.link[film.pick] >= 0  # keep the picture on what moves, not on a pedestal or a forearm
    size = float(np.linalg.norm(model.cloud.max(0) - model.cloud.min(0)))
    plans, poses = [], [model.cloud[model.link >= 0]]
    for link, point in model.tips():
        chain, now = model.motors(link), body.follow(point, turns=True)
        for _ in range(per_limb):
            target, _, pose = shown(body, model, chain, now, rng, whole=True)
            places = strew(body, model, chain, now, pose, rng, size) if things else []
            body.scatter([])
            plans.append((link, point, now, target, places))
            poses.append(model.shape(model.ways(link, point, target)[0][0], film.pick)[moves])
            poses += [np.array([p[:3]]) for p in places if p is not None]
    film.room(np.concatenate(poses))
    film.shoot(repeat=6)
    for link, point, now, target, places in plans:
        body.scatter(places)
        film.shoot(target, now()[0][0], repeat=8 if things else 5)
        steps = [0]

        def frame(what, target=target, now=now, steps=steps):
            steps[0] += what == "step"
            if what != "step" or not things or steps[0] % 6 == 0:  # a way round things is made of many small steps
                film.shoot(target, now()[0][0], repeat=1 if what == "step" else 7)

        got = reach(body, model, link, point, target, each=frame)
        film.shoot(target, now()[0][0], repeat=10)
        print(f"limb {link}: {np.linalg.norm(now()[0][0] - target) * 1e3:.2f} mm, {got.blocked} ways blocked, ran into things {body.knocks['things']} times so far, {film.count} frames")
        body.scatter([])
        back = [0]

        def home_run(_what, back=back):
            back[0] += 1
            if back[0] % 2 == 0:
                film.shoot()

        go(body, model, home, home_run)
        body.reset()
    film.shoot(repeat=6)
    film.write(out)


def carry(path, keep, out, azim=-60, elev=15, seed=0, every=3):
    """The can from one shelf to the other. Every few commands the robot is sent, one frame."""
    from bench.carry import scene
    from lamportos.brain import call
    from lamportos.robot import Robot

    model = Model.load(keep)
    hand = next(h for h in Robot(None, model).hands if h.palm >= 0)
    sc = scene(model, hand, seed, fits=model.wire(SimBody(path)).fits)
    body = SimBody(path, things=sc["things"])
    body.scatter(sc["places"])
    bot = Robot(body, model)
    film = Film(bot.body, model, azim, elev)  # the body as the model reads it: a place for every joint
    want = sc["goal"] - [0, 0, sc["tall"] / 2]
    # in the picture: the parts that carry this hand, and both shelves. On a robot with legs they are not it
    mine = np.isin(model.link, sorted(set().union(*[model.chain(f) for f in hand.fingers])))
    film.room(np.vstack([model.cloud[mine], *[np.array(p[:3])[None] for p in sc["places"]], sc["goal"][None] + [[0, 0, 0.15]]]))
    film.span *= 1.25  # the arm swings out past both shelves on its way
    send, sent = body.command, [0]

    def command(ticks):
        send(ticks)
        sent[0] += 1
        if sent[0] % every == 0:
            film.shoot(want, body.thing(2))

    film.shoot(want, body.thing(2), repeat=10)
    body.command = command
    limb = next(x["name"] for x in call(bot, "describe")["limbs"] if "hand" in x)
    seen = call(bot, "look")["things"]
    near = min(seen, key=lambda t: np.linalg.norm(np.array(t["top"]) - sc["top"]))
    took = call(bot, "take", {"limb": limb, "at": near["top"], "wide": near["top_wide"]})["has_hold_of_something"]
    if took:
        call(bot, "put", {"limb": limb, "at": sc["goal"].tolist()})
    call(bot, "home")
    body.command = send
    film.shoot(want, body.thing(2), repeat=14)
    print(f"took it {took}, the can {np.linalg.norm(body.thing(2) - want) * 1e3:.1f} mm from where it should be, {film.count} frames")
    film.write(out)


if __name__ == "__main__":
    if len(sys.argv) > 4 and sys.argv[4] == "carry":
        nums = [float(v) for v in sys.argv[5:7]]
        carry(sys.argv[1], sys.argv[2], sys.argv[3], *nums, *[int(v) for v in sys.argv[7:9]])
        sys.exit()
    nums = [float(v) for v in sys.argv[4:6]]
    more = [int(v) for v in sys.argv[6:9]]
    main(sys.argv[1], sys.argv[2], sys.argv[3], *nums, *more)
