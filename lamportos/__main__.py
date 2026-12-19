"""lamportos on the command line.

    lamportos find                           what is plugged into this computer, and which robots answer on its network
    lamportos check  BODY                    is this body ready to be learned?
    lamportos learn  BODY -o robot.npz       find out what it is, from nothing
    lamportos show   robot.npz               what was found
    lamportos export robot.npz folder/       the same as a URDF, for the tools that take one
    lamportos serve  robot.npz BODY          drive it over HTTP
    lamportos mcp    robot.npz BODY          drive it from a language model's app

BODY is where the robot is. `auto` is whatever is plugged in: every servo bus
and every depth camera that answers, see lamportos/plugged.py. `sim:robot.xml`
is a MuJoCo model standing in for a robot, `sim:robot.xml,stereo` the same
seen through a stereo depth camera. `my_robot:connect` is yours: a module and
a function in it that returns something with motors, read(), command() and
see(). See lamportos/body.py.
"""
import argparse
import importlib
import sys
import time

from .body import Body, check
from .model import Model
from .robot import Robot


def connect(where: str) -> Body:
    kind, _, rest = where.partition(":")
    if kind == "auto":
        from .plugged import connect as plugged

        try:
            return plugged(rest or "cameras.npz", say=lambda line: print(line, file=sys.stderr))  # not on the line a model's app listens to
        except (ImportError, RuntimeError) as why:
            raise SystemExit(str(why)) from None
    if kind == "sim":
        from .sim import CAMERAS, SimBody

        path, _, camera = rest.partition(",")
        return SimBody(path, camera=CAMERAS[camera] if camera else None)
    sys.path.insert(0, "")
    made = getattr(importlib.import_module(kind), rest or "connect")
    return made() if callable(made) else made


def show(robot: Robot) -> str:
    d = robot.describe()
    lines = [f"{len(d['joints'])} joints, {len(robot.limbs)} limbs, about {d['size']:.2f} m across"]
    if d["unknown_motors"]:
        lines.append(f"motors it could make nothing of: {d['unknown_motors']}")
    for j in d["joints"]:
        on = "the base" if j["rides_on"] is None else f"joint {j['rides_on']}"
        with_ = f", goes with joint {j['moves_with']}: one motor moves both" if "moves_with" in j else ""
        lines.append(f"  joint {j['id']:2d}  {j['kind']:6s} on {on:9s} {j['lowest']:+.3f} to {j['highest']:+.3f} {j['unit']}{with_}")
    for x in d["limbs"]:
        what = f"  {x['name']}: {len(x['joints'])} joints, end at {x['at']}"
        if "hand" in x:
            what += f", a hand that opens to {x['hand']['opens_to'] * 1e3:.0f} mm"
        lines.append(what)
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="lamportos", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("find")
    sub.add_parser("check").add_argument("body")
    p = sub.add_parser("learn")
    p.add_argument("body")
    p.add_argument("-o", "--out", default="robot.npz")
    sub.add_parser("show").add_argument("robot")
    p = sub.add_parser("export")
    p.add_argument("robot")
    p.add_argument("folder")
    for name in ("serve", "mcp"):
        p = sub.add_parser(name)
        p.add_argument("robot")
        p.add_argument("body")
        if name == "serve":
            p.add_argument("--port", type=int, default=8765)
            p.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)

    if a.what == "find":
        from . import cameras, plugged, servos

        try:
            buses = servos.find()
        except ImportError as missing:
            buses = []
            print(missing)
        eyes, robots = cameras.find(), plugged.behind()
        for port, kind, baud, ids in buses:
            print(f"{len(ids)} {kind} servos on {port} at {baud} baud, numbered {ids}")
        for url, ids, felt in robots:
            print(f"{len(ids)} servos behind a controller at {url}, numbered {ids}" + ("" if felt else ". It only says where they were sent, not where they are"))
            print("    a controller has no torque to turn down, so auto leaves these alone: put that address and the servos of one limb in examples/behind_ros.py")
        for kind, name in eyes:
            print(f"a {kind.__name__} camera, {name}")
        if not buses and not robots:
            print("no servo answered on any USB serial port, and no controller on this network")
        if not eyes:
            print("no depth camera that a library on this computer can open")
        return int(not ((buses or robots) and eyes))
    if a.what == "check":
        bad = 0
        for ok, line in check(connect(a.body)):
            print(("ok    " if ok else "WRONG ") + line)
            bad += not ok
        return int(bad > 0)
    if a.what == "learn":
        body, start = connect(a.body), time.time()
        robot = Robot.learn(body, say=print)
        robot.save(a.out)
        print(show(robot))
        print(f"worked out in {(time.time() - start) / 60:.1f} minutes of this computer's time, kept in {a.out}")
        return 0
    if a.what == "show":
        print(show(Robot(None, Model.load(a.robot))))
        return 0
    if a.what == "export":
        from .export import export

        print(export(Model.load(a.robot), a.folder))
        return 0
    robot = Robot(connect(a.body), Model.load(a.robot))
    if a.what == "serve":
        from .serve import http

        print(f"http://{a.host}:{a.port}  GET / and /tools, POST /call", file=sys.stderr)
        http(robot, a.port, a.host).serve_forever()
    else:
        from .serve import mcp

        mcp(robot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
