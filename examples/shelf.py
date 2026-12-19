"""Something for a brain to do: a can on a shelf and a second shelf to put it on.

    python examples/shelf.py robot.xml robot.npz mcp                    # for a language model's app
    python examples/shelf.py robot.xml robot.npz serve 8765             # for anything that posts JSON
    python examples/shelf.py robot.xml robot.npz openai "task" [model] [url]    # the loop in openai_brain.py
    python examples/shelf.py robot.xml robot.npz claude "task"          # the loop in claude_brain.py

Run it from the top of the repo. The robot is the simulated one, as in
`lamportos mcp robot.npz sim:robot.xml`, with three things set down where its
hand can get to. The brain is told none of that. It has the same tools as
ever and has to look.

When the brain hangs up, the simulator says where the can ended up. That
line is the truth of it, whatever the brain said it did. Give out=file to
have it kept there too, after every move.
"""
import json
import signal
import sys

import numpy as np

sys.path.insert(0, ".")
from bench.carry import scene  # noqa: E402
from lamportos import Robot  # noqa: E402
from lamportos.model import Model  # noqa: E402
from lamportos.serve import http, mcp  # noqa: E402
from lamportos.sim import SimBody  # noqa: E402


def stage(xml: str, model: Model, seed=0):
    """The simulated robot with the can and the two shelves in place, and where the can should end up."""
    hand = next((h for h in Robot(None, model).hands if h.palm >= 0), None)
    if hand is None:
        raise SystemExit("this robot has no hand on an arm to pick a can up with")
    sc = scene(model, hand, seed, fits=model.wire(SimBody(xml)).fits)
    if sc is None:
        raise SystemExit("found no two places this hand can come down on from above")
    body = SimBody(xml, things=sc["things"])
    body.scatter(sc["places"])
    return body, sc


def verdict(body: SimBody, sc: dict) -> dict:
    """What the simulator says happened to the can."""
    at = body.thing(2)
    want = sc["goal"] - [0, 0, sc["tall"] / 2]
    off, up, held = float(np.linalg.norm((at - want)[:2])), float(at[2] - want[2]), 2 in body.held()
    done = bool(off < 0.02 and abs(up) < 0.01 and not held)
    return dict(done=done, off_mm=round(off * 1e3, 1), high_mm=round(up * 1e3, 1), still_held=held, knocks=dict(body.knocks))


if __name__ == "__main__":
    xml, model, how = sys.argv[1], Model.load(sys.argv[2]), sys.argv[3]
    rest = [a for a in sys.argv[4:] if "=" not in a]
    named = dict(a.split("=", 1) for a in sys.argv[4:] if "=" in a)
    body, sc = stage(xml, model, int(named.get("seed", 0)))
    robot = Robot(body, model)

    def keep():
        if "out" in named:
            with open(named["out"], "w") as f:
                json.dump(verdict(body, sc), f)

    send = body.command

    def command(ticks):
        send(ticks)
        keep()

    def stop(*_):
        raise KeyboardInterrupt

    body.command = command
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        if how == "mcp":
            mcp(robot)
        elif how in ("openai", "claude"):
            from importlib import import_module

            print(import_module(f"examples.{how}_brain").run(robot, *rest))
        else:
            port = int(rest[0]) if rest else 8765
            print(f"http://127.0.0.1:{port}  GET / and /tools, POST /call. Ctrl-C when the brain is done", file=sys.stderr)
            http(robot, port).serve_forever()
    except KeyboardInterrupt:
        pass
    got = verdict(body, sc)
    words = "the can is on the other shelf" if got["done"] else "the can is not on the other shelf"
    print(f"{words}: {got['off_mm']} mm off the middle, {got['high_mm']:+} mm high" + (", still in the hand" if got["still_held"] else ""), file=sys.stderr)
    keep()
