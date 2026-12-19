"""Two ways for a brain that has never seen this robot to drive it.

A language model gets tools: it asks what the body is, looks, and says where
a limb should go. A policy that steers a hand step by step gets Steer: seven
numbers in, seven numbers out, the same for every robot.

Neither is told a joint name, a link length or a gear ratio. There are none
to tell. What comes back from describe() is what the robot found out itself.
"""
import json
import math

import numpy as np

from .geometry import turn as spin
from .model import _rotvec
from .robot import Robot

REACH, TURN = 0.1, 0.5  # the most one nudge may move a limb's end, in metres, and turn it, in radians
_LIMB = {"type": "string", "description": "A limb's name, as describe() lists them."}
_XYZ = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}

TOOLS = [
    dict(
        name="describe",
        description="What this robot is: its joints and where each is now, counted from the pose it was switched on in, its limbs, where each limb's end is and the two corners of roughly the box that end can move in (gets_from, gets_to), and which limbs end in a hand that closes. unknown_motors are motors it saw move nothing: they are left alone. Call this first. Lengths are metres, in the frame of the cameras.",
        schema={},
    ),
    dict(
        name="look",
        description="What the cameras see that is not the robot: one entry per thing, what stands free first and the biggest first, with its centre, its size, the middle of its top (z is up) and how wide it is there. Things that touch are seen as one: with top_flat false, something narrower stands on it, top is the top of that and top_tall how far it stands up. fits names the hands that open wide enough to take it by that top, and points is how many camera points it is made of. With touches_robot true there is no gap between it and the robot: it is in a hand, or it is a side of the robot the cameras had not seen before.",
        schema={},
    ),
    dict(
        name="where",
        description="Where a limb's end is now. For a hand, also which way it points, which way its fingers close, how far shut it is (0 open, 1 shut) and whether it is holding something.",
        schema={"limb": _LIMB},
        required=["limb"],
    ),
    dict(
        name="reach",
        description="Bring a limb's end to a place. It finds a way around what the cameras see, then looks and corrects itself. Says whether it arrived and how far off it saw itself end up.",
        schema={
            "limb": _LIMB,
            "to": {**_XYZ, "description": "Where to, in metres."},
            "point_along": {**_XYZ, "description": "For a hand: the direction it should point in. [0, 0, -1] is straight down."},
            "close_along": {**_XYZ, "description": "For a hand: the direction its fingers should close along."},
        },
        required=["limb", "to"],
    ),
    dict(
        name="nudge",
        description="A small straight move of a limb's end from where it is, ten centimetres at most. Nothing is looked at or planned: it stops where something stops it and says whether it got there.",
        schema={
            "limb": _LIMB,
            "by": {**_XYZ, "description": "How far, in metres."},
            "rot": {**_XYZ, "description": "A small turn as a rotation vector, in radians."},
        },
        required=["limb", "by"],
    ),
    dict(
        name="close",
        description="Shut a hand, or open it. The fingers stop on whatever is between them; stopped_early then says it has hold of something.",
        schema={"limb": _LIMB, "shut": {"type": "number", "description": "0 is open, 1 is shut."}},
        required=["limb"],
    ),
    dict(
        name="take",
        description="Pick something up with a hand: goes over it, comes straight down, shuts and lifts. Give the middle of the thing's top and how wide it is there, as look() reports them.",
        schema={"limb": _LIMB, "at": {**_XYZ, "description": "The middle of the thing's top."}, "wide": {"type": "number", "description": "How wide the thing is at the top, in metres."}},
        required=["limb", "at"],
    ),
    dict(
        name="put",
        description="Set down what a hand holds: goes over the place, comes down until the thing touches, opens and lifts.",
        schema={"limb": _LIMB, "at": {**_XYZ, "description": "Where to set it down: the top of what it should stand on, as look reports it."}},
        required=["limb", "at"],
    ),
    dict(
        name="move",
        description="Send joints to values, in radians or metres counted from the start pose. For when you want a pose rather than a place.",
        schema={"joints": {"type": "object", "description": "Joint id to value, for the joints to move.", "additionalProperties": {"type": "number"}}},
        required=["joints"],
    ),
    dict(name="home", description="Go back to the pose the robot was switched on in, every joint, fingers too.", schema={}),
]


def tools(kind="anthropic") -> list:
    """The tools in the shape a model's API wants them: "anthropic", "openai" or "mcp"."""
    out = []
    for t in TOOLS:
        schema = {"type": "object", "properties": t["schema"], "required": t.get("required", [])}
        if kind == "openai":
            out.append({"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": schema}})
        else:
            out.append({"name": t["name"], "description": t["description"], "inputSchema" if kind == "mcp" else "input_schema": schema})
    return out


def _wrong(tool: dict, a: dict, robot: Robot):
    """What is wrong with what a brain sent, in words it can act on. None if nothing is."""
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    for need in tool.get("required", []):
        if a.get(need) is None:
            return f'{tool["name"]} needs "{need}"'
    for key, value in a.items():
        kind = tool["schema"].get(key, {}).get("type")
        if value is None or kind is None:
            continue
        if kind == "array" and not (isinstance(value, (list, tuple)) and len(value) == 3 and all(number(v) for v in value)):
            return f'"{key}" has to be three numbers'
        if kind == "number" and not number(value):
            return f'"{key}" has to be a number'
        if kind == "string" and not isinstance(value, str):
            return f'"{key}" has to be a limb\'s name. They are: {[x.name for x in robot.limbs]}'
        if kind == "object":
            if not (isinstance(value, dict) and all(number(v) for v in value.values())):
                return f'"{key}" has to be joint ids with a number for each, like {{"3": 0.2}}'
            known = {str(int(j)) for j in np.flatnonzero(robot.model.known)}
            if set(map(str, value)) - known:
                return f"no joint {sorted(set(map(str, value)) - known)}. describe() lists the joints"
    return None


def call(robot: Robot, name: str, args: dict | None = None) -> dict:
    """Do what a tool call asks. What comes back is plain numbers and words; a mistake comes back as {"error": ...}."""
    a = args if isinstance(args, dict) else {}
    tool = next((t for t in TOOLS if t["name"] == name), None)
    if tool is None:
        return {"error": f"no tool called {name!r}. They are: {[t['name'] for t in TOOLS]}"}
    wrong = _wrong(tool, a, robot)
    if wrong:
        return {"error": wrong}
    try:
        if name == "describe":
            return robot.describe()
        if name == "look":
            return {"things": robot.look()}
        if name == "home":
            return {"got_there": robot.home()}
        if name == "move":
            return {"got_there": robot.move({int(k): float(v) for k, v in a["joints"].items()})}
        limb = robot.limb(a["limb"])
        if name == "where":
            at, R = robot.where(limb)
            out = {"at": _plain(at)}
            if limb.hand:
                out.update(points_along=_plain(R @ limb.hand.along), closes_along=_plain(R @ limb.hand.across), shut=round(robot.grip(limb), 3), holding=limb.name in robot.holding)
            return out
        if name == "reach":
            got = robot.reach(limb, a["to"], point_along=a.get("point_along"), close_along=a.get("close_along"))
            out = {"arrived": bool(got.arrived), "ways_blocked": int(got.blocked), "things_seen_in_the_way": bool(got.things)}
            if got.seen:
                out["off_by"] = round(got.seen[-1], 5)
            if not got.arrived:
                out["why"] = "no way there was found that keeps clear of the things around and of the robot itself. A place in or right on a thing cannot be reached: aim above it, or use take and put, which come straight down"
            return out
        if name == "nudge":
            if np.linalg.norm(a["by"]) > REACH or np.linalg.norm(a.get("rot") or 0) > TURN:
                return {"error": f"nudge is for small moves: {REACH} m and {TURN} rad at most. Use reach to go further"}
            return {"got_there": robot.nudge(limb, a["by"], rot=a.get("rot"))}
        if limb.hand is None:
            return {"error": f"{limb.name} has no hand. describe() lists the limbs that have one."}
        if name == "close":
            had = limb.name in robot.holding
            got = robot.close(limb, float(a.get("shut", 1.0)))
            return dict(got, let_go=True) if had and limb.name not in robot.holding else got
        if name == "take":
            wide = float(a.get("wide", 0.0))
            if limb.name in robot.holding:  # taking opens the hand first, and that would drop what is in it
                return {"has_hold_of_something": True, "why": f"{limb.name} already holds something and has not moved. put sets it down, close with shut 0 lets it go"}
            if wide > 1.25 * limb.hand.width:  # with room for what a look gets wrong: no use going there
                return {"has_hold_of_something": False, "why": f"it is {wide * 1e3:.0f} mm wide there and {limb.name} opens to {limb.hand.width * 1e3:.0f} mm. look says which hands fit a thing"}
            if robot.take(limb, a["at"], wide):
                return {"has_hold_of_something": True}
            shut = robot.grip(limb) > 0.5  # it opens before it goes over a place: shut now, it came down and closed
            why = "the hand came down there and shut on nothing. Give the top of the thing as look reports it" if shut else "no way was found to get the hand over that place"
            return {"has_hold_of_something": False, "why": why}
        if name == "put":
            if limb.name not in robot.holding:  # a brain that let go by mistake should hear of it, not watch an empty hand set nothing down
                return {"put_down": False, "why": f"{limb.name} is not holding anything: its fingers did not stop on something the last time they shut. Use take first"}
            if robot.put(limb, a["at"]):
                return {"put_down": True}
            return {"put_down": False, "why": f"no way was found to get {limb.name} over that place. It still holds the thing"}
    except StopIteration:
        return {"error": f"no limb called {a.get('limb')!r}. They are: {[x.name for x in robot.limbs]}"}
    except ValueError as e:  # said in words where it was raised
        return {"error": str(e)}
    except Exception as e:  # whatever a brain sends, the robot's side stays up and says what went wrong
        return {"error": f"{type(e).__name__}: {e}"}


def _plain(x):
    return np.round(np.asarray(x, float), 4).tolist()


class Steer:
    """A hand driven with seven numbers, the way the open robot policies drive one.

    Three for how far to move it, in metres. Three for how far to turn it, a
    rotation vector in radians. One for the hand: 0 open, 1 shut. All in the
    frame of the cameras. A policy trained on one robot's hand moves another
    robot's hand the same way, because neither set of numbers has a joint in it.
    """

    def __init__(self, robot: Robot, limb=None, most=0.05):
        self.robot = robot
        self.limb = robot.limb(limb) if limb is not None else next(x for x in robot.limbs if x.hand)
        self.most = most  # metres one action may move the hand: a wild number from a policy is cut down to this

    def see(self) -> np.ndarray:
        """Where the hand is (3), how it is turned since the start as a rotation vector (3), how far shut (1)."""
        at, R = self.robot.where(self.limb)
        return np.r_[at, _rotvec(R), self.robot.grip(self.limb)]

    def act(self, action) -> bool:
        """One step. Says whether the hand got where it was sent."""
        a = np.asarray(action, float)
        by, rot = a[:3], a[3:6]
        far = np.linalg.norm(by)
        if far > self.most:
            by = by * self.most / far
        if np.linalg.norm(rot) > TURN:
            rot = rot * TURN / np.linalg.norm(rot)
        ok = True
        if far > 1e-6 or np.linalg.norm(rot) > 1e-6:
            ok = self.robot.nudge(self.limb, by, rot=rot if np.linalg.norm(rot) > 1e-6 else None, hold=True)
        if abs(a[6] - self.robot.grip(self.limb)) > 0.02:
            self.robot.close(self.limb, float(np.clip(a[6], 0, 1)))
        return ok

    def turned(self, rotvec) -> np.ndarray:
        """The rotation matrix for a rotation vector, for whoever needs one."""
        angle = np.linalg.norm(rotvec)
        return spin(np.asarray(rotvec, float) / angle, np.zeros(3), angle)[:3, :3] if angle > 1e-12 else np.eye(3)


def text(result) -> str:
    return json.dumps(result, separators=(",", ":"))
