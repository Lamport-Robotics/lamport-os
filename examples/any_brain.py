"""The loop every tool-calling brain runs, with the brain left out.

    python examples/any_brain.py robot.npz sim:robot.xml

think() is the only part that changes from one model to the next: it is
handed what was said so far and the tools, and answers with tool calls or
with words. Here it is a few lines of plain code, so this runs with no key
and no network. Put a model behind it and nothing else moves: see
claude_brain.py, or serve the robot with `lamportos serve` or `lamportos mcp`
and write no loop at all.
"""
import json
import sys

from lamportos import Robot, call, tools
from lamportos.__main__ import connect
from lamportos.model import Model


def run(robot: Robot, think, task: str, turns=20, say=print) -> str:
    said = [{"role": "user", "content": task}]
    for _ in range(turns):
        calls, words = think(said, tools("openai"))
        if not calls:
            return words
        for name, args in calls:
            got = call(robot, name, args)
            say(f"{name}({json.dumps(args)}) -> {json.dumps(got)[:160]}")
            said.append({"role": "tool", "name": name, "content": got})
    return "ran out of turns"


def by_rote(said, tools):
    """Stands in for a model: finds out what the robot is, then lifts every hand five centimetres and puts it back."""
    done = [m for m in said if m["role"] == "tool"]
    if not done:
        return [("describe", {})], ""
    hands = [x["name"] for x in done[0]["content"]["limbs"] if "hand" in x]
    moves = [("nudge", {"limb": h, "by": [0, 0, z]}) for h in hands for z in (0.05, -0.05)]
    if len(done) <= len(moves):
        return [moves[len(done) - 1]], ""
    ok = sum(bool(m["content"].get("got_there")) for m in done[1:])
    return [], f"{len(done[0]['content']['joints'])} joints, {len(hands)} hands; {ok} of {len(moves)} moves got where they were sent"


if __name__ == "__main__":
    robot = Robot(connect(sys.argv[2]), Model.load(sys.argv[1]))
    print(run(robot, by_rote, "find out what you are and show that your hands move"))
