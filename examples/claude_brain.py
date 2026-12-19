"""Claude drives a robot it has never seen.

    pip install anthropic
    export ANTHROPIC_API_KEY=...
    python examples/claude_brain.py robot.npz sim:robot.xml "what are you? move your hand ten centimetres up"

robot.npz is what `lamportos learn` wrote. The model is told nothing about
the robot. It gets the tools in lamportos.brain and finds out by calling
describe, like any other brain would.

For Claude's own apps there is nothing to write at all:

    claude mcp add robot -- lamportos mcp robot.npz sim:robot.xml
"""
import json
import sys

import anthropic

from lamportos import Robot, call, tools
from lamportos.__main__ import connect
from lamportos.model import Model

SYSTEM = (
    "You are the brain of a robot. You do not know what kind of robot it is: call describe first. "
    "Lengths are metres in the frame of its cameras, z is up. A tool that could not do what you asked says so in its result. "
    "Look before you move towards a thing, and say plainly what happened when you are done."
)


def run(robot: Robot, task: str, model="claude-opus-5-5", turns=40, say=print) -> str:
    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": task}]
    for _ in range(turns):
        reply = client.messages.create(
            model=model,
            max_tokens=4096,
            system=SYSTEM,
            tools=tools("anthropic"),
            thinking={"type": "adaptive"},
            messages=messages,
        )
        messages.append({"role": "assistant", "content": reply.content})
        if reply.stop_reason != "tool_use":
            return "".join(block.text for block in reply.content if block.type == "text")
        results = []
        for block in reply.content:
            if block.type != "tool_use":
                continue
            got = call(robot, block.name, block.input)
            say(f"{block.name}({json.dumps(block.input)}) -> {json.dumps(got)[:200]}")
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(got), "is_error": "error" in got})
        messages.append({"role": "user", "content": results})
    return "ran out of turns"


if __name__ == "__main__":
    robot = Robot(connect(sys.argv[2]), Model.load(sys.argv[1]))
    print(run(robot, " ".join(sys.argv[3:])))
