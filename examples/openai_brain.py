"""Any model behind an OpenAI-style chat endpoint drives a robot it has never seen.

    python examples/openai_brain.py robot.npz sim:robot.xml "what are you? lift your hand ten centimetres" [model] [url]

Ollama, llama.cpp, vLLM, LM Studio and OpenAI itself all answer on
/v1/chat/completions, so this is one POST a turn and no SDK. The url is
http://localhost:11434/v1 unless given, which is where Ollama listens.
OPENAI_API_KEY is sent along if it is set.

A model that was taught to call tools gets them the usual way. One that was
not is told about them in words and answers in JSON, which is enough.
"""
import json
import os
import sys
import urllib.error
import urllib.request

from lamportos import Robot, call, tools
from lamportos.__main__ import connect
from lamportos.model import Model

SYSTEM = (
    "You are the brain of a robot. You do not know what kind of robot it is: call describe first. "
    "Lengths are metres in the frame of its cameras, z is up. A tool that could not do what you asked says so in its result. "
    "Look before you move towards a thing. Keep using tools until the task is done or a tool has told you it cannot be, "
    "and only then say plainly what happened."
)
IN_WORDS = (
    "\n\nYou act by answering with one JSON object and nothing else. To use a tool: "
    '{"tool": "<name>", "args": {...}}. You will be sent what it gave back. When you are done: {"say": "<what happened>"}. '
    "One tool at a time. The tools:\n"
)


def ask(url, model, messages, tools=None, warmth=0.0) -> dict:
    body = {"model": model, "messages": messages, "temperature": warmth}
    if tools:
        body["tools"] = tools
    else:
        body["response_format"] = {"type": "json_object"}
    head = {"Content-Type": "application/json"}
    if os.environ.get("OPENAI_API_KEY"):
        head["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
    with urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), head), timeout=900) as r:
        return json.load(r)["choices"][0]["message"]


def run(robot: Robot, task: str, model: str, url="http://localhost:11434/v1", turns=30, say=print, taught=True) -> str:
    listed = "\n".join(json.dumps({"name": t["name"], "what": t["description"], "args": t["input_schema"]["properties"]}) for t in tools("anthropic"))
    messages = [{"role": "system", "content": SYSTEM if taught else SYSTEM + IN_WORDS + listed}, {"role": "user", "content": task}]
    last, same = None, 0

    def do(name, args):
        """One tool call, and what it gave back."""
        nonlocal last, same
        got = call(robot, name, args)
        same = same + 1 if (name, json.dumps(args, sort_keys=True), json.dumps(got)) == last else 0
        last = (name, json.dumps(args, sort_keys=True), json.dumps(got))
        say(f"{name}({json.dumps(args)}) -> {json.dumps(got)[:200]}")
        return got

    for _ in range(turns):
        if same >= 2:
            # A small model at temperature 0 can get stuck asking the same thing for ever. It is told, and
            # the next answer is drawn a little less strictly, which is what gets it out.
            messages.append({"role": "user", "content": "You have made that same call three times and the answer does not change. Do the next step of the task, or say what stops you."})
        try:
            reply = ask(url, model, messages, tools("openai") if taught else None, warmth=0.7 if same >= 2 else 0.0)
        except urllib.error.HTTPError as e:
            if taught and e.code == 400:  # this model takes no tools: start again and tell it in words
                return run(robot, task, model, url, turns, say, taught=False)
            raise
        messages.append(reply)
        if taught:
            if not reply.get("tool_calls"):
                return reply.get("content") or ""
            for c in reply["tool_calls"]:
                name, args = c["function"]["name"], c["function"]["arguments"]
                try:
                    args = json.loads(args) if isinstance(args, str) else args
                except ValueError:
                    args = {}
                messages.append({"role": "tool", "tool_call_id": c.get("id", name), "content": json.dumps(do(name, args))})
            continue
        try:
            want = json.loads(reply.get("content") or "")
        except ValueError:
            want = {}
        if "tool" not in want:
            if "say" in want:
                return str(want["say"])
            messages.append({"role": "user", "content": 'That was not one JSON object with "tool" or "say" in it. Answer again.'})
            continue
        messages.append({"role": "user", "content": json.dumps(do(want["tool"], want.get("args") or {}))})
    return "ran out of turns"


if __name__ == "__main__":
    robot = Robot(connect(sys.argv[2]), Model.load(sys.argv[1]))
    print(run(robot, sys.argv[3], *sys.argv[4:6] or ["llama3.1"]))
