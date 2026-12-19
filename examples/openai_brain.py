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


def ask(url, model, messages, tools=None) -> dict:
    body = {"model": model, "messages": messages, "temperature": 0}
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
    for _ in range(turns):
        try:
            reply = ask(url, model, messages, tools("openai") if taught else None)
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
                got = call(robot, name, json.loads(args) if isinstance(args, str) else args)
                say(f"{name}({json.dumps(args) if not isinstance(args, str) else args}) -> {json.dumps(got)[:200]}")
                messages.append({"role": "tool", "tool_call_id": c.get("id", name), "content": json.dumps(got)})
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
        got = call(robot, want["tool"], want.get("args") or {})
        say(f"{want['tool']}({json.dumps(want.get('args') or {})}) -> {json.dumps(got)[:200]}")
        messages.append({"role": "user", "content": json.dumps(got)})
    return "ran out of turns"


if __name__ == "__main__":
    robot = Robot(connect(sys.argv[2]), Model.load(sys.argv[1]))
    print(run(robot, sys.argv[3], *sys.argv[4:6] or ["llama3.1"]))
