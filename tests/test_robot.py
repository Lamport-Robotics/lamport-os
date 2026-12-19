"""The layer a brain talks to, on the small arm the other tests learn."""
import io
import json
import threading
import urllib.request

import numpy as np
import pytest

from lamportos import Robot, Steer, call, tools
from lamportos.body import check
from lamportos.hands import hands
from lamportos.model import Model
from lamportos.serve import answer, http, mcp


@pytest.fixture(scope="module")
def robot(learned):
    body, skeleton = learned
    return Robot(body, Model(skeleton))


def test_it_finds_its_own_hand(robot):
    # one finger slides and one swings, both on the forearm: that is a hand, and the forearm is its palm
    assert len(hands(robot.model)) == len(robot.hands) == 1
    hand = robot.hands[0]
    assert len(hand.fingers) == 2 and len(hand.joints) == 2
    assert robot.model.chain(hand.fingers[0])[:-1] == robot.model.chain(hand.fingers[1])[:-1] == robot.model.chain(hand.palm)
    assert 0.01 < hand.width < 0.1
    assert abs(hand.across @ hand.along) < 1e-6
    # shut brings the fingers together, as the model has them
    assert robot.limbs[0].hand is hand and robot.limbs[0].name == "hand0"
    # each finger has a motor of its own, so each can go on shutting when the other has touched
    assert sorted(robot._fingers(robot.limbs[0])) == sorted([j] for j in hand.joints)


def test_the_hand_shuts_and_opens(robot):
    hand = robot.limbs[0]
    robot.close(hand, 0)
    assert robot.grip(hand) < 0.05
    got = robot.close(hand, 1)
    assert got["shut"] > 0.5
    robot.close(hand, 0)
    robot.home()


def test_a_small_step_goes_where_it_is_told(robot):
    body, hand = robot.body, robot.limbs[0]
    robot.move({robot.limbs[0].joints[1]: 0.5})  # out of the straight pose, where an arm has no room to step
    real = body.follow(robot.where(hand)[0])
    before = real()[0].copy()
    assert robot.nudge(hand, [0.0, 0.01, -0.01], hold=False)
    moved = real()[0] - before
    assert np.linalg.norm(moved - [0.0, 0.01, -0.01]) < 0.002
    robot.home()


def test_describe_is_plain_and_complete(robot):
    d = robot.describe()
    json.dumps(d)  # nothing in it but numbers, words and lists
    assert len(d["joints"]) == 5 and not d["unknown_motors"]
    assert all(abs(j["now"]) < 0.02 for j in d["joints"] if j["kind"] == "hinge")  # read in the pose it was learned in
    assert {j["kind"] for j in d["joints"]} == {"hinge", "slider"}
    assert d["limbs"][0]["hand"]["fingers"] == 2
    for j in d["joints"]:
        assert j["lowest"] < j["highest"]


def test_tools_do_what_they_say(robot):
    names = [t["name"] for t in tools()]
    assert names[0] == "describe" and {"look", "reach", "nudge", "close", "take", "put"} <= set(names)
    assert tools("openai")[0]["function"]["name"] == "describe" and "inputSchema" in tools("mcp")[0]
    at = call(robot, "where", {"limb": "hand0"})
    assert len(at["at"]) == 3 and "points_along" in at
    assert "error" in call(robot, "where", {"limb": "tail"})
    assert "error" in call(robot, "fly", {})
    assert "error" in call(robot, "reach", {"limb": "hand0"})
    assert "error" in call(robot, "close", {"limb": "finger1"})
    # an empty hand has nothing to put down, and says so without going anywhere
    call(robot, "close", {"limb": "hand0", "shut": 0})
    was = robot.body.read()
    got = call(robot, "put", {"limb": "hand0", "at": at["at"]})
    assert got["put_down"] is False and "take" in got["why"] and np.array_equal(robot.body.read(), was)
    assert "take" in robot.describe()["use"]
    robot.holding["hand0"] = np.zeros(3)  # with something in the hand, take does not open it to go for another
    got = call(robot, "take", {"limb": "hand0", "at": at["at"]})
    assert got["has_hold_of_something"] and "already" in got["why"] and np.array_equal(robot.body.read(), was)
    assert call(robot, "close", {"limb": "hand0", "shut": 0})["let_go"]
    wide = robot.limbs[0].hand.width
    got = call(robot, "take", {"limb": "hand0", "at": at["at"], "wide": 2 * wide})  # wider than the hand opens: it says so and stays
    assert got["has_hold_of_something"] is False and "opens to" in got["why"] and np.array_equal(robot.body.read(), was)
    assert call(robot, "home")["got_there"]


def test_nonsense_from_a_brain_is_answered_in_words(robot):
    nan = float("nan")
    was = robot.body.read()
    asks = [
        ("reach", {"limb": "hand0", "to": [0.2, 0.0]}),
        ("reach", {"limb": "hand0", "to": "over there"}),
        ("reach", {"limb": "hand0", "to": [nan, 0, 0.2]}),
        ("reach", {"limb": 3, "to": [0.2, 0, 0.2]}),
        ("reach", {"limb": "hand0", "to": [0.2, 0, 0.2], "point_along": [0, 0, 0]}),
        ("reach", {"limb": "hand0", "to": [0.2, 0, 0.2], "point_along": [0, 0, -1], "close_along": [0, 0, -1]}),
        ("reach", {"limb": "finger1", "to": [0.2, 0, 0.2], "point_along": [0, 0, -1]}),
        ("nudge", {"limb": "hand0", "by": [0, 0, 0.01], "rot": "a bit"}),
        ("nudge", {"limb": "hand0", "by": [0, 0, -1.0]}),
        ("nudge", {"limb": "hand0", "by": [0, 0, 0.01], "rot": [0, 0, 3.0]}),
        ("close", {"limb": "hand0", "shut": "tight"}),
        ("take", {"limb": "hand0"}),
        ("put", {"limb": "hand0", "at": [nan, nan, nan]}),
        ("move", {"joints": [0.1, 0.2]}),
        ("move", {"joints": {"shoulder": 0.1}}),
        ("move", {"joints": {"-1": 0.1}}),
        ("move", {"joints": {"0": nan}}),
        (None, {}),
    ]
    for name, args in asks:
        got = call(robot, name, args)
        assert "error" in got and "Error" not in got["error"], (name, args, got)  # told in words, not with a traceback's name
        assert np.array_equal(robot.body.read(), was), (name, args)  # and nothing moved
    assert "three numbers" in call(robot, "reach", {"limb": "hand0", "to": [0.2, 0.0]})["error"]
    assert "needs" in call(robot, "take", {"limb": "hand0"})["error"]


def test_seven_numbers_drive_the_hand(robot):
    steer = Steer(robot)
    robot.move({robot.limbs[0].joints[1]: 0.5})
    was = steer.see()
    assert was.shape == (7,)
    steer.act([0.0, 0.01, 0.0, 0, 0, 0, 1.0])
    now = steer.see()
    assert abs(now[1] - was[1] - 0.01) < 0.003 and now[6] > 0.5
    steer.act([1.0, 0, 0, 0, 0, 0, 0.0])  # a wild number is cut down, not obeyed
    assert np.linalg.norm(steer.see()[:3] - now[:3]) < 0.06
    robot.home()


def test_the_model_protocol(robot):
    hello = answer(robot, "initialize", {"protocolVersion": "2025-03-26"})["result"]
    assert hello["protocolVersion"] == "2025-03-26" and "tools" in hello["capabilities"]
    assert answer(robot, "initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == "2025-06-18"
    asks = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "where", "arguments": {"limb": "hand0"}}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "where", "arguments": {"limb": "tail"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "nothing/here"},
    ]
    out = io.StringIO()
    mcp(robot, io.StringIO("\n".join(json.dumps(a) for a in asks) + "\nnot json\n"), out)
    said = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [s["id"] for s in said] == [1, 2, 3, 4, None]  # the notification got no answer
    assert len(said[0]["result"]["tools"]) == len(tools())
    assert not said[1]["result"]["isError"] and "at" in json.loads(said[1]["result"]["content"][0]["text"])
    assert said[2]["result"]["isError"] and said[3]["error"]["code"] == -32601 and said[4]["error"]["code"] == -32700


def test_over_http(robot):
    server = http(robot, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert len(json.load(urllib.request.urlopen(url + "/"))["joints"]) == 5
        assert json.load(urllib.request.urlopen(url + "/tools"))[0]["name"] == "describe"
        ask = urllib.request.Request(url + "/call", json.dumps({"tool": "where", "args": {"limb": "hand0"}}).encode())
        assert "at" in json.load(urllib.request.urlopen(ask))
    finally:
        server.shutdown()


def test_a_body_can_be_checked(learned):
    body, _ = learned
    found = list(check(body))
    assert len(found) == 9 and all(ok for ok, _ in found)

    class Millimetres:
        motors = body.motors
        read, command = body.read, body.command

        def see(self, *a):
            return body.see(*a) * 1e3

    assert any(not ok and "metres" in line for ok, line in check(Millimetres()))


def test_a_look_says_what_stands_where(robot):
    from arm import ARM

    from lamportos.sim import SimBody

    # a shelf out past the arm with a can standing on it, and a second shelf with nothing on it
    reach = float(np.ptp(robot.model.cloud, 0).max())
    body = SimBody(ARM, seed=3, cameras=14, pixels=160, things=[dict(box=[0.05, 0.05, 0.005]), dict(can=[0.012, 0.02]), dict(box=[0.05, 0.05, 0.005])])
    body.scatter([[reach, 0.2, 0.1], [reach, 0.2, 0.125], [reach, -0.2, 0.1]])
    seen = Robot(body, robot.model).look()
    assert len(seen) == 2 and not any(t["touches_robot"] for t in seen)
    stack, bare = sorted(seen, key=lambda t: t["top_flat"])
    assert not stack["top_flat"] and bare["top_flat"] and "top_tall" not in bare
    assert abs(stack["top_tall"] - 0.04) < 0.012  # the can is 40 mm tall
    assert abs(stack["top"][2] - 0.145) < 0.006 and abs(stack["top_wide"] - 0.024) < 0.012
    assert stack["fits"] == ["hand0"] and bare["fits"] == []  # the shelf is wider than the hand opens
