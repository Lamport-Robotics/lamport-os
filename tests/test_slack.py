"""Motors that behave the way real servos do: a little short of where they are sent, and deaf to a step smaller than that."""
import numpy as np
from arm import ARM

from lamportos import discover
from lamportos.model import Model
from lamportos.reach import go
from lamportos.sim import SimBody


class Sticky:
    """A body whose motors stop some ticks short of where they are sent, and do not answer a step that small at all."""

    def __init__(self, body, dead=2, slack=None):
        self.body, self.dead, self.motors, self.see = body, dead, body.motors, body.see
        if slack is not None:
            self.slack = slack

    def read(self):
        return np.round(self.body.read())

    def command(self, ticks) -> None:
        at, want = np.asarray(self.body.read(), float), np.asarray(ticks, float)
        self.body.command(np.where(np.abs(want - at) > self.dead, want - np.sign(want - at) * self.dead, at))


def test_a_motor_deaf_to_a_small_step_is_not_taken_to_be_at_its_end():
    arm = SimBody(ARM, seed=2)
    skeleton = discover(Sticky(arm, slack=3), say=None)
    truth = arm.truth()
    assert all(j.seen for j in skeleton.joints)
    assert [j.parent for j in skeleton.joints] == truth["parent"]
    assert [j.kind == "hinge" for j in skeleton.joints] == list(truth["hinge"])
    # and a move that lands as near as such a motor can is a move that got there
    body = Sticky(arm, slack=3)
    model = Model(skeleton)
    want = body.read()
    want[0] += 60
    assert go(body, model, want)


def test_without_being_told_of_it_nothing_is_found():
    """What this is here to stop coming back: the first small step gets no answer, and that used to be the end of it."""
    arm = SimBody(ARM, seed=2)
    said = []
    discover(Sticky(arm), say=said.append)
    assert sum("nothing seen" in line for line in said) == arm.motors
