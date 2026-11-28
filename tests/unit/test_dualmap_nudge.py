"""`agent.approach_nudge_m`: the steps toward the committed track before a stop that
would leave it just out of reach. Off by default; on in `dualmap_osg_nudge`."""
from __future__ import annotations

import numpy as np

from .conftest import make_camera, make_frame
from .test_dualmap_approach_stop import _agent


def _setup(lim=0.85, obj=(0.0, 1.0)):
    agent = _agent()
    agent.cfg.agent.approach_nudge_m = lim
    agent._target_obj_xy = np.asarray(obj, dtype=float)
    return agent


def _at(intrinsics, xy, look=(0.0, 1.0)):
    """Camera 0.88 m up at plane point `xy`, looking along plane direction `look`."""
    p = [xy[0], 0.88, xy[1]]
    return make_frame(intrinsics, make_camera(p, [xy[0] + look[0], 0.88, xy[1] + look[1]]))


def _nudge(agent, intrinsics, xy, look=(0.0, 1.0), reason=None):
    frame = _at(intrinsics, xy, look)
    return agent.approach._nudge(frame, np.asarray(xy, dtype=float), reason)


def test_off_does_nothing(intrinsics):
    agent = _setup(lim=0.0)
    assert _nudge(agent, intrinsics, (0.0, 0.0), reason="path_consumed") is None


def test_steps_forward_when_facing_a_track_just_out_of_reach(intrinsics):
    agent = _setup()
    assert _nudge(agent, intrinsics, (0.0, 0.0), reason="path_consumed") == "move_forward"
    assert agent.approach.nudging
    # the step landed 0.25 m closer: 0.75 <= 0.85, done
    assert _nudge(agent, intrinsics, (0.0, 0.25)) is None
    assert not agent.approach.nudging
    assert agent.stats["approach_nudge_arrived"] == 1
    assert agent.approach._nudge_reason == "path_consumed"


def test_turns_to_face_the_track_first(intrinsics):
    agent = _setup(obj=(1.0, 0.0))
    assert _nudge(agent, intrinsics, (0.0, 0.0), look=(0.0, 1.0)) in ("turn_left", "turn_right")


def test_a_refused_step_ends_it(intrinsics):
    agent = _setup()
    assert _nudge(agent, intrinsics, (0.0, 0.0)) == "move_forward"
    assert _nudge(agent, intrinsics, (0.0, 0.0)) is None  # did not move
    assert agent.stats["approach_nudge_blocked"] == 1


def test_near_enough_or_too_far_is_left_alone(intrinsics):
    agent = _setup(obj=(0.0, 0.8))
    assert _nudge(agent, intrinsics, (0.0, 0.0)) is None
    agent = _setup(obj=(0.0, 2.0))
    assert _nudge(agent, intrinsics, (0.0, 0.0)) is None
    assert not agent.approach.nudging


def test_once_per_approach(intrinsics):
    agent = _setup()
    assert _nudge(agent, intrinsics, (0.0, 0.0)) == "move_forward"
    assert _nudge(agent, intrinsics, (0.0, 0.0)) is None  # blocked
    assert _nudge(agent, intrinsics, (0.0, 0.0)) is None  # not again


def test_the_step_budget_ends_it(intrinsics):
    agent = _setup(obj=(0.0, 1.5))
    agent.cfg.agent.approach_nudge_steps = 2
    assert _nudge(agent, intrinsics, (0.0, 0.0)) == "move_forward"
    assert _nudge(agent, intrinsics, (0.0, 0.25)) == "move_forward"
    assert _nudge(agent, intrinsics, (0.0, 0.5)) is None
    assert agent.stats["approach_nudge_spent"] == 1
