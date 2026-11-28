"""The stop rules measured on DualMap's benchmark (scores "within 1 m of the
object, within 3 attempts"): the deadline sweep (`verification.deadline_sweep_steps`),
the last-step stop (`eval.last_step_stop_m`), the live stop
(`agent.approach_live_stop_m`), the stall watchdog (`agent.approach_stall_steps`)
and observed-floor goals (`agent.approach_goal_floor_seen`). Every one is off by
default and each test below states the behaviour with it on and off."""
from __future__ import annotations

import numpy as np
import pytest

from osg.agent.nav_agent import NavAgent
from osg.core.types import Detection
from osg.eval.episode import last_step_stop
from osg.exploration.async_scorer import AsyncScorer
from osg.exploration.scorer import NullScorer
from osg.mapping.costmap import FREE, Costmap2D, nearest_free_xy
from osg.objects.association import ObjectTrack
from osg.objects.ellipsoid import Ellipsoid
from osg.perception.detector import StubDetector
from osg.verification.viewpoint import ViewpointPlanner, nearest_clear_xy

from .conftest import make_camera, make_frame
from .test_nav_agent import make_cfg


def _agent(sweep_steps=0):
    cfg = make_cfg()
    cfg.agent.use_habitat_navmesh = True
    cfg.verification.min_obs = 1
    cfg.verification.min_score = 0.0
    cfg.verification.min_bbox_px = 0
    cfg.verification.deadline_sweep_steps = sweep_steps
    cfg.scene_graph.presence.min_presence = 0.45
    agent = NavAgent(
        cfg, StubDetector(), AsyncScorer(NullScorer()), None, "chair",
        nav_fn=lambda goal, floor_y=None: "move_forward",
        reachable_fn=lambda xy, floor_y=None: True,
    )
    agent.costmap.grid[:, :] = FREE
    return agent


def _track(agent, tid, xyz, log_odds=-3.0, failed=0):
    t = ObjectTrack(id=tid, label="chair",
                    ellipsoid=Ellipsoid(center=np.asarray(xyz, dtype=float),
                                        axes=np.array([0.15, 0.15, 0.15]), R=np.eye(3)))
    t.evidence = 5.0
    t.best_score = 0.9
    t.best_bbox_px = 9000.0
    t.observations.append(None)
    t.presence.log_odds = log_odds  # well under the 0.45 bar
    t.failed_attempts = failed
    agent.object_layer._tracks[tid] = t
    return t


# ------------------------------------------------------------ deadline sweep

def test_sweep_off_by_default_a_crushed_track_is_not_committed():
    agent = _agent(0)
    _track(agent, 1, (1.0, 0.6, 0.0))
    agent.step_count = agent.cfg.agent.max_steps - 10
    agent.candidates.check(np.array([0.0, 0.0]))
    assert agent._candidate_id is None


def test_sweep_outside_the_window_nothing_changes():
    agent = _agent(150)
    _track(agent, 1, (1.0, 0.6, 0.0))
    agent.step_count = agent.cfg.agent.max_steps - 151
    agent.candidates.check(np.array([0.0, 0.0]))
    assert agent._candidate_id is None


def test_sweep_inside_the_window_commits_the_nearest_unvisited_track():
    agent = _agent(150)
    _track(agent, 1, (4.0, 0.6, 0.0))
    _track(agent, 2, (1.0, 0.6, 0.0), failed=1)  # already stopped at
    _track(agent, 3, (2.0, 0.6, 0.0))
    agent.step_count = agent.cfg.agent.max_steps - 100
    agent.candidates.check(np.array([0.0, 0.0]))
    assert agent._candidate_id == 3
    assert agent.stats["deadline_sweep_commits"] == 1


def test_sweep_window_is_where_the_explore_hold_is_skipped():
    agent = _agent(150)
    agent.step_count = agent.cfg.agent.max_steps - 151
    assert not agent.candidates.deadline_sweep()
    agent.step_count = agent.cfg.agent.max_steps - 100
    assert agent.candidates.deadline_sweep()


# ------------------------------------------------------------ last-step stop

@pytest.mark.parametrize("steps,attempt_left,target,limit,want", [
    (499, True, (1.0, 0.0), 1.5, True),     # last step, target here
    (498, True, (1.0, 0.0), 1.5, False),    # not the last step yet
    (499, False, (1.0, 0.0), 1.5, False),   # no attempt left to spend
    (499, True, (2.0, 0.0), 1.5, False),    # target too far
    (499, True, None, 1.5, False),          # nothing committed
    (499, True, (1.0, 0.0), 0.0, False),    # off
])
def test_last_step_stop(steps, attempt_left, target, limit, want):
    got = last_step_stop("move_forward", steps, 500, attempt_left, target, (0.0, 0.0), limit)
    assert got is want


def test_last_step_stop_leaves_a_stop_alone():
    assert last_step_stop("stop", 499, 500, True, (1.0, 0.0), (0.0, 0.0), 1.5) is False


# ------------------------------------------------------------ live stop

def _seen(intrinsics, depth, score=0.8):
    """Camera 0.88 m up at the origin looking along +z; the detection's mask is a
    central 40 x 40 patch at `depth`."""
    frame = make_frame(intrinsics, make_camera([0.0, 0.88, 0.0], [0.0, 0.88, 3.0]), depth_value=depth)
    mask = np.zeros((intrinsics.height, intrinsics.width), dtype=bool)
    mask[220:260, 300:340] = True
    det = Detection(label="chair", score=score, bbox_xyxy=np.array([300.0, 220.0, 340.0, 260.0]), mask=mask)
    return frame, det


def _live_agent(limit=0.9, obj_xy=(0.0, 0.8)):
    agent = _agent()
    agent.cfg.agent.approach_live_stop_m = limit
    agent._target_obj_xy = None if obj_xy is None else np.asarray(obj_xy, dtype=float)
    return agent


def test_live_stop_measures_the_near_side_of_the_seen_target(intrinsics):
    agent = _live_agent()
    frame, det = _seen(intrinsics, 0.8)
    got = agent.approach._live_close(det, frame, np.zeros(2))
    assert got is not None and 0.79 <= got <= 0.82


def test_live_stop_is_off_by_default(intrinsics):
    agent = _live_agent(limit=0.0)
    frame, det = _seen(intrinsics, 0.8)
    assert agent.approach._live_close(det, frame, np.zeros(2)) is None


def test_live_stop_waits_until_the_target_is_close(intrinsics):
    agent = _live_agent()
    frame, det = _seen(intrinsics, 1.5)
    assert agent.approach._live_close(det, frame, np.zeros(2)) is None


def test_live_stop_ignores_an_unsure_detection(intrinsics):
    agent = _live_agent()
    frame, det = _seen(intrinsics, 0.8, score=0.3)
    assert agent.approach._live_close(det, frame, np.zeros(2)) is None


def test_live_stop_ignores_a_look_alike_far_from_the_committed_track(intrinsics):
    agent = _live_agent(obj_xy=(3.0, 3.0))
    frame, det = _seen(intrinsics, 0.8)
    assert agent.approach._live_close(det, frame, np.zeros(2)) is None
    assert agent.stats["approach_live_far_from_track"] == 1


def test_live_stop_needs_enough_depth_points(intrinsics):
    agent = _live_agent()
    frame, det = _seen(intrinsics, 0.8)
    frame.depth[:, :] = 0.0  # no valid depth
    assert agent.approach._live_close(det, frame, np.zeros(2)) is None


# ------------------------------------------------------------ stall watchdog

def _stall_agent(n=40, goal=(5.0, 0.0)):
    agent = _agent()
    agent.cfg.agent.approach_stall_steps = n
    agent._goal_xy = np.asarray(goal, dtype=float)
    agent.step_count = 0
    return agent


def _hold(agent, xy, steps):
    fired = []
    for _ in range(steps):
        fired.append(agent.approach._stalled(np.asarray(xy, dtype=float)))
        agent.step_count += 1
    return fired


def test_stall_fires_after_n_steps_without_progress():
    agent = _stall_agent()
    fired = _hold(agent, (0.0, 0.0), 41)
    assert not any(fired[:40]) and fired[40]


def test_stall_is_off_by_default():
    agent = _stall_agent(n=0)
    assert not any(_hold(agent, (0.0, 0.0), 100))


def test_stall_progress_rearms_the_clock():
    agent = _stall_agent()
    _hold(agent, (0.0, 0.0), 30)
    assert not any(_hold(agent, (1.0, 0.0), 39))  # 1 m nearer at step 30
    assert _hold(agent, (1.0, 0.0), 2)[-1]


def test_stall_a_new_goal_rearms_the_clock():
    agent = _stall_agent()
    _hold(agent, (0.0, 0.0), 30)
    agent._goal_xy = np.array([0.0, 5.0])
    assert not any(_hold(agent, (0.0, 0.0), 40))


def test_stall_never_fires_at_the_goal():
    agent = _stall_agent(goal=(0.3, 0.0))
    assert not any(_hold(agent, (0.0, 0.0), 100))


def test_stall_never_fires_while_closing():
    agent = _stall_agent()
    agent.approach.closing = True
    assert not any(_hold(agent, (0.0, 0.0), 100))


# ------------------------------------------------------------ observed-floor goals

def _two_patches():
    """Free cells 0.4 m and 1.0 m from an object at the origin; only the farther
    patch's floor was observed (the nearer one is a bed top carved FREE)."""
    cm = Costmap2D(resolution=0.05, size_m=6.0)
    for x in (0.4, 1.0):
        rc = cm.world_to_grid(np.array([x, 0.0]))
        cm.grid[rc[0] - 2:rc[0] + 3, rc[1] - 2:rc[1] + 3] = FREE
    rc = cm.world_to_grid(np.array([1.0, 0.0]))
    cm.floor_seen[rc[0] - 2:rc[0] + 3, rc[1] - 2:rc[1] + 3] = True
    return cm


@pytest.mark.parametrize("on,want_x", [(False, 0.4), (True, 1.0)])
def test_nearest_free_cell_prefers_observed_floor(monkeypatch, on, want_x):
    monkeypatch.setattr(Costmap2D, "goal_needs_floor_seen", on)
    got = nearest_free_xy(_two_patches(), np.zeros(2))
    assert abs(float(got[0]) - want_x) < 0.11


@pytest.mark.parametrize("on,want_x", [(False, 0.4), (True, 1.0)])
def test_nearest_clear_cell_prefers_observed_floor(monkeypatch, on, want_x):
    monkeypatch.setattr(Costmap2D, "goal_needs_floor_seen", on)
    got = nearest_clear_xy(_two_patches(), np.zeros(2), 0.0)
    assert got is not None and abs(float(got[0]) - want_x) < 0.11


@pytest.mark.parametrize("on,want_r", [(False, 0.4), (True, 1.0)])
def test_viewpoint_prefers_observed_floor(monkeypatch, on, want_r):
    monkeypatch.setattr(Costmap2D, "goal_needs_floor_seen", on)
    planner = ViewpointPlanner(ring_radii_m=[0.4, 1.0], n_samples=16)
    got = planner.approach_viewpoint(np.zeros(2), _two_patches(), require_line_of_sight=False)
    assert got is not None and abs(float(np.linalg.norm(got)) - want_r) < 0.06


def test_observed_floor_falls_back_when_none_qualifies(monkeypatch):
    monkeypatch.setattr(Costmap2D, "goal_needs_floor_seen", True)
    cm = _two_patches()
    cm.floor_seen[:, :] = False
    got = nearest_clear_xy(cm, np.zeros(2), 0.0)
    assert got is not None and abs(float(got[0]) - 0.4) < 0.11


def test_update_marks_observed_floor(intrinsics):
    """Camera 0.88 m up looking down at the floor 1.5 m ahead: the floor there is
    observed, the cells behind the camera are not."""
    cm = Costmap2D(resolution=0.05, size_m=20.0)
    T_wc = make_camera([0.0, 0.88, 0.0], [0.0, 0.0, 1.5])
    cm.update(make_frame(intrinsics, T_wc, depth_value=float(np.hypot(0.88, 1.5))), floor_y=0.0)
    ahead = cm.world_to_grid(np.array([0.0, 1.5]))
    behind = cm.world_to_grid(np.array([0.0, -1.5]))
    assert cm.floor_seen[ahead[0], ahead[1]]
    assert not cm.floor_seen[behind[0], behind[1]]


def test_observed_floor_layer_follows_the_grid_when_it_grows():
    cm = Costmap2D(resolution=0.05, size_m=4.0)
    cm.ensure_contains(np.array([10.0, 10.0]), margin_m=1.0)
    assert cm.floor_seen.shape == cm.grid.shape


def test_the_agent_sets_the_floor_switch_from_its_config():
    cfg_on = make_cfg()
    cfg_on.agent.approach_goal_floor_seen = True
    NavAgent(cfg_on, StubDetector(), AsyncScorer(NullScorer()), None, "chair")
    assert Costmap2D.goal_needs_floor_seen is True
    NavAgent(make_cfg(), StubDetector(), AsyncScorer(NullScorer()), None, "chair")
    assert Costmap2D.goal_needs_floor_seen is False
