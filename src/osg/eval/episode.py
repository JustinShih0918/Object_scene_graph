"""One episode, start to STOP.

The loop itself is short. What surrounds it is the dynamic-scene protocol:

  the map is loaded before the first step, from a snapshot a previous pass
  built, so the agent starts out confidently wrong rather than merely ignorant;

  a STOP that does not score is not the end of the episode -- the map keeps
  everything it learned and the agent goes again, which is the protocol DualMap
  is scored under and the loop the search posterior was built for;

  and ground truth is observed alongside, on the runner's side of the wall, so
  a failure can afterwards be attributed to never having looked rather than to
  having looked and missed.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..mapping.costmap import HEIGHT_AXIS, PLANE
from .attempts import attempt_succeeded, rearm_after_failed_attempt
from .instruments import GroundTruthVisibility
from .prior_map import (demote_prior_target, episode_map_root, load_obstacle_map, load_prior_map,
                        revive_prior_target, save_episode_memory)
from .record import authored_episode_metadata, episode_tag


@dataclass
class EpisodeOutcome:
    """Everything the record needs that only the loop can know."""

    steps: int = 0
    wall_time_s: float = 0.0
    trajectory: list = field(default_factory=list)
    trajectory_y: list = field(default_factory=list)
    attempts_used: int = 1
    attempt_log: list = field(default_factory=list)
    map_note: Optional[dict] = None
    obstacle_note: Optional[dict] = None
    gt_view: Any = None


def last_step_stop(action, steps: int, max_steps: int, attempt_left: bool,
                   target_xy, agent_xy, limit_m: float) -> bool:
    """`eval.last_step_stop_m`: on the last step of the budget, with an attempt
    left and the committed target (the agent's own estimate) within `limit_m`,
    STOP -- the clock is out and an attempt left unspent is worth nothing."""
    if limit_m <= 0.0 or action == "stop" or steps < max_steps - 1 or not attempt_left:
        return False
    if target_xy is None:
        return False
    return float(np.linalg.norm(np.asarray(target_xy, dtype=float)
                                - np.asarray(agent_xy, dtype=float))) <= limit_m


def run_episode(cfg, env, agent, episode, target, frame, detector, debug=None) -> EpisodeOutcome:
    """Drive one episode to termination and report what happened."""
    outcome = EpisodeOutcome()
    scene = str(authored_episode_metadata(episode).get("scene", "scene"))
    outcome.map_note = load_prior_map(
        cfg,
        agent,
        scene,
        initial_floor_y=float(frame.camera_position[HEIGHT_AXIS])
        - float(cfg.agent.camera_height),
        root=episode_map_root(cfg, episode),
    )
    if outcome.map_note is not None:
        revived = revive_prior_target(cfg, agent, target)
        if revived:
            outcome.map_note["revived"] = revived
    if str(getattr(cfg.exploration, "storey_chooser", "belief")) == "oracle":
        # The privileged storey ceiling (Stage 2): the belief is told the
        # object's height and nothing else.
        _sb = getattr(getattr(agent, "exploration", None), "storey_belief", None)
        _tp = authored_episode_metadata(episode).get("target_position")
        if _sb is not None and _tp is not None:
            _sb.oracle_y = float(_tp[1])
    gate = getattr(agent, "stop_gate", None)
    if gate is not None:
        # Before vet_prior, so the pass-1 crops it judges are written too.
        gate.dump = None
        dump_dir = str(getattr(cfg.eval, "vet_dump_dir", "") or "")
        if dump_dir:
            from .vet_dump import VetDump
            root = Path(dump_dir)
            if not root.is_absolute():
                root = Path(str(cfg.output_dir)) / root
            gate.dump = VetDump(str(root), episode_tag(episode), target)
        gate.oracle = None
        if str(getattr(cfg.verification, "stop_gate_vet_oracle", "off") or "off") != "off":
            from .vet_oracle import VetOracle
            meta = authored_episode_metadata(episode)
            gate.oracle = VetOracle(meta.get("target_position"), meta.get("prior_position"),
                                    float(cfg.ycb.object_success_distance_m))
    # The prior's target-labelled tracks judged before the first step, when the
    # arm asks for it (`verification.stop_gate_vet_prior`).
    vet = getattr(gate, "vet_prior", None)
    if outcome.map_note is not None and callable(vet):
        verdicts = vet()
        if verdicts is not None:
            outcome.map_note["vetting"] = verdicts
    # The occupancy ASCENT's navigation built, if this run was given one. AFTER
    # the scene-graph snapshot, because that is what creates the per-storey
    # layers this pastes into -- on a fresh stack there is only the one floor
    # to restore (eval/prior_map.py).
    missed_p = float(getattr(cfg.ycb, "missed_prior_target_p", 0.0) or 0.0)
    if outcome.map_note is not None and missed_p > 0.0:
        outcome.map_note["missed_demoted"] = demote_prior_target(
            agent, target, authored_episode_metadata(episode).get("target_position"), missed_p)
    if outcome.map_note is not None and bool(getattr(cfg.ycb, "presence_oracle", False)):
        from .prior_map import oracle_prior_target
        outcome.map_note["presence_oracle"] = oracle_prior_target(
            agent, target, authored_episode_metadata(episode).get("target_position"),
            cap=float(cfg.scene_graph.presence.reload_max_log_odds))
    outcome.obstacle_note = load_obstacle_map(cfg, agent, scene)

    # Height is tracked alongside the 2D trajectory (rather than making
    # `trajectory` 3D) so the analyze_*.py tools keep working unchanged, while
    # episodes.jsonl still records which floor the agent was on. Camera height
    # is subtracted so these are FLOOR heights, directly comparable to
    # episode.start_position and the goal view points.
    cam_h = float(cfg.agent.camera_height)
    outcome.trajectory = [frame.camera_position[list(PLANE)]]
    outcome.trajectory_y = [float(frame.camera_position[HEIGHT_AXIS]) - cam_h]

    attempts_allowed = max(1, int(cfg.eval.attempts))
    last_stop_m = float(getattr(cfg.eval, "last_step_stop_m", 0.0) or 0.0)
    dump = None
    if str(getattr(cfg.eval, "gt_dump_dir", "") or ""):
        from .gt_dump import KeyframeDump
        dump = KeyframeDump(str(cfg.eval.gt_dump_dir),
                            episode_tag(episode), target)
    outcome.gt_view = GroundTruthVisibility(
        authored_episode_metadata(episode).get("target_position"),
        min_det_score=cfg.scene_graph.min_det_score,
        min_det_bbox_px=cfg.scene_graph.min_det_bbox_px,
        dump=dump,
    )
    # Read-only: the agent hands over what it saw, and is given nothing.
    agent.on_keyframe_detections = (
        lambda f, dets: outcome.gt_view.observe_keyframe(f, dets, target))

    returner = None
    if bool(getattr(cfg.ycb, "return_after_absence", False)) and hasattr(env, "return_target"):
        from .return_scenario import ReturnTrigger
        returner = ReturnTrigger(cfg, env, target)

    t0 = time.time()
    while not env.episode_over:
        outcome.gt_view.observe(frame)
        action = agent.act(frame)  # updates agent.costmap from `frame`
        if last_step_stop(action, outcome.steps, int(cfg.agent.max_steps),
                          outcome.attempts_used < attempts_allowed,
                          getattr(agent, "_target_obj_xy", None),
                          frame.camera_position[list(PLANE)], last_stop_m):
            action = "stop"
            agent.stats["last_step_stop"] = agent.stats.get("last_step_stop", 0) + 1
        if action == "stop" and outcome.attempts_used < attempts_allowed:
            scored = attempt_succeeded(env, frame, cfg)
            outcome.attempt_log.append(
                {"attempt": outcome.attempts_used, "step": outcome.steps,
                 "success": bool(scored)}
            )
            # Which rule ended this stop and where the agent thought the target
            # was (logging only). Named after the F4 failure family -- committed
            # to the right track, stopped too far -- it was added to split.
            _ap = getattr(agent, "approach", None)
            _st = getattr(agent, "stats", {}) or {}
            outcome.attempt_log[-1]["f4"] = {
                "stop_reason": getattr(_ap, "stop_reason", None),
                "diag": dict(getattr(_ap, "diag", {}) or {}),
                "flags": {k: bool(getattr(_ap, k, False)) for k in
                          ("at_viewpoint", "closing", "closed", "close_retreating", "returning", "returned")},
                "agent_xy": [float(x) for x in frame.camera_position[list(PLANE)]],
                "obj_xy": (None if getattr(agent, "_target_obj_xy", None) is None
                           else [float(x) for x in agent._target_obj_xy]),
                "candidate_id": (None if getattr(agent, "_candidate_id", None) is None
                                 else int(agent._candidate_id)),
                "stats": {k: v for k, v in _st.items() if isinstance(v, (int, float)) and any(
                    s in k for s in ("approach", "close", "stale", "viewpoint", "stop", "terminal",
                                     "retreat", "deadline", "absence", "recheck", "best_pose"))},
            }
            if not scored:
                # Not here after all. Keep the map, drop the thing it stopped
                # on, and let it choose again.
                outcome.attempts_used += 1
                rearm_after_failed_attempt(agent, cfg)
                continue
        if debug is not None:
            debug.write(frame, agent, target, detector)
        frame = env.step(action)
        if returner is not None:
            returner.step(agent, frame, outcome.steps)
        outcome.trajectory.append(frame.camera_position[list(PLANE)])
        outcome.trajectory_y.append(float(frame.camera_position[HEIGHT_AXIS]) - cam_h)
        outcome.steps += 1
    outcome.wall_time_s = round(time.time() - t0, 1)
    if str(getattr(cfg.ycb, "episode_map_out", "") or ""):
        save_episode_memory(cfg, agent, episode, scene)
    if returner is not None:
        env._return_summary = returner.summary()
    return outcome
