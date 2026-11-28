"""The two switches of `dualmap_osg_revive`: reviving prior target tracks that pass 1
crushed (`scene_graph.presence.revive_prior_target`) and ordering named candidates by
crop-vs-query appearance (`verification.rank_candidates_by_appearance`). Both are off
by default and each test below states the behaviour with it on and off."""
from __future__ import annotations

import numpy as np

from osg.eval.prior_map import revive_prior_target

from .test_dualmap_approach_stop import _agent, _track


# ------------------------------------------------------------ revive

def _revive_agent(on, floor=0.0):
    agent = _agent()
    agent.cfg.scene_graph.presence.revive_prior_target = on
    agent.cfg.scene_graph.presence.revive_prior_target_log_odds = floor
    crushed = _track(agent, 1, (1.0, 0.6, 0.0), log_odds=-4.5)
    alive = _track(agent, 2, (2.0, 0.6, 0.0), log_odds=1.5)
    live = _track(agent, 3, (3.0, 0.6, 0.0), log_odds=-4.5)
    other = _track(agent, 4, (4.0, 0.6, 0.0), log_odds=-4.5)
    other.label = "table"
    for t in (crushed, alive, other):
        t.from_prior = True
    live.from_prior = False
    return agent


def test_revive_off_changes_nothing():
    agent = _revive_agent(False)
    assert revive_prior_target(agent.cfg, agent, "chair") == []
    assert agent.object_layer._tracks[1].presence.log_odds == -4.5


def test_revive_raises_only_crushed_prior_tracks_of_the_target():
    agent = _revive_agent(True)
    assert revive_prior_target(agent.cfg, agent, "chair") == [1]
    tracks = agent.object_layer._tracks
    assert tracks[1].presence.log_odds == 0.0
    assert tracks[2].presence.log_odds == 1.5  # above the floor: untouched
    assert tracks[3].presence.log_odds == -4.5  # this session's own disbelief
    assert tracks[4].presence.log_odds == -4.5  # another label


def test_a_revived_track_becomes_a_candidate():
    agent = _revive_agent(True)
    agent.object_layer._tracks[2].presence.log_odds = -4.5  # no alive rival
    agent.candidates.check(np.array([0.0, 0.0]))
    assert agent._candidate_id is None
    revive_prior_target(agent.cfg, agent, "chair")
    agent.candidates.check(np.array([0.0, 0.0]))
    assert agent._candidate_id == 1


def test_revive_label_match_ignores_case_and_spaces():
    agent = _revive_agent(True)
    agent.object_layer._tracks[1].label = "Cracker Box"
    assert revive_prior_target(agent.cfg, agent, "cracker_box") == [1]


# ------------------------------------------------------------ appearance ranking

class _Enc:
    """A crop filled with value i encodes to the unit vector e_i."""

    def encode_images(self, crops):
        out = np.zeros((len(crops), 4), dtype=np.float32)
        for k, c in enumerate(crops):
            out[k, int(c.flat[0])] = 1.0
        return out


class _RP:
    def __init__(self, text):
        self.encoder = _Enc()
        self.text = np.asarray(text, dtype=np.float32)


def _rank_agent(on):
    agent = _agent()
    agent.cfg.verification.rank_candidates_by_appearance = on
    agent.region_proposer = _RP([0.1, 0.9, 0.5, 0.0])  # crop 1 > crop 2 > crop 0
    for tid, x, fill in ((1, 1.0, 0), (2, 2.0, 1), (3, 3.0, 2)):
        t = _track(agent, tid, (x, 0.6, 0.0), log_odds=3.0)
        t.best_crop = np.full((4, 4, 3), fill, dtype=np.uint8)
    agent.object_layer._tracks[1].presence.log_odds = 4.0  # the presence favourite
    return agent


def test_rank_off_keeps_the_presence_order():
    agent = _rank_agent(False)
    agent.candidates.check(np.array([0.0, 0.0]))
    assert agent._candidate_id == 1


def test_rank_on_commits_the_best_crop_match():
    agent = _rank_agent(True)
    agent.candidates.check(np.array([0.0, 0.0]))
    assert agent._candidate_id == 2
    assert agent.stats["appearance_reordered"] == 1


def test_rank_puts_a_track_without_a_crop_last():
    agent = _rank_agent(True)
    agent.object_layer._tracks[2].best_crop = None
    agent.candidates.check(np.array([0.0, 0.0]))
    assert agent._candidate_id == 3


def test_rank_recomputes_when_the_best_crop_changes():
    agent = _rank_agent(True)
    agent.candidates.check(np.array([0.0, 0.0]))
    assert agent._candidate_id == 2
    agent._candidate_id = None
    agent.object_layer._tracks[1].best_crop = np.full((4, 4, 3), 1, dtype=np.uint8)
    agent.object_layer._tracks[2].best_crop = np.full((4, 4, 3), 0, dtype=np.uint8)
    agent.candidates.check(np.array([0.0, 0.0]))
    assert agent._candidate_id == 1  # stale cosines would pick 2, or 3 after it
