"""The Stage 2 review's switches (2026-12-10), each OFF by default.

* `scene_graph.presence.occlusion_gate=false`: only the occlusion veto is dropped (E1c);
* `scene_graph.presence.arrival_policy`: keyframe misses frozen, the arrival check
  withdraws -- the track it reached ("set_aside", B2) or, in nav_agent, every prior
  track of the label ("explore", B3);
* `exploration.storey_chooser`: "remembered_semantic" (T1) and "coverage" (T2);
* `ycb.presence_oracle`: the prior's target tracks told the truth (S8, privileged).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from osg.eval.prior_map import oracle_prior_target
from osg.exploration.storey_belief import StoreyBelief
from osg.objects.presence import PresenceFilter, PresenceState
from osg.verification.absence import AbsenceSensor

from .test_presence import NEG, filt, frame, track
from .test_stage2_ablations import LAYERS


# ------------------------------------------------ E1c: occlusion gate only


def test_occlusion_gate_on_protects_an_occluded_track():
    tr, pf = track(), filt()
    assert pf.expectation(tr, frame(1.0)) is None          # a surface 1 m in front


def test_without_the_occlusion_gate_an_occluded_track_counts_as_a_miss():
    tr, pf = track(), filt(occlusion_gate=False)
    before = tr.presence.log_odds
    pf.update([tr], frame(1.0), [])
    assert tr.presence.log_odds == pytest.approx(before + NEG, abs=1e-12)


def test_without_the_occlusion_gate_range_still_vetoes():
    assert filt(range_m=(0.4, 6.0), occlusion_gate=False).expectation(
        track(center=(0.0, 0.0, 12.0)), frame(20.0)) is None


# ------------------------------------------------ E2: arrival_policy B2 / B3


def _absence():
    vc = SimpleNamespace(absence_on_arrival=True, absence_max_range_m=0.0, detector_absence_recall=0.8,
                         absence_requires_expectation=False, abandon_below_p=0.45)
    return AbsenceSensor(SimpleNamespace(verification=vc), profiler=None, stats={})


def _arrival_track():
    return SimpleNamespace(presence=PresenceState(log_odds=1.5), absence_arrivals=0, identity_rejections=0)


@pytest.mark.parametrize("policy", ["set_aside", "explore"])
def test_arrival_policy_freezes_keyframe_misses(policy):
    tr, pf = track(), filt(arrival_policy=policy)
    before = tr.presence.log_odds
    pf.update([tr], frame(5.0), [])
    assert tr.presence.log_odds == before and pf.n_frozen == 1


@pytest.mark.parametrize("policy", ["set_aside", "explore"])
def test_arrival_policy_withdraws_the_track_an_empty_arrival_reached(policy):
    pf = PresenceFilter(arrival_policy=policy)
    tr = _arrival_track()
    v = _absence().observe(tr, "mug", frame=None, presence_filter=pf, scan_expected=1, reason="t")
    assert v is not None and v.abandon and tr.presence.withdrawn
    assert pf.apply_reading(tr, True, recall=0.9) == tr.presence.p   # deaf from now on


def test_without_an_arrival_policy_one_empty_arrival_does_not_withdraw():
    pf = PresenceFilter()
    tr = _arrival_track()
    v = _absence().observe(tr, "mug", frame=None, presence_filter=pf, scan_expected=1, reason="t")
    assert v is not None and not v.abandon and not tr.presence.withdrawn


def test_unknown_arrival_policy_is_refused():
    with pytest.raises(ValueError):
        PresenceFilter(arrival_policy="forget")


def test_freeze_misses_still_takes_no_arrival_reading():
    pf = PresenceFilter(freeze_misses=True)
    assert _absence().observe(_arrival_track(), "mug", None, pf, 1, "t") is None


# ------------------------------------------------ E3: storey choosers T1 / T2


def _belief(chooser: str, **kw) -> StoreyBelief:
    cfg = SimpleNamespace(storey_anchor_weight=0.8, storey_detect_prob=0.85,
                          storey_switch_ratio=1.8, storey_cover_radius_m=2.0,
                          storey_block_m=0.5, storey_chooser=chooser, **kw)
    return StoreyBelief(cfg, new_level_m=1.8, stats={})


def test_remembered_semantic_follows_the_memory_while_it_stands():
    b = _belief("remembered_semantic")
    post = b.posterior(LAYERS, [(3.9, 0.82)], current_key=0, semantic={0: 10.0, 1: 1.0})
    assert post["anchor"][1] > post["anchor"][0] and post["mass"] is None
    assert b.decide(1, LAYERS, [(3.9, 0.82)], current_key=0, semantic={0: 10.0, 1: 1.0}) == 1


def test_remembered_semantic_turns_semantic_once_the_memory_falls_below_the_bar():
    b = _belief("remembered_semantic")
    post = b.posterior(LAYERS, [(3.9, 0.30)], current_key=1, semantic={0: 10.0, 1: 1.0})
    assert post["anchor"] == {0: 1.0, 1: 0.1}
    assert b.decide(1, LAYERS, [(3.9, 0.30)], current_key=1, semantic={0: 10.0, 1: 1.0}) == 0


def test_coverage_chooser_stays_until_this_storey_is_covered():
    b = _belief("coverage", storey_coverage_switch=0.7)
    assert b.decide(1, LAYERS, [(3.9, 0.82)], current_key=0) is None   # evidence ignored


def test_coverage_chooser_leaves_a_covered_storey_and_never_returns_to_one():
    b = _belief("coverage", storey_coverage_switch=0.7)
    _, _, free = b.storeys(LAYERS)
    b._covered = {0: set(free[0])}
    assert b.decide(1, LAYERS, [], current_key=0) == 1
    b._covered[1] = set(free[1])
    assert b.decide(2, LAYERS, [], current_key=1) is None


# ------------------------------------------------ S8: presence oracle


def test_presence_oracle_keeps_the_true_track_and_withdraws_the_rest():
    pf = PresenceFilter()
    mk = lambda c, lo, prior=True, label="mug": SimpleNamespace(
        c=np.asarray(c, float), label=label, from_prior=prior, presence=PresenceState(log_odds=lo))
    true_low, stale, other_label, live = mk((0, 0, 0.5), -2.0), mk((5, 0, 0), 1.5), \
        mk((5, 0, 0), 1.5, label="bowl"), mk((6, 0, 0), 1.5, prior=False)
    layer = SimpleNamespace(tracks=lambda: [true_low, stale, other_label, live],
                            center_of=lambda t: t.c, presence_filter=pf)
    out = oracle_prior_target(SimpleNamespace(object_layer=layer), "mug", (0.0, 0.0, 0.0), cap=1.5)
    assert out == {"kept": 1, "raised": 1, "withdrawn": 1}
    assert true_low.presence.log_odds == 1.5 and not true_low.presence.withdrawn
    assert stale.presence.withdrawn
    assert not other_label.presence.withdrawn and not live.presence.withdrawn


def test_presence_oracle_without_a_position_does_nothing():
    layer = SimpleNamespace(tracks=lambda: [], center_of=None, presence_filter=None)
    assert oracle_prior_target(SimpleNamespace(object_layer=layer), "mug", None) == \
        {"kept": 0, "raised": 0, "withdrawn": 0}
