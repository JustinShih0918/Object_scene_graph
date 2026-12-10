"""The Stage 2 planned tests' switches, each OFF by default.

* `scene_graph.presence.absorbing`: a belief that falls below the candidacy bar
  is withdrawn and no later reading restores it (the bounded filter's opposite);
* `exploration.storey_chooser`: "semantic" swaps only Eq. 5's anchor term for a
  storey's affinity mass, "oracle" puts all belief on the true storey;
* `ycb.return_after_absence`: the target is put back at its remembered pose once
  the agent has given up on it there, out of view;
* `fit_recall_model.py --monotone`: recall held to fall with range.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from osg.exploration.storey_belief import StoreyBelief
from osg.mapping.costmap import FREE, Costmap2D
from osg.objects.presence import PresenceFilter, PresenceState


# ----------------------------------------------------------------- absorbing

def _track():
    return SimpleNamespace(presence=PresenceState(log_odds=1.5))


def test_bounded_filter_restores_a_disbelieved_track():
    pf = PresenceFilter()
    t = _track()
    for _ in range(3):
        pf.apply_reading(t, detected=False, recall=0.8)
    assert t.presence.p < 0.45
    for _ in range(2):
        pf.apply_reading(t, detected=True, recall=0.8)
    assert t.presence.p > 0.45
    assert not t.presence.withdrawn


def test_absorbing_filter_withdraws_below_the_bar_for_good():
    pf = PresenceFilter(absorbing=True, absorb_below_p=0.45)
    t = _track()
    pf.apply_reading(t, detected=False, recall=0.8)
    assert 0.45 < t.presence.p < 0.5          # one close look: still a candidate
    assert not t.presence.withdrawn
    pf.apply_reading(t, detected=False, recall=0.8)
    assert t.presence.withdrawn and pf.n_withdrawn == 1
    for _ in range(5):
        pf.apply_reading(t, detected=True, recall=0.95)
    assert t.presence.p < 0.01                 # no detection brings it back
    assert pf.n_withdrawn == 1


def test_a_belief_pushed_under_the_bar_elsewhere_is_withdrawn_at_the_next_reading():
    pf = PresenceFilter(absorbing=True, absorb_below_p=0.45)
    t = _track()
    t.presence.log_odds = -0.3                 # e.g. a gate verdict wrote it directly
    pf.apply_reading(t, detected=True, recall=0.95)
    assert t.presence.withdrawn and t.presence.p < 0.01


# ------------------------------------------------------------ storey chooser

def _floor(free_m: float) -> Costmap2D:
    cm = Costmap2D(resolution=0.1, size_m=20.0)
    n = int(free_m / 0.1)
    c = cm.grid.shape[0] // 2
    cm.grid[c - n // 2:c + n // 2, c - n // 2:c + n // 2] = FREE
    return cm


def _belief(chooser: str) -> StoreyBelief:
    cfg = SimpleNamespace(storey_anchor_weight=0.8, storey_detect_prob=0.85,
                          storey_switch_ratio=1.8, storey_cover_radius_m=2.0,
                          storey_block_m=0.5, storey_chooser=chooser)
    return StoreyBelief(cfg, new_level_m=1.8, stats={})


LAYERS = {0: (0.16, _floor(10.0)), 1: (3.16, _floor(10.0))}


def test_belief_is_the_default_and_unknown_choosers_are_refused():
    assert _belief("belief").chooser == "belief"
    assert _belief("llm").chooser == "llm"
    with pytest.raises(ValueError):
        _belief("vlm")


def test_semantic_chooser_ignores_the_target_tracks():
    b = _belief("semantic")
    # A remembered target on storey 1 would pull the evidence chooser up at once;
    # the semantic one sees only the surfaces' mass (storey 0 holds twice as much).
    post = b.posterior(LAYERS, [(3.9, 0.82)], current_key=0, semantic={0: 10.0, 1: 5.0})
    assert post["anchor"] == {0: 1.0, 1: 0.5}
    assert post["mass"] == {0: 10.0, 1: 5.0}
    assert b.decide(3, LAYERS, [(3.9, 0.82)], current_key=0, semantic={0: 10.0, 1: 5.0}) is None
    assert b.log[-1]["mass"] == {"0": 10.0, "1": 5.0}


def test_semantic_chooser_sends_the_agent_to_a_storey_rich_in_affordances():
    b = _belief("semantic")
    assert b.decide(3, LAYERS, [], current_key=1, semantic={0: 10.0, 1: 0.5}) == 0


def test_oracle_chooser_asks_for_the_true_storey_and_never_leaves_it():
    b = _belief("oracle")
    b.oracle_y = 3.9
    assert b.decide(1, LAYERS, [(0.9, 0.82)], current_key=0) == 1
    assert b.decide(2, LAYERS, [(0.9, 0.82)], current_key=1) is None


def test_oracle_without_a_height_falls_back_to_the_evidence():
    b = _belief("oracle")
    assert b.decide(1, LAYERS, [(3.9, 0.82)], current_key=0) == 1


# ------------------------------------------------------------ return scenario

class _Env:
    def __init__(self, prior):
        self._prior = np.asarray(prior, float)
        self.in_view = False
        self.returned = 0

    def prior_position(self):
        return self._prior

    def position_in_view(self, frame, position):
        return self.in_view

    def return_target(self, block_m=0.25):
        self.returned += 1
        return True


class _Layer:
    def __init__(self, tracks):
        self._tracks = tracks

    def tracks(self):
        return self._tracks

    def center_of(self, track):
        return track.c


def _cfg_return():
    return SimpleNamespace(
        ycb=SimpleNamespace(return_track_radius_m=1.0, return_block_m=0.25),
        scene_graph=SimpleNamespace(presence=SimpleNamespace(min_presence=0.45,
                                                             max_identity_rejections=2)))


def _prior_track(p, c=(1.0, 0.9, 2.0), label="bowl"):
    return SimpleNamespace(label=label, from_prior=True, c=np.asarray(c, float),
                           presence=SimpleNamespace(p=p), identity_rejections=0,
                           failed_attempts=0)


def test_the_object_returns_only_once_given_up_and_out_of_view():
    from osg.eval.return_scenario import ReturnTrigger

    env = _Env((1.2, 0.9, 2.1))
    t = _prior_track(0.82)
    agent = SimpleNamespace(object_layer=_Layer([t, _prior_track(0.9, label="mug")]))
    trig = ReturnTrigger(_cfg_return(), env, "bowl")
    trig.step(agent, None, 10)
    assert env.returned == 0 and trig.armed_at is None
    t.presence.p = 0.3
    env.in_view = True
    trig.step(agent, None, 11)
    assert env.returned == 0 and trig.armed_at == 11      # given up, but in view
    env.in_view = False
    trig.step(agent, None, 12)
    trig.step(agent, None, 13)
    assert env.returned == 1 and trig.done
    assert trig.summary() == {"armed_at": 11, "prior_tracks_near": 1}


def test_no_return_when_the_map_never_held_it_there():
    from osg.eval.return_scenario import ReturnTrigger

    env = _Env((1.2, 0.9, 2.1))
    far = _prior_track(0.1, c=(5.0, 0.9, 5.0))
    trig = ReturnTrigger(_cfg_return(), env, "bowl")
    trig.step(SimpleNamespace(object_layer=_Layer([far])), None, 5)
    assert env.returned == 0 and not trig.done


# ------------------------------------------------------------- monotone recall

def test_monotone_fit_never_lets_recall_rise_with_range():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    fit = importlib.import_module("fit_recall_model")
    rng = np.random.default_rng(0)
    n = 3000
    la, d, c = rng.uniform(7, 11, n), rng.uniform(0.5, 6, n), rng.uniform(0.2, 1, n)
    X = np.c_[np.ones(n), la, d, c]
    # Labels built the wrong way round, as the logged run's were.
    y = (rng.random(n) < 1 / (1 + np.exp(-(-3 + 0.3 * la + 0.6 * d - 2 * c)))).astype(float)
    free = fit.fit_logistic(X, y)
    mono = fit.fit_monotone(X, y)
    assert free[2] > 0 and free[3] < 0
    assert mono[2] <= 0 and mono[3] >= 0 and mono[1] >= 0
    # Data that already obeys the signs is fitted exactly as before.
    y_ok = (rng.random(n) < 1 / (1 + np.exp(-(-6 + 0.8 * la - 0.5 * d + 1.0 * c)))).astype(float)
    assert np.allclose(fit.fit_monotone(X, y_ok), fit.fit_logistic(X, y_ok))


# ---------------------------------------------------------------- llm chooser

class _Client:
    def __init__(self, index):
        self.index, self.users = index, []

    def chat(self, system, user, temperature=0.1):
        self.users.append(user)
        return {"Index": str(self.index), "Reason": "kitchen downstairs"}


def test_llm_chooser_stays_until_asked_then_goes_where_the_model_says():
    from osg.exploration.strategy import ExplorationStrategy

    b = _belief("llm")
    holder = SimpleNamespace(stats={}, storey_belief=b)
    client = _Client(index=1)                     # "Floor 1" = the lowest storey
    planner = SimpleNamespace(client=client, ask_every_steps=60, min_steps_on_floor=100,
                              floor_prior=None, kg=None)
    track = SimpleNamespace(label="sofa", n_obs=3, c=np.array([0.0, 0.5, 0.0]))
    target_track = SimpleNamespace(label="bowl", n_obs=9, c=np.array([0.0, 3.6, 0.0]))
    world = SimpleNamespace(
        storeys=LAYERS, target="bowl",
        scene_graph=SimpleNamespace(rooms={}),
        object_layer=SimpleNamespace(tracks=lambda: [track, target_track], center_of=lambda t: t.c))
    holder._ask_storey_llm = lambda *a: ExplorationStrategy._ask_storey_llm(holder, *a)
    ExplorationStrategy.attach_storey_llm(holder, planner)
    holder._llm_world = world
    assert b.decide(5, LAYERS, [(3.9, 0.82)], current_key=1) is None     # too soon on this storey
    assert client.users == []
    assert b.decide(120, LAYERS, [(3.9, 0.82)], current_key=1) == 0      # asked: go down
    assert "sofa" in client.users[0] and "bowl" not in client.users[0].split("containing objects")[1]
    assert b.log[-1]["llm"]["key"] == 0
    assert b.decide(130, LAYERS, [], current_key=1) == 0                  # held until asked again
    assert len(client.users) == 1


# ------------------------------------------------------ memory across episodes

def test_withdrawal_survives_a_snapshot_round_trip():
    from osg.graph.map_store import _track_from_record, _track_record_base

    rec = {"presence": {"log_odds": -6.0, "withdrawn": True}}
    p = rec["presence"]
    st = PresenceState(log_odds=p["log_odds"], withdrawn=bool(p.get("withdrawn", False)))
    assert st.withdrawn
    # The writer adds the key only for a withdrawn track, so every other
    # snapshot is byte-identical to what it was.
    import inspect
    src = inspect.getsource(_track_record_base)
    assert '"withdrawn": True' in src and "if getattr(track.presence, \"withdrawn\", False)" in src
    assert "withdrawn=bool(p.get(\"withdrawn\", False))" in inspect.getsource(_track_from_record)


def test_the_static_episode_reads_the_memory_its_moved_partner_left():
    from osg.eval.prior_map import _partner_tag, episode_map_root

    ep = SimpleNamespace(episode_id="00800-TEEsavR23oF__static__50002__s0")
    assert _partner_tag(ep) == "00800-TEEsavR23oF__cross_anchor_01__50002__s0"
    cfg = SimpleNamespace(ycb=SimpleNamespace(map_in_by_episode="/m/RS1"))
    assert episode_map_root(cfg, ep) == "/m/RS1/00800-TEEsavR23oF__cross_anchor_01__50002__s0"
    assert episode_map_root(SimpleNamespace(ycb=SimpleNamespace(map_in_by_episode="")), ep) is None


def test_missed_in_mapping_demotes_only_the_true_targets_prior_tracks():
    from osg.eval.prior_map import demote_prior_target

    def tr(label, c, prior=True, lo=1.5):
        return SimpleNamespace(label=label, from_prior=prior, c=np.asarray(c, float),
                               presence=PresenceState(log_odds=lo))
    near = tr("bowl", (1.0, 0.9, 2.0))
    lower = tr("bowl", (1.2, 0.9, 2.2), lo=-3.0)
    far = tr("bowl", (6.0, 0.9, 2.0))
    upstairs = tr("bowl", (1.0, 3.9, 2.0))
    live = tr("bowl", (1.0, 0.9, 2.0), prior=False)
    other = tr("mug", (1.0, 0.9, 2.0))
    layer = SimpleNamespace(tracks=lambda: [near, lower, far, upstairs, live, other],
                            center_of=lambda t: t.c)
    n = demote_prior_target(SimpleNamespace(object_layer=layer), "bowl", (1.1, 0.9, 2.1), 0.40)
    assert n == 2
    assert abs(near.presence.p - 0.40) < 1e-6 and lower.presence.log_odds == -3.0
    assert far.presence.p > 0.8 and upstairs.presence.p > 0.8 and live.presence.p > 0.8 and other.presence.p > 0.8


# ------------------------------------------- refuted storey evidence lapses (H2')

def _lapse_belief(eta: float) -> StoreyBelief:
    b = _belief("belief")
    b.cfg.storey_refute_discount = eta
    return b


def test_off_by_default_a_refutation_changes_nothing():
    b0, b = _belief("belief"), _lapse_belief(0.0)
    tracks = [(3.9, 0.9, False)]
    assert b.posterior(LAYERS, tracks, 0, refuted=[3.9])["P"] == b0.posterior(LAYERS, [(3.9, 0.9)], 0)["P"]


def test_a_refutation_discounts_unseen_tracks_on_its_storey_only():
    b = _lapse_belief(0.3)
    post = b.posterior(LAYERS, [(3.9, 0.9, False), (0.5, 0.5, False)], 0, refuted=[3.7])
    assert post["anchor"][1] == pytest.approx(0.27)       # 0.9 * 0.3
    assert post["anchor"][0] == pytest.approx(0.5)        # storey 0 has no refutation
    assert post["refuted"] == {0: 0, 1: 1}
    two = b.posterior(LAYERS, [(3.9, 0.9, False)], 0, refuted=[3.7, 3.8])
    assert two["anchor"][1] == pytest.approx(0.9 * 0.09)  # eta ** r


def test_a_track_seen_this_episode_is_not_discounted():
    b = _lapse_belief(0.3)
    post = b.posterior(LAYERS, [(3.9, 0.9, True)], 0, refuted=[3.7])
    assert post["anchor"][1] == pytest.approx(0.9)


def test_lapse_releases_the_agent_from_a_refuted_storey():
    """Stranding: an unseen twin upstairs keeps asking for storey 1 after the
    remembered pose there was refuted twice (a failed stop, then the track
    withdrawn by misses); with eta the agent stays put."""
    tracks = [(3.9, 0.9, False)]
    refuted = [3.7, 3.8]
    assert _lapse_belief(0.0).decide(5, LAYERS, tracks, current_key=0, refuted=refuted) == 1
    assert _lapse_belief(0.3).decide(5, LAYERS, tracks, current_key=0, refuted=refuted) is None


def test_target_tracks_reports_refutations_only_when_asked():
    from osg.exploration.storey_belief import target_tracks

    gone = _prior_track(0.2, c=(1.0, 3.9, 2.0))
    gone.presence.n_missed = 3                       # withdrawn by misses
    stopped = _prior_track(0.9, c=(2.0, 3.8, 2.0))
    stopped.failed_attempts = 1                      # a failed stop
    never = _prior_track(0.3, c=(3.0, 0.5, 2.0))
    never.presence.n_missed = 0                      # low but never looked at
    twin = _prior_track(0.9, c=(4.0, 3.9, 2.0))
    twin.seen_live = True
    layer = _Layer([gone, stopped, never, twin])
    assert target_tracks(layer, "bowl") == [(3.9, pytest.approx(0.2)), (0.5, pytest.approx(0.3)),
                                            (3.9, pytest.approx(0.9))]
    lapse = {"bar": 0.45}
    out = target_tracks(layer, "bowl", lapse=lapse)
    assert sorted(lapse["refuted"]) == [3.8, 3.9]
    assert [t[2] for t in out] == [False, False, True]


# ---------------------------------- H1 control: absence on arrival is a miss too

def test_frozen_misses_take_no_reading_on_arrival():
    from osg.verification.absence import AbsenceSensor

    cfg = SimpleNamespace(verification=SimpleNamespace(
        absence_on_arrival=True, absence_max_range_m=0.0, detector_absence_recall=0.8,
        absence_requires_expectation=False, abandon_below_p=0.45))
    stats = {}
    sensor = AbsenceSensor(cfg, profiler=None, stats=stats)
    t = SimpleNamespace(presence=PresenceState(log_odds=1.5), absence_arrivals=0, identity_rejections=0)
    assert sensor.observe(t, "bowl", None, PresenceFilter(freeze_misses=True), 0, "test") is None
    assert t.absence_arrivals == 0 and t.presence.log_odds == 1.5
    assert stats == {"absence_frozen": 1}
    verdict = sensor.observe(t, "bowl", None, PresenceFilter(), 0, "test")
    assert verdict is not None and t.absence_arrivals == 1 and t.presence.log_odds < 1.5


# ---------------------------------- advisor 1.3(b): an empty arrival is final

def test_an_empty_arrival_withdraws_under_miss_is_final():
    from osg.verification.absence import AbsenceSensor

    cfg = SimpleNamespace(verification=SimpleNamespace(
        absence_on_arrival=True, absence_max_range_m=0.0, detector_absence_recall=0.8,
        absence_requires_expectation=False, abandon_below_p=0.45))
    sensor = AbsenceSensor(cfg, profiler=None, stats={})
    t = SimpleNamespace(presence=PresenceState(log_odds=3.0), absence_arrivals=0, identity_rejections=0)
    pf = PresenceFilter(miss_is_final=True)
    verdict = sensor.observe(t, "bowl", None, pf, 0, "test")
    assert t.presence.withdrawn and t.presence.log_odds == -pf.l_clamp
    assert verdict is not None and verdict.abandon and pf.n_withdrawn == 1
