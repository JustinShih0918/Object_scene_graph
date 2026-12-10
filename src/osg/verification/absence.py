"""Arriving and finding nothing is an observation. C5.

Walking to where the map said an object was, finding nothing, and stopping there
is how a stale map turns a success into a confident failure -- and, worse, it
teaches the map nothing, so the next episode makes the same trip. DualMap papers
over this with a per-query ignore list discarded when the query ends. The map
never learns.

One sensor answers the question: the detector's silence over a whole approach,
at r = 0.8 (6790 logged expectations give 0.812 in the regime the visibility
gate admits), applied only where a detection was expected. Writing presence as a
Bayes filter is what lets that one reading carry weight without any fusion code.

There used to be a second one, a VLM asked about a zoomed crop of the target's
footprint (r = 0.9, q = 0.2, 17/20 on real present/absent cases). It was removed
(2026-11): on the multi-floor set the arm without it scored 136 = 136 over three
seeds with no discordant episode, on the single-floor set 52.8% = 52.8% with five
calls in 53 episodes, and the hosted model it called had been answering HTTP 410
for days before anyone noticed -- the reading it would have given was never the
one that decided an episode.

Two things this deliberately does NOT do, each of them a mistake that was made
and measured:

  The detector's silence only counts where a detection was EXPECTED -- in
  frustum, in range, big enough, unoccluded. An unexpected miss says something
  about the view, not about the world.

  Abandoning does not BLACKLIST. Blacklisting is absorbing and C1's premise is
  that no state is: the belief carries the information and `min_presence` keeps a
  disbelieved track out of the candidate list until evidence brings it back.
  Measured cost of getting this wrong: on a CORRECT map the agent abandoned the
  bowl, wandered, and finished the episode standing 0.088 m from the goal --
  inside the success radius -- unable to stop, because the only track that could
  have been the answer had been struck off for good.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class AbsenceVerdict:
    """The outcome of one arrival reading.

    `abandon=False` still carries a reading that was applied -- the belief moved,
    the agent simply still believes enough to stop. The caller reads `abandon`
    and nothing else; `p` and `event` are for the record.
    """

    abandon: bool
    p: float
    event: Optional[dict] = None


class AbsenceSensor:
    def __init__(self, cfg, profiler, stats: dict) -> None:
        self.cfg = cfg.verification
        self.profiler = profiler
        self.stats = stats

    def observe(
        self, track, target: str, frame, presence_filter,
        scan_expected: int, reason: str,
    ) -> Optional[AbsenceVerdict]:
        """Apply the arrival as evidence. None means no reading was taken.

        None and `abandon=False` are both "let the stop stand"; they differ in
        whether the belief moved, which is what the record needs to distinguish.
        """
        vc = self.cfg
        if not vc.absence_on_arrival or presence_filter is None or track is None:
            return None
        if getattr(presence_filter, "freeze_misses", False):
            # The H1 control (`scene_graph.presence.freeze_misses`): an arrival
            # that finds nothing is a miss too -- no reading, no absence_arrival,
            # nothing abandoned. The stop stands, as with presence off.
            self.stats["absence_frozen"] = self.stats.get("absence_frozen", 0) + 1
            return None
        # "I got there and it was gone" requires having GOT THERE.
        #
        # In navmesh mode the follower returns None for arrived-or-unreachable
        # alike, so an unreachable goal ends the approach exactly as an arrival
        # does and a reading is taken from wherever the agent is standing.
        # Measured on 00848: the agent commits at step 1 to a track 0.38 m from
        # the true object, is told the goal is unreachable while still 6.4 m
        # away, takes the reading there at full strength, and the correct track
        # goes 0.82 -> 0.36; the agent never goes near the object again. All six
        # pitcher episodes on that scene are byte-identical.
        if vc.absence_max_range_m > 0.0:
            depth = float(track.ellipsoid.mean_depth_at(frame.T_cw))
            if depth > vc.absence_max_range_m:
                self.stats["absence_too_far"] = self.stats.get("absence_too_far", 0) + 1
                return None
        recall = float(vc.detector_absence_recall)
        # The expectation gate is the detector's precondition: its silence only
        # means something where a detection was likely (frustum, range, apparent
        # size, occlusion -- C1 already answers this).
        if vc.absence_requires_expectation:
            # A sweep that expected to see it at ANY heading has looked at it.
            if scan_expected == 0 and presence_filter.expectation(
                track, frame, center_only=True
            ) is None:
                self.stats["absence_not_expected"] = (
                    self.stats.get("absence_not_expected", 0) + 1
                )
                return None

        p = presence_filter.apply_reading(track, False, recall)
        if getattr(presence_filter, "miss_is_final", False) or getattr(presence_filter, "arrival_policy", ""):
            # `scene_graph.presence.miss_is_final`: the arrival finding nothing
            # is the robot's own miss, so it withdraws the track for the episode.
            # `arrival_policy` (B2 set_aside / B3 explore) withdraws it the same
            # way; B3 then withdraws the label's other prior tracks (nav_agent).
            presence_filter.withdraw(track.presence)
            p = track.presence.p
        # The agent went there and the sensors said no. Whatever happens to the
        # belief from here, the premise "it is where I left it" has been tested
        # and failed once.
        track.absence_arrivals += 1
        self.stats["absence_checks"] = self.stats.get("absence_checks", 0) + 1
        if p >= float(vc.abandon_below_p):
            return AbsenceVerdict(abandon=False, p=p)  # still believed
        self.stats["absence_abandon"] = self.stats.get("absence_abandon", 0) + 1
        # Walking to a mapped pose and not finding the TARGET says something the
        # belief cannot carry, because a false positive is an object that is
        # genuinely there and will be re-detected on the very next keyframe.
        # That is the identity channel, and it is a separate count from p.
        track.identity_rejections += 1
        return AbsenceVerdict(
            abandon=True,
            p=p,
            event={"cause": f"absent_on_arrival:{reason}"},
        )
