#!/usr/bin/env python3
"""Did the map get corrected? Benchmark v2 scored on the map an episode ends with, not on
where the agent stopped: when the target was moved, how did the prior map's track at the OLD
pose stop being believed, and is the NEW pose in the map; when it was not moved, does the map
keep it.

Read from each episode record and the pass-1 map, no simulator:
  pass-1 map         does the prior map hold a target-labelled track at the old pose?
  `presence_events`  the first time each track's presence p fell below 0.1 (`NavAgent`)
  `goal_commit_log`  each commit's step, track and centre
  attempts           each STOP's step and success (`authored_layout.object_distance`)
  `target_tracks`    every non-blacklisted track of the label at the end, with p
A track is AT a pose within 1 m horizontally and 1 m in height (the success rule's radius and
storey tolerance), and BELIEVED at p >= 0.5 (`eval.metrics.STALE_P`).

How the old pose stopped being believed matters, because one of the ways is not the agent's
own inference. In this order, the first that applies:
  not held     the pass-1 map has no track of the label there
  believed     some track there is still believed at the end: the map is still wrong (an
               object is often several fragments, and the pose stands while any one does)
  evidence     the agent's own observations: a track's presence fell below 0.1 before any failed
               stop there, or ended under 0.5 without one (looked where it should be, missed it)
  failed stop  the agent stopped there, the attempt failed, and the attempt protocol drove the
               belief under the bar and disabled the place (`eval.attempts`): the success
               rule's feedback, which DualMap's three-attempt protocol also gives
  removed      gone from the end-of-episode map with neither: a verifier or the STOP gate
               struck it off (blacklisted tracks are not in `target_tracks`)
The same causes apply to an unmoved target's own pose, where anything but `believed` is a false
retirement. Moved = classes same_floor / upward / downward (`same_floor_near`, a move under
1 m, is not).

Calibration takes one sample per pose the map ends with a track at, its belief there being the
most believed fragment's p: true at the new pose and at an unmoved pose, false at a vacated one.
Tracks of the label at neither pose are the detector's false positives; presence says nothing
about identity, so they are counted, not scored.

    python scripts/analyze_map_revision.py --root outputs/mfv2 --maps outputs/maps_v2_osg
    python scripts/analyze_map_revision.py --root <bundle>/benchmark_v2/runs \\
        --maps <bundle>/benchmark_v2/inputs/prior_maps/maps_v2_osg
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_mfv2 import FINAL, episodes  # noqa: E402
from analyze_multifloor import attempts_of, relocation_class, scored  # noqa: E402

AT_M = 1.0          # horizontal radius: the success rule's
AT_DY_M = 1.0       # height tolerance: the success rule's storey tolerance
BELIEVED_P = 0.5    # eval.metrics.STALE_P
MOVED = ("same_floor", "upward", "downward")
FATES = ("evidence", "failed stop", "removed", "believed", "not held")
DEFAULT_ARMS = (FINAL, "osg_vet_live_no_presence", "osg_vet_live_no_gate", "osg_vet_live_no_vlm")


def at(c: Sequence[float], pose: Sequence[float]) -> bool:
    return math.hypot(c[0] - pose[0], c[2] - pose[2]) <= AT_M and abs(c[1] - pose[1]) <= AT_DY_M


class PriorMaps:
    def __init__(self, root: Path):
        self.root, self.cache = root, {}

    def held_at(self, scene: str, label: str, pose: Sequence[float]) -> bool:
        if scene not in self.cache:
            p = self.root / f"{scene}.json"
            self.cache[scene] = json.loads(p.read_text())["tracks"] if p.is_file() else None
        tracks = self.cache[scene]
        if tracks is None:
            raise FileNotFoundError(f"no pass-1 map for {scene} under {self.root}")
        return any(t["label"].lower() == label and not t.get("blacklisted") and at(t["center"], pose)
                   for t in tracks)


def fate(e: Dict[str, Any], pose: Sequence[float], label: str, maps: PriorMaps) -> Dict[str, Any]:
    """What happened to the map's belief at `pose` over the episode."""
    tracks = [t for t in e.get("target_tracks") or [] if str(t.get("label", "")).lower() == label]
    here = [t for t in tracks if at(t["center"], pose)]
    events = sorted(int(v["step"]) for v in e.get("presence_events") or []
                    if str(v.get("label", "")).lower() == label and at(v["center"], pose))
    log = [g for g in e.get("goal_commit_log") or [] if g.get("center")]
    failed_here = []
    for a in attempts_of(e):
        if a.get("success"):
            continue
        before = [g for g in log if int(g.get("step", 0)) <= int(a["step"])]
        named = before[-1]["center"] if before else None
        if (named is not None and at(named, pose)) or at(a["position"], pose):
            failed_here.append(int(a["step"]))
    committed = [int(g.get("step", 0)) for g in log if at(g["center"], pose)]
    held = maps.held_at(e["scene"], label, pose) or bool(here) or bool(events)
    # A pose is believed while ANY track there is: an object is often several fragments, and one
    # struck off while another stands leaves the map claiming the object is there.
    if not held:
        f = "not held"
    elif any(t["p"] >= BELIEVED_P for t in here):
        f = "believed"
    elif events and (not failed_here or events[0] <= failed_here[0]):
        f = "evidence"
    elif failed_here:
        f = "failed stop"
    elif here:
        f = "evidence"      # under the bar at the end, never stopped at: misses short of 0.1
    else:
        f = "removed"
    return {"fate": f, "committed": min(committed) if committed else None,
            "event": events[0] if events else None,
            "p": max((float(t["p"]) for t in here), default=None)}


def episode(e: Dict[str, Any], maps: PriorMaps) -> Optional[Dict[str, Any]]:
    lay = e.get("authored_layout") or {}
    target = lay.get("target_position")
    if target is None:
        return None
    label = str(e.get("target", "")).lower()
    moved = relocation_class(lay) in MOVED
    prior = lay.get("prior_position") or target
    tracks = [t for t in e.get("target_tracks") or [] if str(t.get("label", "")).lower() == label]
    new = [t for t in tracks if at(t["center"], target)]
    p_new = max((float(t["p"]) for t in new), default=None)
    row = {"moved": moved, "ok": bool(scored(e)["success"]),
           "new_believed": p_new is not None and p_new >= BELIEVED_P}
    # One calibration sample per pose the map holds a track at: its belief there is the most
    # believed fragment's p (fragments are one object, not independent claims).
    if moved:
        old = fate(e, prior, label, maps)
        row.update(old=old["fate"], committed_old=old["committed"], event_old=old["event"])
        calib = ([(old["p"], 0)] if old["p"] is not None else []) + ([(p_new, 1)] if p_new is not None else [])
    else:
        here = fate(e, target, label, maps)
        row.update(here=here["fate"])
        calib = [(here["p"], 1)] if here["p"] is not None else []
    row["calib"] = calib
    row["elsewhere"] = [float(t["p"]) for t in tracks
                        if not at(t["center"], target) and not at(t["center"], prior)]
    row["stops"] = stops(e, moved)
    return row


def stops(e: Dict[str, Any], moved: bool) -> List[Dict[str, Any]]:
    """Every STOP with the commit it was made for: was that a prior-map track not seen live
    when committed (the `stop_at_stale_anchor_once` gamble: a silent arrival at such a track
    STOPs rather than asking the absence sensor), or a track the agent had seen?"""
    log = [g for g in e.get("goal_commit_log") or [] if g.get("center")]
    out = []
    for a in attempts_of(e):
        before = [g for g in log if int(g.get("step", 0)) <= int(a["step"])]
        g = before[-1] if before else None
        out.append({"moved": moved, "ok": bool(a.get("success")), "attempt": int(a.get("attempt", 0)),
                    "unseen_prior": bool(g and g.get("prior") and not g.get("seen_live"))})
    return out


def pct(k: int, n: int) -> str:
    return f"{k:3d}/{n:<3d} {100.0 * k / n:5.1f}%" if n else "    -      "


def report(arm: str, rows: List[Dict[str, Any]]) -> None:
    mv = [r for r in rows if r["moved"]]
    un = [r for r in rows if not r["moved"]]
    print(f"\n== {arm}: {len(rows)} episodes, {len(mv)} with the target moved more than {AT_M:.0f} m")
    print("  MOVED: the old pose, by how it stopped being believed      (episode success in each)")
    for k in FATES:
        sub = [r for r in mv if r["old"] == k]
        if sub:
            print(f"    {k:12s} {pct(len(sub), len(mv))}   new pose in the map {pct(sum(r['new_believed'] for r in sub), len(sub))}"
                  f"   success {pct(sum(r['ok'] for r in sub), len(sub))}")
    held = [r for r in mv if r["old"] != "not held"]
    by_agent = [r for r in held if r["old"] in ("evidence", "removed")]
    print(f"    held by the prior map {pct(len(held), len(mv))}; of those, revised by the agent's own "
          f"perception (evidence + removed) {pct(len(by_agent), len(held))}, by a failed stop "
          f"{pct(sum(r['old'] == 'failed stop' for r in held), len(held))}, still believed "
          f"{pct(sum(r['old'] == 'believed' for r in held), len(held))}")
    went = [r for r in held if r["committed_old"] is not None]
    lag = sorted(r["event_old"] - r["committed_old"] for r in went
                 if r["old"] == "evidence" and r["event_old"] is not None)
    print(f"    committed to the old pose {pct(len(went), len(held))}; of those retired by evidence "
          f"{pct(sum(r['old'] == 'evidence' for r in went), len(went))}"
          + (f", p < 0.1 a median {lag[len(lag) // 2]} steps after the commit" if lag else ""))
    print(f"    the new pose believed at the end {pct(sum(r['new_believed'] for r in mv), len(mv))}; "
          f"map corrected (old not believed, new believed) "
          f"{pct(sum(r['new_believed'] and r['old'] not in ('believed', 'not held') for r in mv), len(mv))}")
    print("  NOT MOVED: the object's pose")
    for k in FATES:
        sub = [r for r in un if r["here"] == k]
        if sub:
            print(f"    {k:12s} {pct(len(sub), len(un))}   success {pct(sum(r['ok'] for r in sub), len(sub))}")
    pairs = [p for r in rows for p in r["calib"]]
    if pairs:
        edges = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]
        ece = 0.0
        print(f"  calibration, {len(pairs)} end-of-episode tracks at an old or new pose "
              f"({sum(y for _, y in pairs)} where the object is):")
        for lo, hi in zip(edges, edges[1:]):
            b = [(p, y) for p, y in pairs if lo <= p < hi]
            if b:
                conf = sum(p for p, _ in b) / len(b)
                acc = sum(y for _, y in b) / len(b)
                ece += len(b) / len(pairs) * abs(acc - conf)
                print(f"    p [{lo:.1f}, {min(hi, 1.0):.1f}): {len(b):4d} tracks, mean p {conf:.2f}, object there {acc:.2f}")
        # Calibration alone flatters a belief that never moves (every p at the reload's 0.82
        # is "calibrated" when ~80% of poses are right); AUROC asks whether p separates them.
        pos = [p for p, y in pairs if y]
        neg = [p for p, y in pairs if not y]
        auc = (sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))
               if pos and neg else float("nan"))
        print(f"    expected calibration error {ece:.3f}; AUROC object-there vs vacated {auc:.3f} "
              f"(mean p {sum(pos) / max(len(pos), 1):.2f} vs {sum(neg) / max(len(neg), 1):.2f})")
    st = [s for r in rows for s in r["stops"]]
    if st:
        print("  STOPs, by what they were committed to (unseen prior = a prior-map track not seen live)")
        for moved_ in (True, False):
            for unseen in (True, False):
                sub = [s for s in st if s["moved"] == moved_ and s["unseen_prior"] == unseen]
                if sub:
                    print(f"    {'moved  ' if moved_ else 'unmoved'} {'unseen prior' if unseen else 'seen        '} "
                          f"{len(sub):4d} stops, scored {pct(sum(s['ok'] for s in sub), len(sub))}")
        gamble_wins = sum(1 for r in rows if any(s["ok"] and s["unseen_prior"] for s in r["stops"]))
        print(f"    episodes won by a stop on an unseen prior track: {gamble_wins}/{len(rows)}")
    els = sorted(p for r in rows for p in r["elsewhere"])
    if els:
        print(f"  elsewhere: {len(els)} tracks of the label at neither pose (false positives), "
              f"median p {els[len(els) // 2]:.2f}, {sum(p >= BELIEVED_P for p in els)} believed")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="campaign root holding <arm>_s<seed>/")
    ap.add_argument("--maps", type=Path, required=True, help="the pass-1 scene graphs (maps_v2_osg)")
    ap.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    args = ap.parse_args(argv)
    maps = PriorMaps(args.maps)
    for arm in args.arms:
        rows = [r for r in (episode(e, maps) for e in episodes(args.root, arm).values()) if r]
        if not rows:
            print(f"\n== {arm}: no episodes under {args.root}")
            continue
        report(arm, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
