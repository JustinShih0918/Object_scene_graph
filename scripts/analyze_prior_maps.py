#!/usr/bin/env python3
"""How right is the pass-1 map an episode inherits? Benchmark v2's prior scene graphs
(`outputs/maps_v2_osg/<scene>.json`) scored against the benchmark's static layout and the
scene's navmesh, before any episode revises them.

  objects   per scene: the static targets with a same-label track within 1 m (coverage), the
            tracks carrying a target's label that are at one of its poses (precision: the rest
            are the detector's false positives, or real objects of that class the benchmark did
            not place -- this scores against the placed ones), and fragments per covered target
  storeys   the map's storeys against the navmesh's: every storey with at least 5% of the
            navigable samples within 0.3 m of its height is real; a map storey with none within
            0.5 m is spurious, a real one with no map storey within 0.5 m is missed
  assigned  for every target-covering track, is its storey (`floor_key`) the object's?

The targets and their poses are read off the static episodes of a campaign run (the episodes
carry the detector's name for each object), the navmesh from `OSG_HM3D_SCENES_DIR`.

    python scripts/analyze_prior_maps.py --maps outputs/maps_v2_osg --runs outputs/mfv2/osg_landing_vet_live_s42
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_multifloor import load, target_floor_y  # noqa: E402

AT_M = 1.0
AT_DY_M = 1.0
STOREY_MATCH_M = 0.5
STOREY_SHARE = 0.05
STOREY_BAND_M = 0.3
N_SAMPLES = 20000


def at(c: Sequence[float], pose: Sequence[float]) -> bool:
    return math.hypot(c[0] - pose[0], c[2] - pose[2]) <= AT_M and abs(c[1] - pose[1]) <= AT_DY_M


def targets(runs: List[Path]) -> Dict[str, Dict[str, List[Tuple[List[float], Optional[float]]]]]:
    """scene -> label -> [(pose, storey height)] from the static episodes."""
    out: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        for e in load(run):
            lay = e.get("authored_layout") or {}
            if str(lay.get("layout_type")) != "static" or lay.get("target_position") is None:
                continue
            pose = lay["target_position"]
            label = str(e["target"]).lower()
            if not any(at(p, pose) for p, _ in out[e["scene"]][label]):
                out[e["scene"]][label].append((pose, target_floor_y(lay)))
    return out


def navmesh_storeys(scene: str, seed: int = 0) -> List[Tuple[float, float]]:
    """(height, share of navigable samples) of every storey of the scene's navmesh."""
    import habitat_sim  # noqa: E402  (only this section needs the simulator)

    root = Path(os.environ.get("OSG_HM3D_SCENES_DIR", "data/versioned_data/hm3d-0.2"))
    mesh = next(iter(sorted(root.glob(f"hm3d/*/{scene}/*.navmesh"))), None)
    if mesh is None:
        raise FileNotFoundError(f"no navmesh for {scene} under {root}")
    pf = habitat_sim.nav.PathFinder()
    pf.load_nav_mesh(str(mesh))
    pf.seed(seed)
    ys = sorted(float(pf.get_random_navigable_point()[1]) for _ in range(N_SAMPLES))
    # Peaks of the height histogram: a storey is a large flat area, a staircase a thin spread.
    bins: Dict[int, int] = defaultdict(int)
    for y in ys:
        bins[round(y / 0.1)] += 1
    peaks = []
    for b in sorted(bins, key=bins.get, reverse=True):
        y = b * 0.1
        if any(abs(y - p) <= STOREY_BAND_M * 2 for p in peaks):
            continue
        share = sum(1 for v in ys if abs(v - y) <= STOREY_BAND_M) / len(ys)
        if share < STOREY_SHARE:
            break
        peaks.append(y)
    out = []
    for y in sorted(peaks):
        band = [v for v in ys if abs(v - y) <= STOREY_BAND_M]
        out.append((sorted(band)[len(band) // 2], len(band) / len(ys)))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", type=Path, required=True, help="the pass-1 scene graphs (maps_v2_osg)")
    ap.add_argument("--runs", type=Path, nargs="+", required=True,
                    help="campaign run dirs whose static episodes name the targets")
    ap.add_argument("--no-navmesh", action="store_true", help="skip the storey section (no habitat_sim)")
    args = ap.parse_args(argv)

    tg = targets(args.runs)
    print("objects: coverage, precision, fragments")
    print(f"{'scene':8s} {'targets':>8s} {'covered':>8s} {'label tracks':>13s} {'at a target':>12s} "
          f"{'precision':>9s} {'fragments':>10s}")
    tot = defaultdict(int)
    assigned = [0, 0]
    floors_of: Dict[str, List[dict]] = {}
    missing = []
    for scene in sorted(tg):
        m = json.loads((args.maps / f"{scene}.json").read_text())
        floors_of[scene] = m.get("floors", [])
        height = {int(f["key"]): float(f["height_y"]) for f in floors_of[scene]}
        tracks = [t for t in m["tracks"] if not t.get("blacklisted")]
        n_t = n_cov = n_lab = n_tp = 0
        frags = []
        for label, poses in tg[scene].items():
            lab = [t for t in tracks if t["label"].lower() == label]
            n_lab += len(lab)
            n_tp += sum(any(at(t["center"], p) for p, _ in poses) for t in lab)
            for pose, storey_y in poses:
                n_t += 1
                here = [t for t in lab if at(t["center"], pose)]
                if here:
                    n_cov += 1
                    frags.append(len(here))
                    for t in here:
                        fk = t.get("floor_key")
                        if storey_y is not None and fk is not None and int(fk) in height:
                            assigned[1] += 1
                            assigned[0] += abs(height[int(fk)] - storey_y) <= STOREY_MATCH_M
                else:
                    missing.append(f"{scene[:5]} {label}")
        for k, v in (("t", n_t), ("cov", n_cov), ("lab", n_lab), ("tp", n_tp), ("frag", sum(frags)),
                     ("nfrag", len(frags))):
            tot[k] += v
        print(f"{scene[:8]:8s} {n_t:8d} {n_cov:8d} {n_lab:13d} {n_tp:12d} "
              f"{n_tp / max(n_lab, 1):9.2f} {sum(frags) / max(len(frags), 1):10.2f}")
    print(f"{'all':8s} {tot['t']:8d} {tot['cov']:8d} {tot['lab']:13d} {tot['tp']:12d} "
          f"{tot['tp'] / max(tot['lab'], 1):9.2f} {tot['frag'] / max(tot['nfrag'], 1):10.2f}")
    print(f"not covered: {', '.join(missing) or 'none'}")
    print(f"target-covering tracks on the object's storey: {assigned[0]}/{assigned[1]}")

    if args.no_navmesh:
        return 0
    print("\nstoreys: map vs navmesh (height m, share of navigable samples)")
    agg = defaultdict(int)
    errs = []
    for scene in sorted(floors_of):
        gt = navmesh_storeys(scene)
        mp = sorted(float(f["height_y"]) for f in floors_of[scene])
        matched = [(y, min(gt, key=lambda g: abs(g[0] - y))) for y in mp]
        spurious = [y for y, g in matched if abs(g[0] - y) > STOREY_MATCH_M]
        missed = [g for g in gt if all(abs(g[0] - y) > STOREY_MATCH_M for y in mp)]
        errs += [abs(g[0] - y) for y, g in matched if abs(g[0] - y) <= STOREY_MATCH_M]
        agg["gt"] += len(gt)
        agg["map"] += len(mp)
        agg["spurious"] += len(spurious)
        agg["missed"] += len(missed)
        print(f"  {scene[:5]}  navmesh {[(round(y, 2), round(s, 2)) for y, s in gt]}  map {[round(y, 2) for y in mp]}"
              f"  spurious {[round(y, 2) for y in spurious]}  missed {[round(y, 2) for y, _ in missed]}")
    print(f"  storeys: navmesh {agg['gt']}, map {agg['map']}, spurious {agg['spurious']}, missed {agg['missed']}; "
          f"height error of the matched {len(errs)}: median {sorted(errs)[len(errs) // 2]:.2f} m, "
          f"max {max(errs):.2f} m" if errs else "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
