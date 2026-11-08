#!/usr/bin/env python3
"""Static-map baselines on Benchmark v2 (the multi-floor moved-object set), with oracle navigation.

The DualMap-release protocol (`static_map_nav.py`) carried over to five multi-storey scenes: a
method maps the STATIC layout offline, answers each episode's query with a ranking of its objects,
and is then driven to its best candidates. Only the map and the ranking differ between rows.

Navigation here is the simulator's own: each candidate is snapped to the nearest navigable point
(`PathFinder.snap_point`) and reached along the geodesic shortest path from the episode's start,
stairs included -- what a perfect controller would do. That is generous to every static map (the
online agents climb with their own sensors), so a row here bounds what its map can give, not what
a robot running it would score.

Per episode, up to three attempts, each at the best-ranked candidate more than 1 m horizontally
(and within a storey, 1 m in height) from every candidate already tried -- a map's objects are
often fragments of one thing. A candidate with no path uses its attempt up. An attempt succeeds by
Benchmark v2's rule (`docs/BENCHMARK_V2.md`): its stop within 1.0 m of the object horizontally and
on the object's storey (stop floor height within 1.0 m of the object's storey floor).

Map sources, one per --map NAME=SOURCE:
  mdsg:<dir>            MD-SG's own pass-1 scene graphs (`outputs/maps_v2_osg/<scene>.json`): the
                        target-labelled tracks ranked as the agent ranks them (presence, then
                        evidence) -- MD-SG's prior map with its online revision switched off
  rankings:<pattern>    a `rankings.json` per scene (`{scene}` in the pattern), the interface
                        `scripts/baselines/README.md` describes: centres in the sequence's `pose.txt`
                        frame, z up, = (x, -z, y) of Habitat's -- Benchmark v2's pass-1 sequences
                        (`render_pass1_v2.py`) use the DualMap release's convention

The episodes are read off a Benchmark v2 run (any arm: the layouts, starts and targets are the
benchmark's), and every row is paired with that run's own outcome per episode.

    python scripts/baselines/static_map_v2.py \\
        --episodes outputs/mfv2/osg_landing_vet_live_s42 outputs/mfv2/osg_landing_vet_live_s43 \\
                   outputs/mfv2/osg_landing_vet_live_s44 \\
        --map 'MD-SG prior map=mdsg:outputs/maps_v2_osg'
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyze_multifloor import load, relocation_class, scored  # noqa: E402

SUCCESS_M = 1.0
FLOOR_DY_M = 1.0
DEDUP_M = 1.0
ATTEMPTS = 3


def sys_to_hab(v: Sequence[float]) -> List[float]:
    """The release's world, (x, -z, y) of Habitat's, back to Habitat's."""
    x, y, z = (float(a) for a in v)
    return [x, z, -y]


def hdist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[2] - b[2])


class Navmesh:
    """One PathFinder per scene, loaded from the HM3D navmesh: no renderer, no GPU."""

    def __init__(self):
        self.cache = {}

    def get(self, scene_mesh: str):
        import habitat_sim

        if scene_mesh not in self.cache:
            mesh = Path(scene_mesh)
            nav = mesh.with_name(mesh.name.replace(".glb", ".navmesh"))
            if not nav.is_file():
                root = Path(os.environ.get("OSG_HM3D_SCENES_DIR", ""))
                hits = sorted(root.glob(f"hm3d/*/{mesh.parent.name}/*.navmesh"))
                nav = hits[0] if hits else nav
            pf = habitat_sim.nav.PathFinder()
            if not pf.load_nav_mesh(str(nav)):
                raise FileNotFoundError(f"cannot load navmesh {nav}")
            self.cache[scene_mesh] = pf
        return self.cache[scene_mesh]

    @staticmethod
    def geodesic(pf, a, b) -> float:
        import habitat_sim

        p = habitat_sim.ShortestPath()
        p.requested_start = np.asarray(a, dtype=np.float32)
        p.requested_end = np.asarray(b, dtype=np.float32)
        return float(p.geodesic_distance) if pf.find_path(p) else math.inf


def mdsg_candidates(maps: Path, scene: str, label: str, cache: dict) -> List[List[float]]:
    if scene not in cache:
        cache[scene] = json.loads((maps / f"{scene}.json").read_text())["tracks"]
    key = label.lower().replace(" ", "_")
    tracks = [t for t in cache[scene]
              if not t.get("blacklisted") and str(t["label"]).lower().replace(" ", "_") == key]
    def rank(t):
        p = 1.0 / (1.0 + math.exp(-float((t.get("presence") or {}).get("log_odds", 0.0))))
        return (p, float(t.get("evidence", 0.0)))
    return [list(map(float, t["center"])) for t in sorted(tracks, key=rank, reverse=True)]


def rankings_candidates(pattern: str, scene: str, label: str, cache: dict) -> List[List[float]]:
    if scene not in cache:
        path = Path(pattern.format(scene=scene))
        cache[scene] = json.loads(path.read_text()) if path.is_file() else None
    r = cache[scene]
    if r is None:
        return []
    objs = {o["uid"]: o for o in r["objects"]}
    return [sys_to_hab(objs[uid]["center"]) for uid, _ in r["rankings"].get(label, []) if uid in objs]


def run_episode(e: dict, candidates: List[List[float]], nav: Navmesh) -> Dict[str, object]:
    lay = e["authored_layout"]
    pf = nav.get(lay["scene_mesh"])
    target, floor_y = lay["target_position"], float(lay["destination_floor_y"])
    here = list(map(float, lay["start"]["position"]))
    tried: List[List[float]] = []
    travelled, success, attempts = 0.0, False, 0
    for c in candidates:
        if any(hdist(c, t) <= DEDUP_M and abs(c[1] - t[1]) <= FLOOR_DY_M for t in tried):
            continue
        tried.append(c)
        attempts += 1
        goal = np.asarray(pf.snap_point(np.asarray(c, dtype=np.float32)), dtype=float)
        d = Navmesh.geodesic(pf, here, goal) if np.all(np.isfinite(goal)) else math.inf
        if math.isfinite(d):
            travelled += d
            here = goal.tolist()
            if hdist(goal, target) <= SUCCESS_M and abs(goal[1] - floor_y) <= FLOOR_DY_M:
                success = True
                break
        if attempts == ATTEMPTS:
            break
    shortest = float(e.get("shortest_path_to_object_m") or 0.0)
    spl = (shortest / max(shortest, travelled, 1e-6)) if success and shortest > 0 else 0.0
    return {"ok": success, "attempts": attempts, "spl": spl, "n_candidates": len(candidates)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, nargs="+", required=True, help="Benchmark v2 run dirs (one per seed)")
    ap.add_argument("--map", action="append", required=True, help="NAME=mdsg:<dir> | NAME=rankings:<pattern>")
    ap.add_argument("--json", type=Path, help="write per-episode rows here")
    ap.add_argument("--scenes", nargs="+", help="only these scenes' episodes (default: all)")
    args = ap.parse_args(argv)

    episodes = []
    for d in args.episodes:
        seed = d.name.rsplit("_s", 1)[-1]
        for e in load(d):
            if not args.scenes or e["scene"] in args.scenes:
                episodes.append((seed, e))
    nav = Navmesh()
    live = {(s, e["episode_id"]): bool(scored(e)["success"]) for s, e in episodes}
    out = {}
    print(f"{len(episodes)} episodes from {len(args.episodes)} runs; live arm: "
          f"{sum(live.values())}/{len(live)} on the object's storey")
    classes = ("static", "same_floor_near", "same_floor", "upward", "downward")
    print(f"\n{'map':34s} {'SR':>12s} {'SPL':>6s}  " + "  ".join(f"{c:>15s}" for c in classes)
          + f"  {'vs live: better/worse':>22s}")
    for spec in args.map:
        name, _, src = spec.partition("=")
        kind, _, where = src.partition(":")
        cache: dict = {}
        rows = []
        for seed, e in episodes:
            label = str(e["target"])
            if kind == "mdsg":
                cands = mdsg_candidates(Path(where), e["scene"], label, cache)
            elif kind == "rankings":
                cands = rankings_candidates(where, e["scene"], label, cache)
            else:
                raise SystemExit(f"unknown map source {kind!r}")
            r = run_episode(e, cands, nav)
            r.update(seed=seed, episode_id=e["episode_id"], cls=relocation_class(e["authored_layout"]))
            rows.append(r)
        out[name] = rows
        n = len(rows)
        ok = sum(r["ok"] for r in rows)
        by = defaultdict(lambda: [0, 0])
        for r in rows:
            by[r["cls"]][0] += r["ok"]
            by[r["cls"]][1] += 1
        better = sum(r["ok"] and not live[(r["seed"], r["episode_id"])] for r in rows)
        worse = sum(live[(r["seed"], r["episode_id"])] and not r["ok"] for r in rows)
        print(f"{name:34s} {ok:4d}/{n} {100 * ok / n:5.1f}% {sum(r['spl'] for r in rows) / n:6.3f}  "
              + "  ".join(f"{by[c][0]:3d}/{by[c][1]:<3d} {100 * by[c][0] / max(by[c][1], 1):5.1f}%" for c in classes)
              + f"  {better:>10d}/{worse:<10d}")
    print("\noracle navigation: geodesic shortest paths on the navmesh, stairs included; "
          "'vs live' pairs each episode with the run the episodes came from")
    if args.json:
        args.json.write_text(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
