#!/usr/bin/env python3
"""Frames with every benchmark object's ground-truth mask, for comparing perception models
offline (`scripts/bench_perception.py`) on what Benchmark v2's agent sees.

`build_verifier_set.py` keeps the detector's crops and labels them against the semantic
sensor, but not the masks themselves, so a different detector cannot be scored on its frames.
This renders the same two sources of views per static layout, with the arm's camera:

  near    the manifest's viewpoint rule around every authored object (0.8-2 m): the range an
          arrival judges from, where an object the agent stands beside must be found
  random  navigable poses across the scene, random yaw: the false-positive census

and writes, per frame, the RGB and the mask of every YCB object it shows. Nothing is detected
here, so the set is model-neutral; `meta.json` carries the arm's detector vocabulary and
thresholds and its proposal stage's settings, so every model is asked exactly what pass 2 asks.

    python scripts/build_perception_set.py +experiment=mfv2_osg_landing_vet_live \\
        +probe.out=outputs/perception_bench/set +probe.random=100 +probe.near=6

Writes `<out>/index.jsonl` (one frame per line), `<out>/frames/*.png`, `<out>/masks/*.npz`,
`<out>/meta.json`. Needs the simulator.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_verifier_set as vset  # noqa: E402
import probe_ycb_detection as probe_tools  # noqa: E402


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    from osg.sim.ycb_layouts import discover_authored_layouts

    probe = cfg.get("probe", {})
    out = Path(str(probe.get("out", "outputs/perception_bench/set")))
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    discovery = discover_authored_layouts(
        layout_root=Path(str(cfg.ycb.layout_root)),
        data_root=Path(str(cfg.ycb.data_root)),
        scenes=[str(v) for v in cfg.ycb.scenes],
        layout_types=["static"],
        layout_indices=[int(v) for v in cfg.ycb.layout_indices],
        target_labels={str(k): str(v) for k, v in cfg.ycb.target_labels.items()},
        hm3d_root=Path(str(cfg.ycb.hm3d_root)),
    )
    if not discovery.layouts:
        raise SystemExit("no static layout discovered")
    meta = {
        "experiment": str(cfg.get("experiment_name", "")),
        "rgb_hw": [int(cfg.eval.rgb_height), int(cfg.eval.rgb_width)],
        "detector": OmegaConf.to_container(cfg.detector, resolve=True),
        "region_proposal": OmegaConf.to_container(cfg.region_proposal, resolve=True),
        "scenes": {},
    }
    n_frames = 0
    with (out / "index.jsonl").open("w", encoding="utf-8") as index:
        for layout in discovery.layouts:
            scene = layout.scene_name
            labels = {a.label: vset.SEMANTIC_ID_OFFSET + int(a.semantic_id) for a in layout.objects}
            meta["scenes"][scene] = sorted(labels)
            print(f"\n===== {scene}/{layout.layout_id}: {len(labels)} objects =====", flush=True)
            sim = vset._sim_with_depth(layout, cfg)
            try:
                frames = [("random", p, None) for p in vset._random_poses(
                    sim, int(probe.get("random", 100)), int(probe.get("seed", 0)))]
                for authored in layout.objects:
                    for view in probe_tools._authored_views(sim, cfg, authored, int(probe.get("near", 6))):
                        frames.append(("near", view, authored.label))
                for i, (source, pose, near_label) in enumerate(frames):
                    rgb, semantic, depth = vset._observe(sim, pose["position"], pose["rotation"])
                    masks, objects = {}, {}
                    for label, sid in labels.items():
                        m = semantic == sid
                        px = int(np.count_nonzero(m))
                        if px:
                            masks[label.replace(" ", "_")] = m
                            objects[label] = {"px": px, "range_m": vset._range_m(depth, m)}
                    stem = f"{scene}_{i:04d}"
                    vset._save_png(out / "frames" / f"{stem}.png", rgb)
                    np.savez_compressed(out / "masks" / f"{stem}.npz", **masks)
                    index.write(json.dumps({
                        "scene": scene, "layout_id": layout.layout_id, "source": source,
                        "near_label": near_label, "frame": f"frames/{stem}.png",
                        "masks": f"masks/{stem}.npz", "objects": objects,
                        "position": pose["position"], "rotation": pose["rotation"],
                    }) + "\n")
                    n_frames += 1
                print(f"  {len(frames)} frames", flush=True)
            finally:
                sim.close()
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"\nwrote {n_frames} frames to {out}")


if __name__ == "__main__":
    main()
