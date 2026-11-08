#!/usr/bin/env python3
"""Benchmark v2's pass-1 walk rendered again as an RGB-D sequence, for offline scene-graph mappers.

MD-SG's prior map of each scene is what its world model built while ASCENT's policy walked the
static layout (`scripts/run_prior_maps.sh` -> outputs/prior_v2): one walk per authored target, up
to 1500 steps each, and after each walk its target's first `ycb.map_tour_views` goal view points.
Every step's camera pose is in the episode's `step_trace` (position, heading, height, pitch), so the
walk can be rendered again frame for frame, with pass 1's camera (1280x960, 79-degree HFOV, 0.88 m
above the agent), in the same static layout -- and every static-map baseline maps what MD-SG mapped.

Written per scene in the DualMap release's layout, so the baselines' `export_sequence.py` read it
with `OSG_DUALMAP_RELEASE_ROOT` pointed here:

  rgb/NNNNNN.png, depth/NNNNNN.png   uint16 millimetres, pass 1's depth sensor: habitat-lab's
                                     ObjectNav-HM3D one, which clips to [0.5, 5.0] m; a pixel it
                                     clipped (or with no return) is 0, not a surface at the clip
  pose.txt                           index, then T_world_cam row-major: world z up, (x, -z, y) of
                                     Habitat's; camera OpenCV -- the release's convention
  camera_intrinsics.json             the release's keys
  sensor.json                        HFOV, camera height above the agent's feet, depth clip, stride
  frames.jsonl                       per frame: episode, step, kind ("walk" | "tour"), and the
                                     visible pixels of every layout object (semantic sensor)
  objects.json                       the static layout's objects (label, Habitat position)

Every `--stride`-th walk step is written (and every tour view); every step is rendered, because
the check below needs them all: for each episode, the pipeline's own `GroundTruthVisibility` is run
over the replay and its in-view count compared with the one pass 1 recorded (`gt_in_view_frames`).
The trace rounds positions to 1 cm and headings to 0.01 rad, so a frame at the edge of view may
flip; anything more is a wrong replay, and the script says so.

    python scripts/baselines/render_pass1_v2.py +experiment=mf5_mapping_both \\
        eval.rgb_width=1280 eval.rgb_height=960 'ycb.scenes=[00800-TEEsavR23oF]' \\
        +render.runs=outputs/prior_v2 +render.out=outputs/baselines/v2/sequences +render.stride=5
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_verifier_set as vset  # noqa: E402

# habitat (x, y, z) -> the release's world (x, -z, y)
WORLD_HAB_TO_SYS = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
GL_TO_CV = np.diag([1.0, -1.0, -1.0])
# The depth sensor pass 1 ran with: `benchmark/nav/objectnav/objectnav_hm3d.yaml`'s
# (min_depth 0.5, max_depth 5.0, not normalised), which habitat-lab applies as np.clip.
DEPTH_MIN_M, DEPTH_MAX_M = 0.5, 5.0


def agent_rotation(yaw: float):
    """The trace's heading is ASCENT's CCW angle of the camera's forward axis, measured from +x
    towards -z (`navigation.geometry.robot_xy_heading`); the agent's body turns about +y."""
    theta = yaw - math.pi / 2
    return [0.0, math.sin(theta / 2), 0.0, math.cos(theta / 2)]


def place(sim, position, rotation, pitch_deg: float = 0.0):
    import magnum as mn
    from habitat_sim.utils.common import quat_from_coeffs

    agent = sim.get_agent(0)
    state = agent.get_state()
    state.position = np.asarray(position, dtype=np.float32)
    state.rotation = quat_from_coeffs(np.asarray(rotation, dtype=np.float32))
    state.sensor_states = {}
    agent.set_state(state, reset_sensors=True)
    if pitch_deg:
        # ASCENT's LOOK_UP / LOOK_DOWN tilt the sensors, not the body (habitat-sim's look actions).
        q = mn.Quaternion.rotation(mn.Deg(float(pitch_deg)), mn.Vector3.x_axis())
        for sensor in agent._sensors.values():
            sensor.node.rotation = q
    obs = sim.get_sensor_observations()
    s = agent.get_state().sensor_states["depth"]
    from osg.core.geometry import quat_to_matrix

    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(s.rotation.w, s.rotation.x, s.rotation.y, s.rotation.z) @ GL_TO_CV
    T[:3, 3] = np.asarray(s.position, dtype=float)
    return (np.asarray(obs["rgb"])[..., :3], np.asarray(obs["semantic"]),
            np.asarray(obs["depth"], dtype=np.float32), T)


def pose_error(T: np.ndarray, row: dict) -> tuple:
    """How far the rendered camera is from the traced one: metres, radians, degrees."""
    fwd = T[:3, 2]
    dxy = math.hypot(T[0, 3] - row["xy"][0], -T[2, 3] - row["xy"][1])
    dh = abs(T[1, 3] - row["h"])
    yaw = math.atan2(-fwd[2], fwd[0])
    dyaw = abs((yaw - row["yaw"] + math.pi) % (2 * math.pi) - math.pi)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, fwd[1]))))
    return max(dxy, dh), dyaw, abs(pitch - float(row.get("pitch") or 0.0))


def write_frame(dst: Path, i: int, rgb, depth, T_hab_cv) -> str:
    import cv2

    stem = f"{i:06d}"
    cv2.imwrite(str(dst / "rgb" / f"{stem}.png"), np.ascontiguousarray(rgb[..., ::-1]))
    d = depth.copy()
    d[~np.isfinite(d) | (d <= DEPTH_MIN_M) | (d >= DEPTH_MAX_M)] = 0.0
    cv2.imwrite(str(dst / "depth" / f"{stem}.png"), np.round(d * 1000.0).astype(np.uint16))
    T = WORLD_HAB_TO_SYS @ T_hab_cv
    return f"{i} " + " ".join(f"{v:.9g}" for v in T.reshape(-1))


@hydra.main(config_path="../../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    from osg.core.types import CameraIntrinsics, FrameData
    from osg.eval.instruments import GroundTruthVisibility
    from osg.sim.ycb_layouts import discover_authored_layouts

    render = cfg.get("render", {})
    runs = Path(str(render.get("runs", "outputs/prior_v2")))
    out = Path(str(render.get("out", "outputs/baselines/v2/sequences")))
    stride = int(render.get("stride", 5))
    tour_views = int(render.get("tour_views", cfg.ycb.get("map_tour_views", 3) or 3))
    limit = int(render.get("limit", 0))  # steps per walk, for a smoke; 0 = all
    W, H, hfov = int(cfg.eval.rgb_width), int(cfg.eval.rgb_height), float(cfg.eval.hfov_deg)
    cam_h = float(cfg.agent.camera_height)
    K = CameraIntrinsics.from_hfov(hfov, W, H)

    discovery = discover_authored_layouts(
        layout_root=Path(str(cfg.ycb.layout_root)),
        data_root=Path(str(cfg.ycb.data_root)),
        scenes=[str(v) for v in cfg.ycb.scenes],
        layout_types=["static"],
        layout_indices=[int(v) for v in cfg.ycb.layout_indices],
        target_labels={str(k): str(v) for k, v in cfg.ycb.target_labels.items()},
        hm3d_root=Path(str(cfg.ycb.hm3d_root)),
    )
    for layout in discovery.layouts:
        scene = layout.scene_name
        episodes = [json.loads(line) for line in (runs / scene / "episodes.jsonl").open()]
        for e in episodes:
            if e["authored_layout"]["sha256"] != layout.layout_sha256:
                raise SystemExit(f"{scene}: pass 1 ran {e['authored_layout']['path']} "
                                 f"({e['authored_layout']['sha256'][:12]}), discovered {layout.layout_path} "
                                 f"({layout.layout_sha256[:12]})")
        dst = out / scene
        for sub in ("rgb", "depth"):
            (dst / sub).mkdir(parents=True, exist_ok=True)
        labels = {a.label: vset.SEMANTIC_ID_OFFSET + int(a.semantic_id) for a in layout.objects}
        (dst / "objects.json").write_text(json.dumps(
            [{"label": a.label, "semantic_id": int(a.semantic_id),
              "position": [float(v) for v in a.translation]} for a in layout.objects], indent=1) + "\n")
        (dst / "camera_intrinsics.json").write_text(json.dumps(
            {"fx": K.fx, "fy": K.fy, "cx": K.cx, "cy": K.cy, "width": W, "height": H}, indent=4) + "\n")
        (dst / "sensor.json").write_text(json.dumps(
            {"hfov_deg": hfov, "camera_height_m": cam_h, "depth_range_m": [DEPTH_MIN_M, DEPTH_MAX_M],
             "walk_step_stride": stride, "tour_views": tour_views}, indent=1) + "\n")
        print(f"\n===== {scene}: {len(episodes)} walks, {len(labels)} objects -> {dst}", flush=True)
        sim = vset._sim_with_depth(layout, cfg)
        poses, index, i, worst = [], [], 0, [0.0, 0.0, 0.0]
        t0 = time.time()
        try:
            for e in episodes:
                gt = GroundTruthVisibility(e["authored_layout"]["target_position"])
                views = [("walk", r["n"], [r["xy"][0], r["h"] - cam_h, -r["xy"][1]],
                          agent_rotation(r["yaw"]), float(r.get("pitch") or 0.0), r)
                         for r in e["step_trace"][:limit or None]]
                views += [("tour", k, v["position"], v["rotation"], 0.0, None)
                          for k, v in enumerate((e["authored_layout"].get("viewpoints") or [])[:tour_views])]
                for kind, step, position, rotation, pitch, row in views:
                    rgb, semantic, depth, T = place(sim, position, rotation, pitch)
                    if row is not None:
                        err = pose_error(T, row)
                        worst = [max(a, b) for a, b in zip(worst, err)]
                        clipped = np.clip(depth, DEPTH_MIN_M, DEPTH_MAX_M)  # what pass 1's sensor returned
                        gt.observe(FrameData(frame_id=step, rgb=rgb, depth=clipped, T_wc=T, intrinsics=K))
                    if kind == "walk" and step % stride:
                        continue
                    visible = {}
                    for label, sid in labels.items():
                        px = int(np.count_nonzero(semantic == sid))
                        if px:
                            visible[label] = px
                    poses.append(write_frame(dst, i, rgb, depth, T))
                    index.append({"i": i, "episode_id": e["episode_id"], "target": e["target"],
                                  "kind": kind, "step": step, "visible": visible})
                    i += 1
                logged = e.get("gt_in_view_frames")
                print(f"  {e['episode_id']:40s} {e['target']:22s} steps {len(e['step_trace']):5d}  "
                      f"in view: pass 1 {logged}, replay {gt.in_view}  "
                      f"min range: pass 1 {e.get('gt_min_range_any_m')}, replay {gt.min_range_any_m:.2f}",
                      flush=True)
        finally:
            sim.close()
        (dst / "pose.txt").write_text("\n".join(poses) + "\n")
        with (dst / "frames.jsonl").open("w", encoding="utf-8") as fh:
            for row in index:
                fh.write(json.dumps(row) + "\n")
        print(f"  {i} frames written ({sum(r['kind'] == 'tour' for r in index)} tour views) in "
              f"{time.time() - t0:.0f} s; worst pose error {worst[0] * 100:.2f} cm, "
              f"{math.degrees(worst[1]):.2f} deg heading, {worst[2]:.2f} deg pitch", flush=True)


if __name__ == "__main__":
    main()
