"""Lay a DualMap release sequence out as HOV-SG's HM3DSem walk: <root>/<split>/<scene>/{rgb,depth,pose}.

HOV-SG's `HM3DSemDataset` pairs the sorted files of the three folders, reads depth in millimetres,
derives the intrinsics from a 90-degree horizontal FOV, and reads each pose as a Habitat camera pose:
world y up, camera in the OpenGL convention, which it turns into OpenCV with diag(1, -1, -1).
The release matches the first three as it is -- 16-bit millimetre depth, and 1200x680 with
fx = 600 is a 90-degree HFOV -- so rgb and depth are linked, not copied. Its `pose.txt` is
T_world_cam with the world z up and the camera in OpenCV, so each pose is brought to Habitat's
world (collector CoordinateTransform: sys = (x, -z, y) of habitat) and to OpenGL:

    T_hab_gl = W_sys->hab . T_sys_cv . diag(1, -1, -1, 1)

HOV-SG's floors and rooms are cut by height along y, which is why its world must be Habitat's.

The walk also gets a `sensor.json` (HFOV, camera height above the floor), which `run_headless.py`
gives HOV-SG in place of its fixed 90 degrees and 1.5 m: Benchmark v2's sequences
(`render_pass1_v2.py`, `--root`) are pass 1's camera, 79 degrees at 0.88 m. A sequence that carries
a `sensor.json` of its own passes it on; the release's is 90 degrees at 1.5 m.

`--stride N` keeps the walk frames whose pass-1 step is a multiple of N and every tour view
(`frames.jsonl`, written by `render_pass1_v2.py`); HOV-SG then runs at `pipeline.skip_frames=1`,
since its own skip would drop the tour views with the rest.

    python export_sequence.py --scene 00829-QaLdnwvtxbs --out <root>   # writes <root>/val/<scene>
    python export_sequence.py --root outputs/baselines/v2/sequences --scene 00800-TEEsavR23oF \\
        --stride 25 --out outputs/baselines/v2/hovsg/walks
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

RELEASE = Path(os.environ.get("OSG_DUALMAP_RELEASE_ROOT", "/habitat-data-collector/data/dualmap/HM3D_collect"))
# habitat (x, y, z) -> system (x, -z, y), and its inverse
WORLD_HAB_TO_SYS = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
WORLD_SYS_TO_HAB = np.linalg.inv(WORLD_HAB_TO_SYS)
CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])
RELEASE_CAMERA_HEIGHT_M = 1.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--split", default="val")
    ap.add_argument("--root", type=Path, default=RELEASE, help="sequences root (default: the DualMap release)")
    ap.add_argument("--stride", type=int, default=1,
                    help="keep walk frames at pass-1 steps that are multiples of this, and every tour view "
                         "(needs the sequence's frames.jsonl)")
    args = ap.parse_args()

    src = args.root / args.scene
    K = json.loads((src / "camera_intrinsics.json").read_text())
    hfov = 2 * math.degrees(math.atan(K["width"] / (2 * K["fx"])))
    if (abs(K["cx"] - K["width"] / 2) > 1e-6 or abs(K["cy"] - K["height"] / 2) > 1e-6
            or abs(K["fx"] - K["fy"]) > 1e-3):
        raise SystemExit(f"{args.scene}: intrinsics {K} are not the centred square-pixel pinhole HOV-SG assumes")
    sensor = json.loads((src / "sensor.json").read_text()) if (src / "sensor.json").is_file() else \
        {"hfov_deg": hfov, "camera_height_m": RELEASE_CAMERA_HEIGHT_M}
    if abs(float(sensor["hfov_deg"]) - hfov) > 1e-3:
        raise SystemExit(f"{args.scene}: sensor.json says {sensor['hfov_deg']} deg, the intrinsics {hfov:.4f}")
    rgb = sorted((src / "rgb").glob("*.png"))
    depth = sorted((src / "depth").glob("*.png"))
    poses = np.loadtxt(src / "pose.txt")
    if not (len(rgb) == len(depth) == len(poses)):
        raise SystemExit(f"{args.scene}: {len(rgb)} rgb, {len(depth)} depth, {len(poses)} poses")
    keep = list(range(len(rgb)))
    if args.stride > 1:
        frames = [json.loads(line) for line in (src / "frames.jsonl").open()]
        keep = [f["i"] for f in frames if f["kind"] != "walk" or f["step"] % args.stride == 0]

    dst = args.out / args.split / args.scene
    for sub in ("rgb", "depth", "pose"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
    for i, k in enumerate(keep):
        r, d, row = rgb[k], depth[k], poses[k]
        if r.name != d.name:
            raise SystemExit(f"rgb {r.name} and depth {d.name} out of step")
        stem = f"{i:06d}"  # HOV-SG pairs by sorted name; a fixed-width index keeps them in step
        for sub, f in (("rgb", r), ("depth", d)):
            link = dst / sub / f"{stem}.png"
            if not link.exists():
                link.symlink_to(f.resolve())
        T = WORLD_SYS_TO_HAB @ row[1:].reshape(4, 4) @ CV_TO_GL
        (dst / "pose" / f"{stem}.txt").write_text(" ".join(f"{v:.9g}" for v in T.reshape(-1)) + "\n")
    (dst / "sensor.json").write_text(json.dumps(
        {"hfov_deg": hfov, "camera_height_m": float(sensor["camera_height_m"]), "source": str(src),
         "stride": args.stride}, indent=1) + "\n")
    print(f"{args.scene}: {len(keep)} of {len(rgb)} frames -> {dst} (HFOV {hfov:.2f} deg, "
          f"camera {sensor['camera_height_m']} m)")


if __name__ == "__main__":
    main()
