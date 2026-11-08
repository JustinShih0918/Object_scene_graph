"""Run ConceptGraphs' cfslam_pipeline_batch.py without keeping every detection's full-image mask.

`gobs_to_detection_list` stores each detection's mask (H x W bool) in the detection, and merging a
detection into an object concatenates its lists, so an object carries every mask it was ever seen
with: 16 GB of them on Benchmark v2's 00800 (1,101 frames at 1280x960), and the end-of-run
serialisation copies them again. On the 1,952 frames of 00821 the mapping was terminated at its end
twice, at ~50 GB, on a machine shared with other jobs.

Nothing reads an object's masks once its point cloud is made: `pixel_area` is taken from the mask
when the detection is built, `contain_number` from the boxes, and the merges, filters and
denoising work on the point clouds, boxes and features (ConceptGraphs' own `objects_to_save`
drops the key as unnecessary). Here each detection's mask is replaced by None as soon as
`gobs_to_detection_list` returns, so the objects -- points, boxes, features, detection counts --
are the same, and only the stored `mask` list is empty (`check_lowmem.py` compares the two).

    python run_lowmem.py <ConceptGraphs>/slam/cfslam_pipeline_batch.py [hydra overrides...]
"""
import os
import runpy
import sys

import numpy as np

import conceptgraph.slam.utils as _slam_utils

_gobs_to_detection_list = _slam_utils.gobs_to_detection_list


def _gobs_to_detection_list_without_masks(*args, **kwargs):
    fg, bg = _gobs_to_detection_list(*args, **kwargs)
    for detections in (fg, bg):
        for det in detections or []:
            det["mask"] = [None] * len(det["mask"])
    return fg, bg


# cfslam_pipeline_batch.py imports the name from this module when it runs, so it gets this one;
# CG_KEEP_MASKS=1 leaves the pipeline as it is (for check_lowmem.py's comparison)
if os.environ.get("CG_KEEP_MASKS") != "1":
    _slam_utils.gobs_to_detection_list = _gobs_to_detection_list_without_masks

# `create_object_pcd` perturbs every point by N(0, 4 mm) from numpy's unseeded global generator, so
# two runs of the pipeline as it is differ (113 and 115 objects on the same 53 frames). CG_SEED
# seeds it, for a comparison that can be exact; dropping the masks draws no random numbers.
if os.environ.get("CG_SEED"):
    np.random.seed(int(os.environ["CG_SEED"]))

if __name__ == "__main__":
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
