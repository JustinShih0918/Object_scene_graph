"""Run one of HOV-SG's application scripts without a display, and with the faster mask merge.

`hovsg/graph/navigation_graph.py` calls `plt.switch_backend("TkAgg")` at import, which raises
on a headless machine. The backend only draws debug figures, so it is swapped for Agg here.
`merge_3d_masks` is replaced by fast_merge.py's, which returns the same masks (checked bit for
bit there) in a fraction of the time. The floor-pose assignment gets 10 cm of slack on its sensor
height (block below). HOV-SG's source is left as it is.

The camera is read from the walk's `sensor.json` (export_sequence.py) where HOV-SG fixes it: the
intrinsics from its HFOV instead of 90 degrees, and its height above the floor instead of 1.5 m in
the floor-pose assignment. For the DualMap release the file says 90 degrees and 1.5 m, HOV-SG's own
values, so those graphs are unchanged; Benchmark v2's walks are 79 degrees at 0.88 m.

A mask feature HOV-SG leaves as (1, D) -- an empty mask's zeros, a one-point cluster -- is given the
(D,) shape of the others (block below), where it used to stop `save_full_pcd_feats`.
Empty masks are dropped, and a mask DBSCAN would empty keeps its points (blocks below), where
they used to stop `segment_objects`. None of the three arises in a graph HOV-SG completes as it is
(the DualMap release's), so those graphs are unchanged.

A failure inside HOV-SG's navigation graph (`create_nav_graph`) is reported and the graph saved
without it. That step builds the Voronoi graph HOV-SG would plan on; every benchmark here drives
the agent by its own navigator, so only the floors, rooms and objects are used. Its stairs step
assumes one climb in the pose sequence (`get_stairs_graph_with_poses_v2`), which a walk made of
several episodes up and down the same stairs does not have.

    python run_headless.py <HOV-SG>/application/create_graph.py [hydra overrides...]
"""
import json
import math
import runpy
import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_switch_backend = plt.switch_backend
plt.switch_backend = lambda name: _switch_backend("Agg" if str(name).lower() == "tkagg" else name)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fast_merge  # noqa: E402

fast_merge.install()

SENSOR = {"hfov_deg": 90.0, "camera_height_m": 1.5}  # HOV-SG's own, until a walk says otherwise

from hovsg.dataloader.hm3dsem import HM3DSemDataset  # noqa: E402


def _load_depth_intrinsics(self, H, W):
    path = Path(self.root_dir) / "sensor.json"
    if path.is_file() and "source" not in SENSOR:
        SENSOR.update(json.loads(path.read_text()))
        SENSOR.setdefault("source", str(path))
    hfov = math.radians(float(SENSOR["hfov_deg"]))
    fx = W / (2.0 * math.tan(hfov / 2.0))
    if not SENSOR.get("_printed"):
        SENSOR["_printed"] = True
        print(f"[run_headless] camera: HFOV {SENSOR['hfov_deg']:.2f} deg, fx = fy = {fx:.3f}, "
              f"height {SENSOR['camera_height_m']} m", flush=True)
    return np.array([[fx, 0.0, W / 2], [0.0, fx, H / 2], [0.0, 0.0, 1.0]])


HM3DSemDataset._load_depth_intrinsics = _load_depth_intrinsics

# HOV-SG assigns camera poses to a floor by `pose height - camera_height >= lowest floor point`,
# with camera_height 1.5 m, its own walks' sensor height. The release's camera is also 1.5 m above
# the agent, but in 00829 the reconstructed floor sits 6 cm above the navmesh the agent stands on
# (camera 1.436 m, lowest floor point 0.001 m), so every pose fell below the floor and the
# navigation graph had none ("Found array with 0 sample(s)"). 10 cm of slack absorbs that offset;
# it only decides which floor a pose belongs to.
from hovsg.graph.graph import Graph  # noqa: E402
from hovsg.graph.navigation_graph import NavigationGraph  # noqa: E402

_get_floor_poses = NavigationGraph.get_floor_poses
NavigationGraph.get_floor_poses = (
    lambda self, floor, poses_list, upper_floor_min_height=None, camera_height=None:
    _get_floor_poses(self, floor, poses_list, upper_floor_min_height,
                     (float(SENSOR["camera_height_m"]) if camera_height is None else camera_height) - 0.1))

_create_nav_graph = Graph.create_nav_graph


def _create_nav_graph_or_report(self):
    try:
        _create_nav_graph(self)
    except Exception:  # noqa: BLE001 -- reported, and the graph is saved without it
        print("[run_headless] HOV-SG's navigation graph failed; saving the graph without it:", flush=True)
        traceback.print_exc()


Graph.create_nav_graph = _create_nav_graph_or_report

# Two of `create_feature_map`'s mask features come out (1, D) where the rest are (D,), and
# `save_full_pcd_feats` then fails on the ragged list: an empty mask's `np.zeros((1, D))` (the
# small-mask filter pops from the list it is iterating, so of two empty masks in a row the second
# survives), and `feats_denoise_dbscan`'s answer when the largest cluster holds one point. Each is
# the feature HOV-SG meant -- zeros match no query, a single point is its own mean -- in the shape
# of the others.
_save_full_pcd_feats = Graph.save_full_pcd_feats


def _save_full_pcd_feats_flat(self, *args, **kwargs):
    ragged = sum(1 for f in self.mask_feats if np.ndim(f) == 2 and np.shape(f)[0] == 1)
    if ragged:
        print(f"[run_headless] {ragged} mask feature(s) of shape (1, D) flattened to (D,)", flush=True)
        self.mask_feats = [np.reshape(f, -1) if np.ndim(f) == 2 and np.shape(f)[0] == 1 else f
                           for f in self.mask_feats]
    return _save_full_pcd_feats(self, *args, **kwargs)


Graph.save_full_pcd_feats = _save_full_pcd_feats_flat

# Empty object point clouds stop `segment_objects` (`np.min` of no points). They come from the same
# skipped pops, and from `pcd_denoise_dbscan` when it calls every point of a sparse mask noise. The
# empty masks are dropped with their features once the feature map is built, and a mask the
# denoiser would empty keeps its points. Neither happened in a graph that HOV-SG completed, so
# those graphs are unchanged.
import hovsg.graph.graph as _graph_module  # noqa: E402

_create_feature_map = Graph.create_feature_map


def _create_feature_map_without_empty(self, *args, **kwargs):
    out = _create_feature_map(self, *args, **kwargs)
    keep = [i for i, pcd in enumerate(self.mask_pcds) if not pcd.is_empty()]
    if len(keep) < len(self.mask_pcds):
        print(f"[run_headless] {len(self.mask_pcds) - len(keep)} empty mask(s) dropped of "
              f"{len(self.mask_pcds)}", flush=True)
        self.mask_pcds = [self.mask_pcds[i] for i in keep]
        self.mask_feats = [self.mask_feats[i] for i in keep]
    return out


Graph.create_feature_map = _create_feature_map_without_empty
_pcd_denoise_dbscan = _graph_module.pcd_denoise_dbscan
_DENOISE_KEPT = [0]


def _pcd_denoise_dbscan_nonempty(pcd, *args, **kwargs):
    out = _pcd_denoise_dbscan(pcd, *args, **kwargs)
    if out.is_empty() and not pcd.is_empty():
        _DENOISE_KEPT[0] += 1
        print(f"[run_headless] DBSCAN would empty a {len(pcd.points)}-point mask; kept as it was "
              f"({_DENOISE_KEPT[0]} so far)", flush=True)
        return pcd
    return out


_graph_module.pcd_denoise_dbscan = _pcd_denoise_dbscan_nonempty

# The per-pixel CLIP map of a frame (`extract_feats_per_pixel`'s `outfeat`, H x W x 1024 float32:
# 4.7 GiB at 1280x960) gets a second copy on the card three times: `outfeat[idx, :] += F_p[i]`
# gathers the rows of a mask (all of them for a mask the size of the frame), `normalize` returns a
# new tensor, `.half()` another. A frame then peaks at about 16 GB. `extract_feats_per_pixel_lowmem`
# is HOV-SG's function line for line except those three: the rows are added a block at a time
# (a mask's indices are distinct, so every element gets the same single addition), the division
# runs in place (`normalize` is input / norm.clamp_min(eps)), and the cast follows the copy to
# the host it is returned on (round-to-nearest-even either side). Same values, bit for bit
# (scratch check on a real frame), about 11 GB at the peak.
import torch  # noqa: E402
from hovsg.models import sam_clip_feats_extractor as _ext  # noqa: E402

_ROWS = 1 << 17


def _extract_feats_per_pixel_lowmem(image, mask_generator, clip_model, preprocess, clip_feat_dim=768,
                                    bbox_margin=0, maskedd_weight=0.75):
    LOAD_IMG_HEIGHT, LOAD_IMG_WIDTH = image.shape[0], image.shape[1]
    masks = mask_generator.generate(image)
    F_g = _ext.get_img_feats(image, preprocess, clip_model)
    croped_images = _ext.crop_all_bounding_boxs(image, masks, block_background=False, bbox_margin=bbox_margin)
    croped_images_masked = _ext.crop_all_bounding_boxs(image, masks, block_background=True, bbox_margin=bbox_margin)
    number_of_masks = len(croped_images)
    cropped_masked_feats = _ext.get_img_feats_batch(croped_images_masked, preprocess, clip_model)
    cropped_feats = _ext.get_img_feats_batch(croped_images, preprocess, clip_model)
    fused_crop_feats = torch.from_numpy(maskedd_weight * cropped_masked_feats + (1 - maskedd_weight) * cropped_feats)
    F_l = torch.nn.functional.normalize(fused_crop_feats, p=2, dim=-1).cpu().numpy()
    if F_l.shape[0] == 0:
        return None, None, None
    cos = torch.nn.CosineSimilarity(dim=-1, eps=1e-6)
    phi_l_G = cos(torch.from_numpy(F_l), torch.from_numpy(F_g))
    w_i = torch.nn.functional.softmax(phi_l_G, dim=0).reshape(-1, 1)
    F_p = w_i * F_g + (1 - w_i) * F_l.reshape(number_of_masks, clip_feat_dim)
    F_p = torch.nn.functional.normalize(F_p, p=2, dim=-1)
    F_p = F_p.cuda()
    outfeat = torch.zeros(LOAD_IMG_HEIGHT * LOAD_IMG_WIDTH, clip_feat_dim, device="cuda")
    non_zero_ids = torch.from_numpy(np.array([mask["segmentation"] for mask in masks])).reshape((len(masks), -1))
    for i, mask in enumerate(masks):
        non_zero_indices = torch.argwhere(non_zero_ids[i] == 1).cuda()
        for b in range(0, non_zero_indices.shape[0], _ROWS):  # changed: a block of rows at a time
            rows = non_zero_indices[b:b + _ROWS]
            outfeat[rows, :] += F_p[i, :]
    outfeat.div_(outfeat.norm(2, -1, keepdim=True).clamp_min(1e-12))  # changed: normalize, in place
    outfeat = outfeat.cpu().half()  # changed: the cast after the copy to the host
    outfeat = outfeat.reshape((LOAD_IMG_HEIGHT, LOAD_IMG_WIDTH, clip_feat_dim))
    return outfeat, F_p.cpu(), masks, F_g


_graph_module.extract_feats_per_pixel = _extract_feats_per_pixel_lowmem

if __name__ == "__main__":  # imported, it only applies the patches (a check can call them)
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
