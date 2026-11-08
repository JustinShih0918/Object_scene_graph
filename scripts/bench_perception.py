#!/usr/bin/env python3
"""Perception models scored offline on Benchmark v2's frames (`build_perception_set.py`):
does each one find the benchmark object it is asked for, how often does it answer for one
that is not there, and how fast is it.

Every model is asked what pass 2 asks, one query per (frame, benchmark label of the scene):

  --yoloe NAME=WEIGHTS       the arm's detector wrapper (`osg.perception.detector.YoloeDetector`)
                             at the arm's thresholds and `target_vocabulary(label, ...)`; an
                             output is a detection carrying the label
  --proposer NAME=BACKBONE[:MAX_AREA_FRAC]
                             the proposal stage (`perception/region_proposer.py`): FastSAM's
                             regions inside the size band, ranked by the backbone against the
                             query phrase, the best one admitted at `tau`; an output is the
                             admitted region. FastSAM runs once per frame and every crop is
                             encoded once, since neither depends on the query.

An output is TRUE when its mask overlaps the queried object's ground-truth mask (IoU > 0.1,
the verifier set's rule). Reported per model:

  recall     over the (frame, label) pairs whose object shows at least --min-px pixels, by the
             object's range: <= 1.5 m (an arrival), 1.5-3 m, > 3 m
  false      outputs that are not the object, per query, and the share of queries for an
             object NOT in view that still answer (the false alarm a search acts on)
  ms         per frame per query, after a warm-up
and, for every detector x proposer pair, the pipeline's combination: the proposal stage only
on a query the detector left unanswered (`region_proposal.only_when_unnamed`'s per-frame form).
For proposers also: whether any region in the band covers the object, and whether the object's
region ranks first (the encoder's part, before `tau`).

    python scripts/bench_perception.py --set outputs/perception_bench/set \\
        --yoloe YOLOE-11L=data/weights/yoloe-11l-seg.pt \\
        --proposer FastSAM+MobileCLIP-S2=mobileclip_s2 --out results.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

IOU_TRUE = 0.1
RANGES = (("<=1.5 m", 0.0, 1.5), ("1.5-3 m", 1.5, 3.0), (">3 m", 3.0, 1e9))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.count_nonzero(a | b)
    return 0.0 if u == 0 else float(np.count_nonzero(a & b)) / u


def load_set(root: Path):
    meta = json.loads((root / "meta.json").read_text())
    frames = [json.loads(line) for line in (root / "index.jsonl").read_text().splitlines() if line]
    return meta, frames


def read_rgb(path: Path) -> np.ndarray:
    import cv2

    return cv2.imread(str(path))[..., ::-1].copy()


def gt_masks(root: Path, frame: dict) -> Dict[str, np.ndarray]:
    with np.load(root / frame["masks"]) as z:
        return {k.replace("_", " "): z[k] for k in z.files}


def record(frame: dict, label: str, outs: List[np.ndarray], gt: Optional[np.ndarray], ms: float,
           scores: Optional[List[float]] = None) -> dict:
    ious = [iou(m, gt) for m in outs] if gt is not None else [0.0] * len(outs)
    obj = frame["objects"].get(label) or {}
    row = {"frame": frame["frame"], "scene": frame["scene"], "source": frame["source"], "label": label,
           "px": int(obj.get("px", 0)), "range_m": obj.get("range_m"),
           "n_out": len(outs), "n_true": sum(v > IOU_TRUE for v in ious),
           "hit": any(v > IOU_TRUE for v in ious), "ms": ms}
    if scores is not None:
        # Every output kept with its score, so any threshold can be applied afterwards.
        row["outs"] = [[round(float(s), 4), bool(v > IOU_TRUE)] for s, v in zip(scores, ious)]
    return row


def bench_yoloe(name: str, weights: str, root: Path, meta: dict, frames: List[dict],
                score_floor: Optional[float] = None) -> List[dict]:
    """At the arm's thresholds; with `score_floor`, every detection down to it, scored, instead."""
    from osg.perception.detector import YoloeDetector
    from osg.perception.vocabulary import target_vocabulary

    d = meta["detector"]
    conf = float(score_floor) if score_floor is not None else float(d["conf"])
    class_conf = {} if score_floor is not None else dict(d.get("class_conf") or {})
    det = YoloeDetector(weights=weights, conf=conf, imgsz=int(d["imgsz"]), half=bool(d["half"]),
                        device=str(d.get("device", "cuda")), class_conf=class_conf)
    rows = []
    for scene, labels in meta["scenes"].items():
        fs = [f for f in frames if f["scene"] == scene]
        rgbs = {f["frame"]: read_rgb(root / f["frame"]) for f in fs}
        gts = {f["frame"]: gt_masks(root, f) for f in fs}
        for label in labels:
            det.set_vocabulary(target_vocabulary(label, d["vocabulary"]))
            det.detect(rgbs[fs[0]["frame"]])  # warm-up after the vocabulary change
            for f in fs:
                t = time.perf_counter()
                found = [x for x in det.detect(rgbs[f["frame"]]) if x.label == label]
                ms = (time.perf_counter() - t) * 1000
                rows.append(record(f, label, [x.mask for x in found], gts[f["frame"]].get(label), ms,
                                   [x.score for x in found] if score_floor is not None else None))
        print(f"  {name} {scene}: done", flush=True)
    return rows


def bench_sam3(name: str, weights: str, root: Path, meta: dict, frames: List[dict],
               score_floor: float = 0.1) -> List[dict]:
    """SAM 3's promptable concept segmentation (ultralytics `SAM3SemanticPredictor`): every
    instance of a noun phrase, segmented. The image is encoded once per frame and each label
    asked on its own, as the agent would ask its one target; the label itself is the prompt
    (SAM 3 is trained on short noun phrases). Every output is kept with its score."""
    import torch
    from ultralytics.models.sam import SAM3SemanticPredictor

    pred = SAM3SemanticPredictor(overrides={
        "conf": float(score_floor), "task": "segment", "mode": "predict", "model": str(weights),
        "half": True, "save": False, "verbose": False})
    rows = []
    for n_f, f in enumerate(frames):
        rgb = read_rgb(root / f["frame"])
        gt = gt_masks(root, f)
        H, W = rgb.shape[:2]
        t = time.perf_counter()
        pred.set_image(np.ascontiguousarray(rgb[..., ::-1]))   # BGR, as ultralytics reads files
        set_ms = (time.perf_counter() - t) * 1000
        labels = meta["scenes"][f["scene"]]
        for label in labels:
            t = time.perf_counter()
            res = pred(text=[label])
            r = res[0] if isinstance(res, (list, tuple)) else res
            masks, scores = [], []
            if getattr(r, "masks", None) is not None and r.masks is not None and len(r.masks):
                data = r.masks.data
                if data.shape[-2:] != (H, W):
                    data = torch.nn.functional.interpolate(data[None].float(), size=(H, W), mode="nearest")[0]
                masks = [m.cpu().numpy() > 0.5 for m in data]
                scores = [float(s) for s in r.boxes.conf.cpu().numpy()]
            ms = (time.perf_counter() - t) * 1000 + set_ms / len(labels)
            rows.append(record(f, label, masks, gt.get(label), ms, scores))
        if (n_f + 1) % 50 == 0:
            print(f"  {name}: {n_f + 1}/{len(frames)} frames", flush=True)
    return rows


def bench_proposers(specs: List[str], root: Path, meta: dict, frames: List[dict],
                    fastsam_weights: Optional[str] = None) -> Dict[str, List[dict]]:
    from ultralytics import FastSAM

    from osg.perception.feature_encoder import FeatureEncoder
    from osg.perception.region_proposer import RegionProposer, phrase

    rp = SimpleNamespace(**meta["region_proposal"])
    fastsam = FastSAM(str(fastsam_weights or rp.weights))
    parsed = []
    for spec in specs:
        name, _, rest = spec.partition("=")
        backbone, _, band = rest.partition(":")
        parsed.append((name, backbone, float(band) if band else float(rp.max_area_frac)))
    encoders = {b: FeatureEncoder(b, str(rp.checkpoint), str(rp.device), half=True) for _, b, _ in parsed}
    texts = {b: {l: e.text_feature(phrase(l)) for ls in meta["scenes"].values() for l in ls}
             for b, e in encoders.items()}
    seg = RegionProposer(fastsam, next(iter(encoders.values())), rp)   # its _regions() only
    out: Dict[str, List[dict]] = {name: [] for name, _, _ in parsed}
    for n_f, f in enumerate(frames):
        rgb = read_rgb(root / f["frame"])
        gt = gt_masks(root, f)
        H, W = rgb.shape[:2]
        t = time.perf_counter()
        boxes, masks = seg._regions(rgb)
        seg_ms = (time.perf_counter() - t) * 1000
        masks = [m.detach().cpu().numpy().astype(bool) for m in masks] if boxes else []
        for name, backbone, band in parsed:
            keep = []
            for i, box in enumerate(boxes or []):
                x1, y1, x2, y2 = [float(v) for v in box]
                a = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                if float(rp.min_area_px) <= a <= band * H * W:
                    keep.append(i)
            keep = keep[: int(rp.max_regions)]
            pad = float(rp.pad_frac)
            crops = []
            for i in keep:
                x1, y1, x2, y2 = [float(v) for v in boxes[i]]
                p = pad * max(x2 - x1, y2 - y1)
                crops.append(rgb[max(0, int(y1 - p)):min(H, int(np.ceil(y2 + p))),
                                 max(0, int(x1 - p)):min(W, int(np.ceil(x2 + p)))])
            t = time.perf_counter()
            feats = encoders[backbone].encode_images(crops) if crops else np.zeros((0, 1))
            enc_ms = (time.perf_counter() - t) * 1000
            for label in meta["scenes"][f["scene"]]:
                g = gt.get(label)
                outs, ranked_first, covered = [], False, False
                if keep:
                    sims = feats @ texts[backbone][label]
                    best = int(np.argmax(sims))
                    if g is not None:
                        ious = [iou(masks[i], g) for i in keep]
                        covered = max(ious) > IOU_TRUE
                        ranked_first = ious[best] > IOU_TRUE
                    if float(sims[best]) >= float(rp.tau):
                        outs = [masks[keep[best]]]
                r = record(f, label, outs, g, seg_ms + enc_ms)
                r.update(covered=covered, ranked_first=ranked_first,
                         any_region=bool(g is not None and any(iou(m, g) > IOU_TRUE for m in masks)))
                out[name].append(r)
        if (n_f + 1) % 100 == 0:
            print(f"  proposers: {n_f + 1}/{len(frames)} frames", flush=True)
    return out


def summarize(name: str, rows: List[dict], min_px: int) -> Dict[str, Any]:
    vis = [r for r in rows if r["px"] >= min_px]
    unseen = [r for r in rows if r["px"] == 0]
    s = {"name": name, "n_vis": len(vis), "recall": sum(r["hit"] for r in vis) / max(len(vis), 1)}
    for tag, lo, hi in RANGES:
        sub = [r for r in vis if r["range_m"] is not None and lo < r["range_m"] <= hi]
        s[tag] = (sum(r["hit"] for r in sub), len(sub))
    outs = sum(r["n_out"] for r in rows)
    s["precision"] = sum(r["n_true"] for r in rows) / max(outs, 1)
    s["false_per_query"] = (outs - sum(r["n_true"] for r in rows)) / max(len(rows), 1)
    s["false_alarm"] = sum(r["n_out"] > 0 for r in unseen) / max(len(unseen), 1)
    s["ms"] = float(np.median([r["ms"] for r in rows])) if rows else float("nan")
    if rows and "covered" in rows[0]:
        s["covered"] = sum(r["covered"] for r in vis) / max(len(vis), 1)
        s["any_region"] = sum(r["any_region"] for r in vis) / max(len(vis), 1)
        s["ranked_first"] = sum(r["ranked_first"] for r in vis) / max(sum(r["covered"] for r in vis), 1)
    return s


def at_matched_false_alarm(name: str, rows: List[dict], min_px: int,
                           levels=(0.01, 0.03, 0.05, 0.10)) -> None:
    """Recall at the lowest score threshold whose false-alarm rate is within each level: models
    whose scores are scaled differently compared at equal cost, not at one model's threshold."""
    vis = [r for r in rows if r["px"] >= min_px]
    unseen = [r for r in rows if r["px"] == 0]
    best_true = [max((s for s, t in r["outs"] if t), default=-1.0) for r in vis]
    best_any = [max((s for s, _ in r["outs"]), default=-1.0) for r in unseen]
    cells = []
    for level in levels:
        ok = None
        for t in sorted({s for r in rows for s, _ in r["outs"]}):
            if sum(b >= t for b in best_any) / max(len(best_any), 1) <= level:
                ok = t
                break
        if ok is None:
            cells.append(f"{'-':>18s}")
            continue
        rec = sum(b >= ok for b in best_true) / max(len(best_true), 1)
        near = [b for b, r in zip(best_true, vis) if r["range_m"] is not None and r["range_m"] <= 1.5]
        cells.append(f"{100 * rec:5.1f}% ({100 * sum(b >= ok for b in near) / max(len(near), 1):5.1f}%) @{ok:.2f}")
    print(f"{name:42s} " + " ".join(cells))


def combine(det: List[dict], prop: List[dict]) -> List[dict]:
    """The pipeline's fallback: the proposal only where the detector answered nothing."""
    by = {(r["frame"], r["label"]): r for r in prop}
    out = []
    for d in det:
        p = by[(d["frame"], d["label"])]
        if d["n_out"]:
            out.append(dict(d))
        else:
            out.append(dict(d, n_out=p["n_out"], n_true=p["n_true"], hit=p["hit"], ms=d["ms"] + p["ms"]))
    return out


def print_table(sums: List[Dict[str, Any]]) -> None:
    print(f"\n{'model':42s} {'recall':>7s} " + " ".join(f"{t:>14s}" for t, _, _ in RANGES)
          + f" {'precision':>9s} {'false/q':>8s} {'false alarm':>11s} {'ms':>7s}")
    for s in sums:
        print(f"{s['name']:42s} {100 * s['recall']:6.1f}% "
              + " ".join(f"{s[t][0]:4d}/{s[t][1]:<4d}{100 * s[t][0] / max(s[t][1], 1):5.1f}%" for t, _, _ in RANGES)
              + f" {100 * s['precision']:8.1f}% {s['false_per_query']:8.3f} {100 * s['false_alarm']:10.1f}% {s['ms']:7.1f}")
    props = [s for s in sums if "covered" in s]
    if props:
        print(f"\n{'proposer':42s} {'any region':>10s} {'in band':>8s} {'ranked 1st':>10s}")
        for s in props:
            print(f"{s['name']:42s} {100 * s['any_region']:9.1f}% {100 * s['covered']:7.1f}% {100 * s['ranked_first']:9.1f}%")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", type=Path, required=True)
    ap.add_argument("--yoloe", action="append", default=[], help="NAME=weights")
    ap.add_argument("--proposer", action="append", default=[], help="NAME=backbone[:max_area_frac]")
    ap.add_argument("--sam3", action="append", default=[], help="NAME=sam3.pt (needs ultralytics >= 8.4)")
    ap.add_argument("--fastsam", help="FastSAM weights (default: the arm's region_proposal.weights)")
    ap.add_argument("--score-floor", type=float,
                    help="run the detectors down to this score, without per-class gates, and compare them "
                         "at matched false-alarm rates instead of at the arm's thresholds")
    ap.add_argument("--min-px", type=int, default=300, help="ground-truth pixels for an object to count as in view")
    ap.add_argument("--out", type=Path, help="write every (model, frame, label) row here")
    ap.add_argument("--load", type=Path, action="append", default=[], help="add rows from an earlier --out")
    args = ap.parse_args(argv)

    meta, frames = load_set(args.set)
    rows: Dict[str, List[dict]] = {}
    for path in args.load:
        rows.update(json.loads(path.read_text()))
    for spec in args.yoloe:
        name, _, weights = spec.partition("=")
        rows[name] = bench_yoloe(name, weights, args.set, meta, frames, args.score_floor)
    for spec in args.sam3:
        name, _, weights = spec.partition("=")
        rows[name] = bench_sam3(name, weights, args.set, meta, frames)
    if args.proposer:
        rows.update(bench_proposers(args.proposer, args.set, meta, frames, args.fastsam))
    if args.out:
        args.out.write_text(json.dumps(rows))
    dets = [n for n in rows if rows[n] and "covered" not in rows[n][0]]
    props = [n for n in rows if rows[n] and "covered" in rows[n][0]]
    sums = [summarize(n, rows[n], args.min_px) for n in rows]
    sums += [summarize(f"{d} + {p}", combine(rows[d], rows[p]), args.min_px) for d in dets for p in props]
    print(f"{len(frames)} frames, {sum(len(v) for v in meta['scenes'].values())} (scene, label) queries; "
          f"in view = at least {args.min_px} ground-truth px")
    print_table(sums)
    scored = [n for n in dets if "outs" in rows[n][0]]
    if scored:
        print("\nrecall (<= 1.5 m) at the lowest threshold within each false-alarm rate "
              "(queries for an object not in view that answer):")
        print(f"{'model':42s} " + " ".join(f"{'<= ' + str(int(100 * v)) + '%':>18s}" for v in (0.01, 0.03, 0.05, 0.10)))
        for n in scored:
            at_matched_false_alarm(n, rows[n], args.min_px)
    return 0


if __name__ == "__main__":
    sys.exit(main())
