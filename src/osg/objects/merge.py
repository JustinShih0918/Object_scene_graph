"""Telling one object's tracks apart from two objects' -- by the space they fill.

Projection association (objects/association.py) asks whether a detection's
ellipse looks like a track's projected ellipse. It fails exactly when the
track's ellipsoid is wrong: the projection then misses the IoU gate and the
same object starts a second track. These tests ask a question the bad
ellipsoid cannot spoil as easily -- do this detection's depth points lie
where the track's own points (or its ellipsoid, inflated) already are?

The same measure keeps the ghost rule of linking.relink
(docs/history/DYNAMIC_SCENES.md): an object moved half a metre leaves its old
track's points where it WAS, and the new points do not overlap them, so the
two are never merged -- unlike a 1 m centre radius, which merges them.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from ..core.labels import normalize_label
from .association import ObjectTrack

_PROBE_POINTS = 300


def _probe(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, float)
    if len(pts) <= _PROBE_POINTS:
        return pts
    return pts[np.linspace(0, len(pts) - 1, _PROBE_POINTS).astype(int)]


def surface_samples(track: ObjectTrack, n: int = 64) -> np.ndarray:
    """A track's buffered points, or (no buffer) points on its ellipsoid."""
    buf = getattr(track, "buffer", None)
    if buf is not None and len(buf):
        return buf.points()
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    unit = np.stack([np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)], axis=1)
    e = track.ellipsoid
    return (unit * e.axes) @ e.R.T + e.center


def point_overlap(track: ObjectTrack, pts: np.ndarray, inflate: float,
                  mode: str = "ellipsoid", dilate: int = 1) -> float:
    """Share of `pts` inside the track's ellipsoid scaled by `inflate`, or in
    (one voxel of) its buffer. `mode="voxel"`: the buffer only, so a track
    with no buffered surface overlaps nothing."""
    pts = _probe(pts)
    if not len(pts):
        return 0.0
    buf = getattr(track, "buffer", None)
    if mode == "voxel":
        if buf is None or not len(buf):
            return 0.0
        return float(buf.contains(pts, dilate=dilate).mean())
    e = track.ellipsoid
    q = ((pts - e.center) @ e.R) / (e.axes * float(inflate))
    inside = np.linalg.norm(q, axis=1) <= 1.0
    if buf is not None and len(buf):
        rest = ~inside
        if rest.any():
            inside[rest] = buf.contains(pts[rest], dilate=dilate)
    return float(inside.mean())


def same_label(a: str, b: str, normalize: bool) -> bool:
    return normalize_label(a) == normalize_label(b) if normalize else a == b


def associate_3d(
    unmatched: Sequence[Tuple[int, str, np.ndarray]],
    tracks: Sequence[ObjectTrack],
    taken: set,
    min_overlap: float,
    inflate: float,
    normalize: bool,
    mode: str = "ellipsoid",
    dilate: int = 1,
) -> Dict[int, int]:
    """{detection index: track id} for detections the projection test left
    unmatched, greedy by overlap. `taken` holds the tracks already matched
    this frame: one detection per track per frame, as in DataAssociator."""
    pairs = []
    for i, label, pts in unmatched:
        if pts is None or not len(pts):
            continue
        for t in tracks:
            if t.id in taken or t.proposal_only or not same_label(t.label, label, normalize):
                continue
            ov = point_overlap(t, pts, inflate, mode, dilate)
            if ov >= min_overlap:
                pairs.append((ov, i, t.id))
    pairs.sort(key=lambda p: (-p[0], p[1], p[2]))
    out: Dict[int, int] = {}
    used = set(taken)
    for ov, i, tid in pairs:
        if i in out or tid in used:
            continue
        out[i] = tid
        used.add(tid)
    return out


def mutual_overlap(a: ObjectTrack, b: ObjectTrack, inflate: float,
                   mode: str = "ellipsoid", dilate: int = 1) -> float:
    """The larger of the two one-way overlaps: a fragment lies inside the
    whole even though the whole does not lie inside the fragment."""
    return max(point_overlap(b, surface_samples(a), inflate, mode, dilate),
               point_overlap(a, surface_samples(b), inflate, mode, dilate))
