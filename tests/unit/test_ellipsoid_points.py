"""scene_graph.ellipsoid: depth-point initialisation, buffer refit, 3D
association and the fused box it reports, on a ray-cast scene with known boxes."""
from __future__ import annotations

import numpy as np
import pytest

from osg.core.config import OSGConfig
from osg.core.types import CameraIntrinsics
from osg.objects.ellipsoid import Ellipsoid
from osg.objects.merge import mutual_overlap, point_overlap
from osg.objects.point_buffer import VoxelBuffer, clean_points
from osg.pipeline.objects import build_object_layer

from .conftest import make_camera
from .synthetic_scene import Box, detections, frame_at

INTR = CameraIntrinsics(fx=240.0, fy=240.0, cx=200.0, cy=150.0, width=400, height=300)
CABINET = Box("cabinet", np.array([0.0, 0.5, 0.0]), np.array([0.5, 0.5, 0.25]))


def _ecfg(**kw):
    e = OSGConfig().scene_graph.ellipsoid
    for k, v in kw.items():
        setattr(e, k, v)
    return e


def _view(box, cam_pos, bleed=0):
    T = make_camera(np.asarray(cam_pos, float), box.center)
    frame, inst = frame_at([box], INTR, T)
    return frame, detections([box], inst, frame, bleed_px=bleed)[0]


def _extent_box(e: Ellipsoid):
    return np.array([e.world_extent(np.eye(3)[i]) for i in range(3)])


SQUARE = Box("cabinet", np.array([0.0, 0.5, 0.0]), np.array([0.4, 0.5, 0.4]))


def test_points_init_centre_survives_mask_bleed_the_moments_init_does_not():
    frame, det = _view(SQUARE, [0.0, 1.3, 2.5], bleed=3)
    moments = Ellipsoid.init_from_detection(det, frame, rng=np.random.default_rng(0))
    points = Ellipsoid.init_from_points(clean_points(det, frame, _ecfg()), frame, _ecfg())
    err_m = np.linalg.norm(moments.center - SQUARE.center)
    err_p = np.linalg.norm(points.center - SQUARE.center)
    assert err_p < 0.12
    assert err_p < err_m


def test_depth_axis_rule_is_a_guess_one_view_cannot_settle():
    """A 1.0 x 0.5 cabinet seen face-on. Barely above its top (1.3 m), no rule
    sees its depth and every one misplaces the centre by ~0.24 m. From 2.3 m
    the top surface is in view and "thickness" reads it, while "lateral" still
    assumes it is as deep as it is wide. Which rule wins on real objects at the
    robot's real camera height is measured (the depth_axis sweep,
    docs/history/AB_RESULTS.md), not assumed here."""
    def err(cam_y, rule):
        frame, det = _view(CABINET, [0.0, cam_y, 2.0])
        e = _ecfg(depth_axis=rule)
        ell = Ellipsoid.init_from_points(clean_points(det, frame, e), frame, e)
        return np.linalg.norm(ell.center - CABINET.center)
    assert err(1.3, "lateral") > 0.2 and err(1.3, "thickness") > 0.2
    assert err(2.3, "thickness") < 0.1 < err(2.3, "lateral")


def test_points_init_is_gravity_aligned_and_sized_like_the_box():
    frame, det = _view(CABINET, [0.0, 1.6, 2.5])           # looking down at it
    e = Ellipsoid.init_from_points(clean_points(det, frame, _ecfg()), frame, _ecfg())
    assert abs(e.R[:, 1] @ np.array([0.0, 1.0, 0.0])) == pytest.approx(1.0)   # up is up
    ext = _extent_box(e)
    assert ext[0] == pytest.approx(CABINET.half[0], rel=0.25)   # width, seen
    assert ext[1] == pytest.approx(CABINET.half[1], rel=0.30)   # height, seen


def test_buffer_refit_from_two_sides_recovers_depth():
    buf = VoxelBuffer(0.03)
    dirs = []
    ecfg = _ecfg()
    for pos in ([0.0, 1.3, 2.5], [2.5, 1.3, 0.2], [-2.0, 1.3, -1.5]):
        frame, det = _view(CABINET, pos)
        pts = clean_points(det, frame, ecfg)
        buf.add(pts.world)
        d = pts.world.mean(axis=0) - frame.camera_position
        dirs.append(np.array([d[0], d[2]]) / np.linalg.norm([d[0], d[2]]))
    e = Ellipsoid.fit_points(buf.points(), np.asarray(dirs), ecfg)
    ext = np.sort(_extent_box(e)[[0, 2]])
    assert ext[0] == pytest.approx(0.25, rel=0.35)
    assert ext[1] == pytest.approx(0.5, rel=0.25)
    assert np.linalg.norm(e.center - CABINET.center) < 0.1


def test_voxel_buffer_compress_and_roundtrip():
    rng = np.random.default_rng(0)
    buf = VoxelBuffer(0.02)
    buf.add(rng.uniform(-0.5, 0.5, size=(5000, 3)))
    n0 = len(buf)
    buf.compress(256)
    assert len(buf) <= 256 < n0
    back = VoxelBuffer.from_record(buf.to_record())
    assert np.allclose(np.sort(back.points(), axis=0), np.sort(buf.points(), axis=0))


def test_moved_object_does_not_overlap_its_ghost():
    """The ghost rule: half a metre away is a different place, not the same object."""
    mug = Box("mug", np.array([0.0, 0.8, 0.0]), np.array([0.05, 0.06, 0.05]))
    moved = Box("mug", np.array([0.5, 0.8, 0.0]), np.array([0.05, 0.06, 0.05]))
    layer = build_object_layer(_cfg(buffer=True, init="points"))
    for b in (mug, moved):
        frame, det = _view(b, [b.center[0], 1.3, 1.2])
        layer.update(frame, [det], floor_key=0)
    a, b = list(layer._tracks.values())
    assert mutual_overlap(a, b, 1.25) == 0.0


def _cfg(**kw):
    cfg = OSGConfig()
    cfg.scene_graph.min_det_bbox_px = 0.0
    for k, v in kw.items():
        setattr(cfg.scene_graph.ellipsoid, k, v)
    return cfg


def _orbit_tracks(cfg, box, n=10, bleed=3):
    layer = build_object_layer(cfg)
    for k in range(n):
        a = -0.6 + 1.2 * k / (n - 1)
        pos = np.array([2.6 * np.sin(a), 1.35, 2.6 * np.cos(a)])
        T = make_camera(pos, box.center)
        frame, inst = frame_at([box], INTR, T, frame_id=k)
        layer.update(frame, detections([box], inst, frame, bleed_px=bleed), floor_key=0)
    return layer


def test_default_group_changes_nothing():
    """`_geo` off: the layer is the layer as measured."""
    a = _orbit_tracks(OSGConfig(), CABINET)
    cfg = OSGConfig()
    cfg.scene_graph.ellipsoid.voxel_m = 0.5             # a knob nothing reads while the buffer is off
    b = _orbit_tracks(cfg, CABINET)
    assert not b._geo
    for ta, tb in zip(a._tracks.values(), b._tracks.values()):
        assert np.array_equal(ta.ellipsoid.center, tb.ellipsoid.center)
        assert np.array_equal(ta.ellipsoid.axes, tb.ellipsoid.axes)


def test_points_path_builds_one_accurate_track_over_an_orbit():
    layer = _orbit_tracks(_cfg(init="points", buffer=True, refine_mode="points",
                               assoc_3d_overlap=0.3), CABINET)
    tracks = list(layer._tracks.values())
    assert len(tracks) == 1
    assert np.linalg.norm(tracks[0].ellipsoid.center - CABINET.center) < 0.1


def test_point_overlap_counts_points_inside_the_inflated_ellipsoid():
    from osg.objects.association import ObjectTrack

    t = ObjectTrack(id=0, label="x", ellipsoid=Ellipsoid(np.zeros(3), np.ones(3) * 0.5, np.eye(3)))
    inside = np.array([[0.1, 0.0, 0.0], [0.0, 0.3, 0.0]])
    outside = np.array([[2.0, 0.0, 0.0], [0.0, 0.0, -3.0]])
    assert point_overlap(t, np.vstack([inside, outside]), 1.0) == pytest.approx(0.5)


def test_voxel_overlap_ignores_an_oversized_ellipsoid():
    """Round 1's over-merge: an ellipsoid grown too big contains its
    same-label neighbour's points; the neighbour's surface is still nowhere
    near the track's own buffered surface."""
    from osg.objects.association import ObjectTrack

    buf = VoxelBuffer(0.03)
    rng = np.random.default_rng(0)
    buf.add(rng.uniform([-0.25, 0.0, -0.25], [0.25, 0.9, 0.25], size=(2000, 3)))
    t = ObjectTrack(id=0, label="chair", buffer=buf,
                    ellipsoid=Ellipsoid(np.array([0.5, 0.45, 0.0]), np.array([1.2, 0.6, 0.6]), np.eye(3)))
    neighbour = rng.uniform([0.75, 0.0, -0.25], [1.25, 0.9, 0.25], size=(500, 3))
    assert point_overlap(t, neighbour, 1.25) > 0.9
    assert point_overlap(t, neighbour, 1.25, mode="voxel") == 0.0
    own = rng.uniform([-0.2, 0.1, -0.2], [0.2, 0.8, 0.2], size=(300, 3))
    assert point_overlap(t, own, 1.25, mode="voxel") > 0.95


def test_the_move_limit_refuses_a_points_refit_that_jumps():
    """A track whose ellipsoid sits 1 m from its buffered surface: the centre
    move limit refuses the refit; with the limit off it is taken."""
    from osg.objects.association import ObjectTrack

    def refit(move):
        layer = build_object_layer(_cfg(init="points", buffer=True, refine_mode="points",
                                        depth_max_center_move_m=move))
        buf = VoxelBuffer(0.03)
        rng = np.random.default_rng(2)
        for _ in range(2):
            buf.add(rng.uniform([-0.25, 0.0, -0.25], [0.25, 0.8, 0.25], size=(800, 3)))
        buf.view_dirs = [np.array([0.0, -1.0]), np.array([1.0, 0.0])]
        t = ObjectTrack(id=0, label="cabinet", buffer=buf,
                        ellipsoid=Ellipsoid(np.array([0.0, 0.4, -1.0]), np.array([0.25, 0.4, 0.25]), np.eye(3)))
        return layer._refine_geo(t)
    assert refit(-1.0) is None                      # -1: the 2D refine's 0.5 m limit
    ell = refit(0.0)                                # 0: no limit
    assert ell is not None and np.linalg.norm(ell.center - np.array([0.0, 0.4, 0.0])) < 0.1


def test_manhattan_frame_recovers_a_rotated_room():
    """The same depth image, its world frame turned 20 deg about up: the walls'
    dominant direction must come back as 20 deg (modulo 90)."""
    import math

    from osg.objects.point_buffer import ManhattanFrame

    frame, _ = frame_at([CABINET], INTR, make_camera(np.array([0.3, 1.3, 2.4]), CABINET.center))
    for turn in (0.0, 20.0):
        a = math.radians(turn)
        Ry = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])
        T = frame.T_wc.copy()
        T[:3, :3] = Ry @ T[:3, :3]
        mf = ManhattanFrame(stride=4)
        mf.add(type(frame)(**{**frame.__dict__, "T_wc": T}))
        got = math.degrees(mf.yaw) % 90.0
        assert min(abs(got - turn), 90.0 - abs(got - turn)) < 2.5


def test_snap_yaw_picks_the_nearest_of_four():
    import math

    from osg.objects.ellipsoid import snap_yaw

    y = math.radians(10.0)
    v = snap_yaw(np.array([math.cos(math.radians(95)), 0.0, math.sin(math.radians(95))]), y)
    assert math.degrees(math.atan2(v[2], v[0])) == pytest.approx(100.0)


def test_assoc_2d_reassign_hands_the_detection_to_the_neighbour_that_holds_it():
    from types import SimpleNamespace

    from osg.objects.association import ObjectTrack

    layer = build_object_layer(_cfg(init="points", buffer=True, overlap_mode="voxel",
                                    assoc_3d_overlap=0.3, assoc_2d_reassign=0.1))
    rng = np.random.default_rng(4)
    tracks = []
    for k, x0 in enumerate((0.0, 0.9)):
        buf = VoxelBuffer(0.03)
        buf.add(rng.uniform([x0 - 0.25, 0.0, -0.25], [x0 + 0.25, 0.9, 0.25], size=(1500, 3)))
        t = ObjectTrack(id=k, label="chair", buffer=buf,
                        ellipsoid=Ellipsoid(np.array([x0, 0.45, 0.0]), np.array([0.25, 0.45, 0.25]), np.eye(3)))
        layer._tracks[k] = t
        tracks.append(t)
    on_second = SimpleNamespace(world=rng.uniform([0.7, 0.1, -0.2], [1.1, 0.8, 0.2], size=(300, 3)))
    far = SimpleNamespace(world=on_second.world + np.array([5.0, 0.0, 0.0]))
    dets = [SimpleNamespace(source="detector")] * 2
    out = layer._reassign_2d([(0, 0), (1, 0)], dets, {0: on_second, 1: far}, tracks, lambda d: False)
    assert out[0] == (0, 1)          # the neighbour holds its points
    assert out[1] == (1, 0)          # nobody does: the match stands, no new track


def test_buffer_merge_across_voxel_sizes_keeps_points_where_they_are():
    # A snapshot's compressed summary (coarse voxels) absorbing a fresh 3 cm
    # buffer: the fresh keys must not be read as coarse indices.
    coarse = VoxelBuffer(0.03)
    coarse.add(np.random.default_rng(0).uniform([0, 0, 0], [0.5, 0.5, 0.5], size=(2000, 3)))
    coarse.compress(16)
    fresh = VoxelBuffer(0.03)
    near = np.array([[2.0, 0.2, 0.2], [2.01, 0.21, 0.2]])
    fresh.add(near)
    coarse.merge(fresh)
    assert coarse.contains(near, dilate=0).all()
    assert not coarse.contains(np.array([[2.0 * coarse.voxel_m / 0.03, 0.2, 0.2]]), dilate=0).any()
    pts = coarse.points()
    assert np.min(np.linalg.norm(pts - near.mean(axis=0), axis=1)) < 0.02


# ---------------------------------------------- fused geometry, reported (S81, S82)


def test_fused_box_without_erosion_takes_in_the_floor_a_mask_bleeds_onto():
    # The box stands on the floor and its masks bleed 3 px: the bled floor points
    # touch the box's own, so no DBSCAN radius separates them.
    layer = _orbit_tracks(_cfg(init="points", buffer=True, fuse_report=True, overlap_mode="voxel",
                               assoc_3d_overlap=0.3, fuse_erode_px=0), CABINET)
    (t,) = layer._tracks.values()
    assert t.extent.axes[0] > CABINET.half[0] + 0.2


def test_fused_box_is_the_box_seen_over_an_orbit():
    layer = _orbit_tracks(_cfg(init="points", buffer=True, fuse_report=True, overlap_mode="voxel",
                               assoc_3d_overlap=0.3, fuse_erode_px=3), CABINET)
    tracks = list(layer._tracks.values())
    assert len(tracks) == 1
    e = tracks[0].extent
    assert np.array_equal(e.R, np.eye(3))
    assert np.linalg.norm(e.center[:2] - CABINET.center[:2]) < 0.05
    # x and y are seen whole; depth only from the front and the two sides.
    assert np.all(np.abs(e.axes[:2] - CABINET.half[:2]) < 0.06)
    assert 0.5 * CABINET.half[2] < e.axes[2] < CABINET.half[2] + 0.05
    assert layer.funnel["report_refits"] >= 1


def test_fused_buffer_rekeys_a_coarse_snapshot_summary():
    from osg.objects.association import ObjectTrack

    layer = build_object_layer(_cfg(init="points", buffer=True, fuse_report=True))
    coarse = VoxelBuffer(0.2)
    coarse.add(np.array([[0.1, 0.5, 0.1], [0.3, 0.5, 0.1]]))
    t = ObjectTrack(id=0, label="cabinet", fuse_buffer=coarse,
                    ellipsoid=Ellipsoid(CABINET.center.copy(), CABINET.half.copy(), np.eye(3)))
    frame, det = _view(CABINET, [0.0, 1.35, 2.6])
    layer._buffer_view(t, det, frame, None)
    assert t.fuse_buffer.voxel_m == pytest.approx(0.025)
    assert t.fuse_buffer.contains(np.array([[0.1, 0.5, 0.1], [0.3, 0.5, 0.1]]), dilate=0).all()


def _box_track(tid, label, lo, hi, frames=(), n=3000, seed=0):
    from osg.objects.association import ObjectTrack, Observation

    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    buf = VoxelBuffer(0.025)
    buf.add(rng.uniform(lo, hi, size=(n, 3)))
    t = ObjectTrack(id=tid, label=label, buffer=buf,
                    ellipsoid=Ellipsoid(0.5 * (lo + hi), 0.5 * (hi - lo), np.eye(3)))
    t.observations = [Observation(frame_id=int(f), mu=np.zeros(2), cov=np.eye(2), K=np.eye(3),
                                  T_cw=np.eye(4), mean_depth=1.0) for f in frames]
    return t


def test_fuse_report_keeps_the_ellipsoid_and_reports_the_fused_box():
    """`fuse_report`: association geometry is the layer as it was; the box
    the map reports is the fused one, and it survives a snapshot."""
    from osg.graph.map_store import _track_from_record, _track_record

    kw = dict(init="points", buffer=True, overlap_mode="voxel", assoc_3d_overlap=0.3, fuse_erode_px=3)
    off = _orbit_tracks(_cfg(**kw), CABINET)
    on = _orbit_tracks(_cfg(fuse_report=True, **kw), CABINET)
    assert len(on._tracks) == len(off._tracks) == 1
    a, b = next(iter(off._tracks.values())), next(iter(on._tracks.values()))
    for name in ("center", "axes", "R"):
        assert np.array_equal(getattr(a.ellipsoid, name), getattr(b.ellipsoid, name))
    assert a.extent is None and on.extent_of(b) is b.extent
    e = b.extent
    assert np.linalg.norm(e.center[:2] - CABINET.center[:2]) < 0.05
    assert np.all(np.abs(e.axes[:2] - CABINET.half[:2]) < 0.06)
    assert on.funnel["report_refits"] >= 1

    rec = _track_record(b)
    assert "extent" not in _track_record(a) and "fuse_vox" not in _track_record(a)
    back = _track_from_record(rec)
    assert np.allclose(back.extent.center, e.center) and np.allclose(back.extent.axes, e.axes)
    assert back.fuse_buffer is not None and len(back.fuse_buffer) > 0


def test_fuse_report_reports_the_cluster_association_placed_not_the_biggest():
    """A buffer that also took a far detection of another object (2D
    association matches in the image, not in depth) reports the cluster the
    ellipsoid sits on; one with no cluster yet reports nothing new."""
    from osg.objects.association import ObjectTrack

    layer = build_object_layer(_cfg(init="points", buffer=True, fuse_report=True))
    rng = np.random.default_rng(0)
    buf = VoxelBuffer(0.025)
    buf.add(rng.uniform([0, 0, 0], [0.3, 0.3, 0.3], size=(800, 3)))           # the object
    buf.add(rng.uniform([4, 0, 3], [5, 0.8, 4], size=(6000, 3)))              # a far, bigger one
    t = ObjectTrack(id=0, label="chair", fuse_buffer=buf,
                    ellipsoid=Ellipsoid(np.array([0.15, 0.15, 0.15]), np.full(3, 0.12), np.eye(3)))
    layer._report_refit(t, force=True)
    assert np.linalg.norm(t.extent.center - [0.15, 0.15, 0.15]) < 0.03

    sparse = VoxelBuffer(0.025)
    sparse.add(np.array([[0, 0, 0], [0, 0, 0.5], [0, 0, 1.0], [0.5, 0, 0]] * 2, float) + rng.normal(0, 1e-3, (8, 3)))
    u = ObjectTrack(id=1, label="stool", fuse_buffer=sparse,
                    ellipsoid=Ellipsoid(np.zeros(3), np.full(3, 0.05), np.eye(3)))
    layer._report_refit(u, force=True)
    assert u.extent is None and layer.extent_of(u) is u.ellipsoid


def test_fuse_report_is_what_the_map_reads():
    """`center_of` (goals, approach, stop gate) and the scene graph's container
    geometry read the reported box; a linked component averages the reports."""
    from osg.graph import containers
    from osg.objects.linking import reported_geometry

    layer = build_object_layer(_cfg(init="points", buffer=True, fuse_report=True))
    a = _box_track(0, "sofa", [0, 0, 0], [1, 0.8, 1])
    b = _box_track(1, "sofa", [1, 0, 0], [2, 0.8, 1], seed=1)
    a.linked_ids, b.linked_ids = {1}, {0}
    layer._tracks.update({0: a, 1: b})
    before = layer.center_of(a).copy()
    assert reported_geometry(a) is a.ellipsoid
    a.extent = Ellipsoid(np.array([0.5, 0.6, 0.5]), np.array([0.5, 0.6, 0.5]), np.eye(3))
    assert reported_geometry(a) is a.extent and layer.extent_of(a) is a.extent
    assert layer.center_of(a)[1] == pytest.approx(0.5) and before[1] == pytest.approx(0.4)
    assert containers.top_height(a.extent.center, reported_geometry(a)) == pytest.approx(1.2)
    assert reported_geometry(None) is None
