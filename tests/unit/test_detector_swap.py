"""The default arm's served detectors, swapped for a local YOLOE-11s.

`detector: yoloe_query` puts YOLOE prompted with the query alone in D-FINE's
place, and YOLOE prompted with "stairs" in GroundingDINO's place in the stair
fusion, so the default calls one served model (BLIP-2). Every preset measured on
the served stack pins `detector: dfine`; the final arms of both benchmarks run
on `llm: none`. The YOLOE models here are fakes: ultralytics is a GPU away.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from osg.core.config import register_configs
from osg.core.types import Detection
from osg.perception.detector import YoloeQueryDetector, YoloeStairDetector

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def _compose(*overrides):
    register_configs()
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        return compose(config_name="config", overrides=list(overrides))


class _FakeYoloe:
    """What `YoloeDetector` answers, without the model."""

    def __init__(self, dets=None):
        self.prompts = []
        self.dets = list(dets or [])

    def set_vocabulary(self, classes):
        self.prompts.append(list(classes))

    def detect(self, rgb):
        return [Detection(label=d.label, score=d.score, bbox_xyxy=d.bbox_xyxy, mask=d.mask)
                for d in self.dets]


def _det(label, score, cols):
    mask = np.zeros((4, 6), bool)
    mask[:, cols] = True
    return Detection(label=label, score=score, bbox_xyxy=np.array([0.0, 0.0, 6.0, 4.0]), mask=mask)


def test_the_query_detector_prompts_the_query_alone_and_labels_every_box_with_it():
    inner = _FakeYoloe([_det("tv monitor", 0.6, 1), _det("tv", 0.4, 2)])
    det = YoloeQueryDetector(inner=inner)
    # `navigation/agent.py` passes the query first, then the 40-class vocabulary.
    det.set_vocabulary(["tv_monitor", "chair", "sofa"])
    assert inner.prompts == [["tv monitor"]]
    out = det.detect(np.zeros((4, 6, 3), np.uint8))
    assert [d.label for d in out] == ["tv monitor", "tv monitor"]
    assert det.last_weak == [] and det.n_calls == 1


def test_the_query_detector_keeps_its_own_masks_and_has_no_mask_labels_to_skip():
    inner = _FakeYoloe([_det("bowl", 0.9, 3)])
    det = YoloeQueryDetector(inner=inner)
    det.set_vocabulary(["bowl"])
    det.set_mask_labels(["bowl", "stairs"])          # D-FINE's knob: nothing to do here
    (only,) = det.detect(np.zeros((4, 6, 3), np.uint8))
    assert only.mask[:, 3].all() and only.mask.sum() == 4


def test_the_query_detector_without_a_query_sees_nothing():
    det = YoloeQueryDetector(inner=_FakeYoloe([_det("bowl", 0.9, 3)]))
    assert det.detect(np.zeros((4, 6, 3), np.uint8)) == []


def test_the_stair_detector_unions_every_stairs_mask():
    inner = _FakeYoloe([_det("stairs", 0.06, 0), _det("stairs", 0.4, 5)])
    stairs = YoloeStairDetector(inner=inner)
    assert inner.prompts == [["stairs"]]
    m = stairs.mask(np.zeros((4, 6, 3), np.uint8))
    assert m.dtype == bool and m[:, 0].all() and m[:, 5].all() and m.sum() == 8


def test_the_stair_detector_answers_none_without_stairs():
    assert YoloeStairDetector(inner=_FakeYoloe()).mask(np.zeros((4, 6, 3), np.uint8)) is None


def test_the_default_detects_targets_and_stairs_with_yoloe_11s():
    cfg = _compose()
    assert cfg.agent.policy == "ascentnav"
    assert (cfg.detector.name, cfg.detector.weights, cfg.detector.conf, cfg.detector.imgsz) == (
        "yoloe_query", "data/weights/yoloe-11s-seg.pt", 0.3, 640)
    assert (cfg.detector.stair_detector, cfg.detector.stair_weights, cfg.detector.stair_conf) == (
        "yoloe", "data/weights/yoloe-11s-seg.pt", 0.05)


@pytest.mark.parametrize("preset", [
    "ascentnav", "final_sensor", "mfv2_ascent", "mf5_mapping_both", "objsearch_no_llm",
    "objsearch_climb", "objsearch_storey", "objsearch_relay", "nav2_habitat",
    "archive/dualmap_protocol_ascent",
])
def test_what_was_measured_on_the_served_stack_still_runs_on_it(preset):
    cfg = _compose(f"+experiment={preset}")
    assert (cfg.detector.name, cfg.detector.stair_detector) == ("dfine", "gdino")


def test_the_stair_detector_follows_the_detector_group(monkeypatch):
    from osg.pipeline import components

    made = []
    monkeypatch.setattr("osg.perception.detector.YoloeStairDetector",
                        lambda **kw: made.append(kw) or "yoloe-stairs")
    assert components.build_stair_detector(_compose()) == "yoloe-stairs"
    assert made[0]["prompt"] == "stairs" and made[0]["conf"] == 0.05
    served = components.build_stair_detector(_compose("detector=dfine"))
    assert type(served).__name__ == "GroundingDinoStairDetector"
    assert components.build_stair_detector(_compose("agent.policy=nav_agent")) is None
    with pytest.raises(ValueError):
        components.build_stair_detector(_compose("detector.stair_detector=sam"))


def _probed(monkeypatch, cfg):
    from osg.pipeline import components

    seen = {}
    monkeypatch.setattr("osg.perception.ascent_models.probe_perception_servers",
                        lambda endpoints, **kw: seen.update(endpoints))
    components.probe_served_models(cfg)
    return sorted(seen)


def test_the_default_probes_blip2_alone(monkeypatch):
    assert _probed(monkeypatch, _compose()) == ["blip2itm"]


def test_the_served_stack_still_probes_every_server_it_calls(monkeypatch):
    assert _probed(monkeypatch, _compose("+experiment=objsearch_no_llm")) == [
        "blip2itm", "dfine", "gdino", "mobile_sam"]


@pytest.mark.parametrize("slim, parent", [
    ("mfv2_osg_slim", "mfv2_osg_vet_live_no_floor_llm"),
    ("dualmap_osg_slim", "dualmap_osg_nudge"),
])
def test_the_final_arms_run_without_any_llm_and_change_nothing_else(slim, parent):
    a = OmegaConf.to_container(_compose(f"+experiment={slim}"), resolve=False)
    b = OmegaConf.to_container(_compose(f"+experiment={parent}"), resolve=False)
    assert (a["llm"]["base_url"], a["llm"]["api_key"], a["llm"]["text_model"]) == ("", "", "")
    assert a["exploration"]["floor_llm"] is False and a["verification"]["enabled"] is False
    assert a["exploration"]["frontier_text_scorer"] == "disabled"
    for c in (a, b):
        c.pop("llm")
        c.pop("experiment", None)
    assert a == b


def test_without_an_llm_the_affinity_prior_answers_from_its_cache_only(tmp_path):
    from osg.pipeline.beliefs import build_affinity_prior

    cache = tmp_path / "affinity.json"
    cache.write_text('{"bowl": ["table", "counter"]}')
    cfg = _compose("+experiment=dualmap_osg_slim", f"exploration.affinity_cache={cache}")
    prior = build_affinity_prior(cfg)
    assert prior.client is None
    assert prior("bowl") == ["table", "counter"]
    assert prior("cracker box") is None and prior.n_calls == 0
