"""The "objects that return" scenario (Stage 2 planned test, bounded vs absorbing).

On a relocation episode the target starts where it was moved to. The map says it
is at its prior pose A. Once the agent has given up on A -- every prior-map
target track within `ycb.return_track_radius_m` of A has presence below the
candidacy bar or is withdrawn by identity -- and A is out of view, the harness
puts the object back at A (`YCBAuthoredEnv.return_target`), and stops are
scored there. A filter that never absorbs can restore the track at A from the
next detection; an absorbing one cannot. The trigger reads the agent's beliefs
but never changes them.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..core.labels import same_label


class ReturnTrigger:
    def __init__(self, cfg, env, target: str) -> None:
        self.env = env
        self.target = str(target)
        self.radius = float(cfg.ycb.return_track_radius_m)
        self.block_m = float(cfg.ycb.return_block_m)
        self.bar = float(cfg.scene_graph.presence.min_presence)
        self.max_rej = int(cfg.scene_graph.presence.max_identity_rejections)
        self.prior: Optional[np.ndarray] = env.prior_position()
        self.done = self.prior is None
        self.armed_at: Optional[int] = None  # first step every track at A was given up
        self.n_tracks = 0

    def _given_up(self, track) -> bool:
        presence = getattr(track, "presence", None)
        if presence is not None and float(presence.p) < self.bar:
            return True
        if int(getattr(track, "identity_rejections", 0) or 0) >= self.max_rej:
            return True
        return int(getattr(track, "failed_attempts", 0) or 0) > 0

    def step(self, agent, frame, step: int) -> None:
        if self.done:
            return
        layer = agent.object_layer
        near = []
        for track in layer.tracks():
            if not getattr(track, "from_prior", False):
                continue
            if not same_label(getattr(track, "label", ""), self.target):
                continue
            c = np.asarray(layer.center_of(track), dtype=float)
            if abs(c[1] - self.prior[1]) > 1.0:
                continue
            if float(np.hypot(c[0] - self.prior[0], c[2] - self.prior[2])) <= self.radius:
                near.append(track)
        self.n_tracks = max(self.n_tracks, len(near))
        if not near or not all(self._given_up(t) for t in near):
            return
        if self.armed_at is None:
            self.armed_at = int(step)
        if self.env.position_in_view(frame, self.prior):
            return  # never teleport in front of the camera
        self.env.return_target(block_m=self.block_m)
        self.done = True

    def summary(self) -> dict:
        return {"armed_at": self.armed_at, "prior_tracks_near": self.n_tracks}
