"""ByteTrack wrapper plus the per-track recognition state (votes, best crop, decision)."""
from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass, field

import numpy as np
import torch
from ultralytics.trackers.byte_tracker import BYTETracker

from .detector import Detections


def make_tracker(high_thresh: float, buffer: int) -> BYTETracker:
    """`buffer` = frames a lost track is kept alive."""
    args = Namespace(tracker_type="bytetrack", track_high_thresh=high_thresh, track_low_thresh=0.1,
                     new_track_thresh=high_thresh, track_buffer=buffer, match_thresh=0.8, fuse_score=True)
    return BYTETracker(args)


@dataclass
class TrackObs:
    """One tracked box in the current frame (pixel coordinates)."""
    track_id: int
    xyxy: np.ndarray
    score: float
    cls: int


INSTANT_CONF = 0.6   # a new object this clear is shown on its first detection (ByteTrack waits for a second one)


def run_tracker(tracker: BYTETracker, dets: Detections, instant_conf: float | None = INSTANT_CONF) -> list[TrackObs]:
    out = tracker.update(dets)
    if instant_conf is not None:   # confirm clear new tracks at once: a person who walks in is boxed ~1 detection sooner
        new = [t for t in tracker.tracked_stracks if not t.is_activated and t.score >= instant_conf]
        for t in new:
            t.is_activated = True
        if new:
            out = np.concatenate([np.asarray(out, np.float32).reshape(-1, len(new[0].result)),
                                  np.asarray([t.result for t in new], np.float32)])
    obs = []
    for row in out:
        x1, y1, x2, y2, tid, score, cls = row[:7]
        obs.append(TrackObs(int(tid), np.array([x1, y1, x2, y2], np.float32), float(score), int(cls)))
    return obs


# Frames (track age) at which a track is embedded: 1, 3, 6, 10, 15, 21, ... (gaps grow by one).
def embed_due(age: int, next_at: int) -> bool:
    return age >= next_at


@dataclass
class TrackState:
    track_id: int
    first_frame: int
    last_frame: int
    last_time: float = 0.0                    # video time of the last observation
    age: int = 0
    votes: list[torch.Tensor] = field(default_factory=list)     # [D] embeddings
    next_embed_at: int = 1
    embed_gap: int = 2
    cls_votes: dict[int, float] = field(default_factory=dict)  # detector class -> summed confidence
    max_conf: float = 0.0
    last_box: np.ndarray | None = None      # normalised xyxy
    best_crop: np.ndarray | None = None     # BGR, <= 320 px, for the snapshot
    best_crop_full: np.ndarray | None = None  # BGR, for training-crop collection
    best_crop_score: float = -1.0
    # counting
    counted: bool = False
    count_frame: int = -1
    count_time: float = 0.0
    count_wall: str = ""
    count_box: np.ndarray | None = None
    emitted: bool = False
    decision: object = None
    label: str = ""                          # for the preview overlay

    def observe(self, frame_idx: int, box_norm: np.ndarray, conf: float, cls: int):
        self.last_frame = frame_idx
        self.age += 1
        self.last_box = box_norm
        self.max_conf = max(self.max_conf, conf)
        self.cls_votes[cls] = self.cls_votes.get(cls, 0.0) + conf

    def add_vote(self, emb: torch.Tensor):
        self.votes.append(emb)
        self.next_embed_at = self.age + self.embed_gap
        self.embed_gap += 1

    @property
    def detector_class(self) -> int:
        return max(self.cls_votes, key=self.cls_votes.get) if self.cls_votes else -1

    def votes_tensor(self) -> torch.Tensor:
        return torch.stack(self.votes) if self.votes else torch.zeros((0, 1), device="cuda")


def crop_quality(xyxy: np.ndarray, conf: float, w: int, h: int, edge: int = 3, min_side: int = 24) -> float:
    """< 0 = do not use. Prefer large, confidently detected boxes fully inside the frame."""
    x1, y1, x2, y2 = xyxy
    bw, bh = x2 - x1, y2 - y1
    if min(bw, bh) < min_side:
        return -1.0
    if x1 <= edge or y1 <= edge or x2 >= w - edge or y2 >= h - edge:
        return -1.0
    return float(conf) * float(np.sqrt(bw * bh))


def sharpness(crop: np.ndarray) -> float:
    import cv2

    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())
