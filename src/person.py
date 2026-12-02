from collections import Counter, defaultdict, deque

import numpy as np


class Person:
    """Everything we remember about one tracked person between frames."""

    def __init__(self, cfg, fps):
        self.cfg = cfg

        self.box = None            # smoothed box (float)
        self.kp = None             # smoothed keypoints
        self.last_seen = -1
        self.last_h = 1

        self.samples = []          # head pose samples for the baseline
        self.base_yaw = None
        self.base_pitch = None
        self.dyaw = 0.0
        self.dpitch = 0.0
        self.look_dir = 0          # -1 left, +1 right, 0 straight

        vote_len = max(int(cfg.vote_sec * fps), 3)
        self.votes = {e: deque(maxlen=vote_len) for e in cfg.events}
        self.timers = defaultdict(float)
        self.active = set()
        self.counts = Counter()
        self.risk = 0.0
        self.level = 0             # 0 normal, 1 review, 2 risk

        self.feet_hist = deque(maxlen=max(int(cfg.examiner_window_sec * fps), 5))

    @property
    def calibrated(self):
        return self.base_yaw is not None

    def smooth_box(self, box):
        box = box.astype(float)
        a = self.cfg.box_smooth
        self.box = box if self.box is None else a * self.box + (1 - a) * box
        return self.box.astype(int)

    def smooth_keypoints(self, kp):
        if self.kp is None:
            self.kp = kp.copy()
            return self.kp
        # only smooth points we trust, otherwise a bad frame drags the point away
        good = kp[:, 2] > self.cfg.kp_conf
        a = self.cfg.kp_smooth
        new = kp.copy()
        new[good, :2] = a * self.kp[good, :2] + (1 - a) * kp[good, :2]
        self.kp = new
        return self.kp

    def update_head(self, pose):
        """Feed a head pose. Returns True once the baseline exists."""
        if pose is None:
            return False
        yaw, pitch = pose

        if not self.calibrated:
            if pitch is not None:
                self.samples.append((yaw, pitch))
            if len(self.samples) >= self.cfg.baseline_frames:
                self.base_yaw, self.base_pitch = np.median(self.samples, axis=0)
            return False

        self.dyaw = yaw - self.base_yaw
        self.dpitch = (pitch - self.base_pitch) if pitch is not None else 0.0

        # student is sitting normally -> let the baseline follow small posture changes
        if pitch is not None and abs(self.dyaw) < 8 and abs(self.dpitch) < 0.08:
            k = self.cfg.baseline_adapt
            self.base_yaw += k * (yaw - self.base_yaw)
            self.base_pitch += k * (pitch - self.base_pitch)
        return True

    def vote(self, raw_events):
        """Majority vote over the last few frames to drop one-frame noise."""
        passed = set()
        for e, votes in self.votes.items():
            votes.append(e in raw_events)
            if len(votes) >= votes.maxlen // 2 and sum(votes) / len(votes) >= self.cfg.vote_ratio:
                passed.add(e)
        return passed
