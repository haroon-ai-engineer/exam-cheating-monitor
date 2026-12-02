from dataclasses import dataclass, field, fields

import yaml


def _default_events():
    return {
        "PEEKING": (0.5, 15),
        "TALKING": (0.5, 20),
        "LOOKING AROUND": (1.0, 4),
        "UNDER DESK": (1.0, 8),
        "TOO CLOSE": (2.0, 4),
        "REACHING": (0.5, 12),
        "PHONE": (0.5, 20),
    }


@dataclass
class Config:
    pose_model: str = "yolo11s-pose.pt"
    pose_imgsz: int = 960
    person_conf: float = 0.20
    tracker: str = "configs/bytetrack.yaml"

    phone_enabled: bool = True
    phone_model: str = "yolo11s.pt"
    phone_imgsz: int = 960
    phone_conf: float = 0.40
    phone_keep_conf: float = 0.20
    phone_hold_frames: int = 15

    hold_frames: int = 15
    box_smooth: float = 0.5
    kp_conf: float = 0.5
    kp_smooth: float = 0.6

    baseline_frames: int = 30
    baseline_adapt: float = 0.01

    yaw_thr: float = 25
    down_thr: float = 0.25
    neighbor_ratio: float = 2.5
    close_ratio: float = 0.55
    reach_ratio: float = 1.3

    vote_sec: float = 0.5
    vote_ratio: float = 0.6

    events: dict = field(default_factory=_default_events)
    decay: float = 1.5
    review_at: float = 30
    risk_at: float = 50

    auto_examiner: bool = True
    examiner_window_sec: float = 3.0
    examiner_speed: float = 0.35

    @classmethod
    def from_yaml(cls, path):
        with open(path) as f:
            data = yaml.safe_load(f) or {}

        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")

        cfg = cls(**data)
        cfg.events = {name: tuple(v) for name, v in cfg.events.items()}
        return cfg
