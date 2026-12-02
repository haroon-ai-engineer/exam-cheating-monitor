from collections import defaultdict
from dataclasses import dataclass, field

from ultralytics import YOLO

from . import rules
from .geometry import box_h, feet, head_pose
from .person import Person
from .phones import PhoneTracker
from .scoring import update_risk

PHONE_CLASS = 67  # "cell phone" in COCO


@dataclass
class FrameResult:
    people: dict                                   # id -> (box, keypoints), seen this frame
    held: dict                                     # id -> (box, keypoints), recently lost
    phones: list = field(default_factory=list)
    close_pairs: list = field(default_factory=list)
    new_events: list = field(default_factory=list)  # (id, event, risk)


class ExamMonitor:
    def __init__(self, cfg, fps, examiners=()):
        self.cfg = cfg
        self.fps = fps
        self.dt = 1.0 / fps
        self.frame_idx = 0

        self.pose_model = YOLO(cfg.pose_model)
        self.phone_model = YOLO(cfg.phone_model) if cfg.phone_enabled else None
        self.phones = PhoneTracker(cfg.phone_conf, cfg.phone_hold_frames)

        self.persons = defaultdict(lambda: Person(cfg, fps))
        self.examiners = set(examiners)
        self.not_examiners = set()   # manually un-marked, auto-examiner leaves them alone

    def toggle_examiner(self, tid):
        if tid in self.examiners:
            self.examiners.discard(tid)
            self.not_examiners.add(tid)
        else:
            self.examiners.add(tid)
            self.not_examiners.discard(tid)
        return tid in self.examiners

    def step(self, frame):
        cfg = self.cfg
        self.frame_idx += 1

        people = self._track(frame)
        held = self._held_boxes(people)

        if cfg.auto_examiner:
            for tid in people:
                if tid in self.examiners or tid in self.not_examiners:
                    continue
                if rules.is_walking(self.persons[tid], cfg.examiner_window_sec, cfg.examiner_speed):
                    self.examiners.add(tid)
                    self.persons[tid].risk = 0
                    print(f"ID{tid} marked as examiner (walking around)")

        students = [tid for tid in people if tid not in self.examiners]
        raw = {tid: set() for tid in students}

        self._head_rules(people, students, raw)

        for i, a in enumerate(students):
            for b in students[i + 1:]:
                if rules.looking_at_each_other(self.persons[a], self.persons[b],
                                               people[a][0], people[b][0]):
                    raw[a].add("TALKING")
                    raw[b].add("TALKING")

        pairs = rules.close_pairs(people, students, cfg.close_ratio)
        for a, b in pairs:
            raw[a].add("TOO CLOSE")
            raw[b].add("TOO CLOSE")

        for tid in students:
            others = [people[o][0] for o in students if o != tid]
            if rules.is_reaching(people[tid][1], others, cfg.kp_conf, cfg.reach_ratio):
                raw[tid].add("REACHING")

        phones = self._detect_phones(frame)
        for ph in phones:
            owner = rules.phone_owner(ph, people, students, cfg.kp_conf)
            if owner is not None:
                raw[owner].add("PHONE")

        new_events = []
        for tid in students:
            p = self.persons[tid]
            for name, risk in update_risk(p, p.vote(raw[tid]), self.dt, cfg):
                new_events.append((tid, name, risk))

        return FrameResult(people, held, phones, pairs, new_events)

    def _track(self, frame):
        res = self.pose_model.track(frame, persist=True, tracker=self.cfg.tracker,
                                    conf=self.cfg.person_conf, imgsz=self.cfg.pose_imgsz,
                                    verbose=False)[0]
        people = {}
        if res.boxes.id is None or res.keypoints is None:
            return people

        ids = res.boxes.id.int().tolist()
        boxes = res.boxes.xyxy.cpu().numpy().astype(int)
        kps = res.keypoints.data.cpu().numpy()   # (N, 17, 3)
        for tid, box, kp in zip(ids, boxes, kps):
            p = self.persons[tid]
            box = p.smooth_box(box)
            people[tid] = (box, p.smooth_keypoints(kp))
            p.feet_hist.append(feet(box))
            p.last_h = box_h(box)
            p.last_seen = self.frame_idx
        return people

    def _held_boxes(self, people):
        # people missed for a few frames keep their last box so it doesn't blink
        held = {}
        for tid, p in self.persons.items():
            missed = self.frame_idx - p.last_seen
            if tid not in people and p.box is not None and 0 < missed <= self.cfg.hold_frames:
                held[tid] = (p.box.astype(int), p.kp)
        return held

    def _head_rules(self, people, students, raw):
        cfg = self.cfg
        for tid in students:
            _, kp = people[tid]
            p = self.persons[tid]
            p.look_dir = 0
            if not p.update_head(head_pose(kp, cfg.kp_conf)):
                continue

            if abs(p.dyaw) > cfg.yaw_thr:
                p.look_dir = 1 if p.dyaw > 0 else -1
                if rules.neighbor_in_direction(tid, p.look_dir, people, students, cfg.neighbor_ratio):
                    raw[tid].add("PEEKING")
                else:
                    raw[tid].add("LOOKING AROUND")

            if p.dpitch > cfg.down_thr and rules.hands_hidden(kp, cfg.kp_conf):
                raw[tid].add("UNDER DESK")

    def _detect_phones(self, frame):
        if self.phone_model is None:
            return []
        r = self.phone_model.predict(frame, classes=[PHONE_CLASS], conf=self.cfg.phone_keep_conf,
                                     imgsz=self.cfg.phone_imgsz, verbose=False)[0]
        dets = list(zip(r.boxes.xyxy.cpu().numpy().astype(int).tolist(),
                        r.boxes.conf.cpu().numpy().tolist()))
        return self.phones.update(dets)
