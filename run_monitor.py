"""
Run the exam monitor on a video file or webcam.

    python run_monitor.py --source videos/test_exam.mp4
    python run_monitor.py --source 0
    python run_monitor.py --source videos/test_exam.mp4 --no-show --examiner 3

Left-click a person in the window to mark / unmark them as examiner.
Press q or Esc to stop.
"""

import argparse
import csv
from pathlib import Path

import cv2

from src.config import Config
from src.drawing import draw_frame
from src.geometry import inside
from src.monitor import ExamMonitor
from src.scoring import LEVELS, status_level


def parse_args():
    ap = argparse.ArgumentParser(description="Exam anti-cheating monitor")
    ap.add_argument("--source", required=True, help="video path or webcam index")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--output", default="outputs/output.mp4")
    ap.add_argument("--log", default="outputs/events.csv")
    ap.add_argument("--examiner", type=int, nargs="*", default=[], help="track ids of examiners")
    ap.add_argument("--no-show", action="store_true", help="don't open a window (e.g. on Colab)")
    return ap.parse_args()


def print_report(monitor):
    print("\n===== REPORT =====")
    persons = sorted(monitor.persons.items(), key=lambda x: -x[1].risk)
    for tid, p in persons:
        if tid in monitor.examiners or (not p.calibrated and not p.counts):
            continue
        events = ", ".join(f"{k} x{v}" for k, v in p.counts.items()) or "-"
        level = LEVELS[status_level(p, monitor.cfg)]
        print(f"ID{tid}: risk {int(p.risk)} ({level}) | {events}")


def main():
    args = parse_args()
    cfg = Config.from_yaml(args.config)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"could not open {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1:
        fps = 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    monitor = ExamMonitor(cfg, fps, examiners=args.examiner)
    visible_boxes = {}

    win = "Exam Monitor"
    if not args.no_show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

        def on_click(event, x, y, *_):
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            for tid, box in visible_boxes.items():
                if inside(x, y, box):
                    print(f"ID{tid} examiner: {monitor.toggle_examiner(tid)}")
                    break

        cv2.setMouseCallback(win, on_click)

    with open(args.log, "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["time_sec", "id", "event", "risk"])

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frame_idx / fps
            frame_idx += 1

            result = monitor.step(frame)
            for tid, event, risk in result.new_events:
                log.writerow([f"{t:.2f}", tid, event, risk])

            visible_boxes = {tid: v[0] for tid, v in {**result.people, **result.held}.items()}
            draw_frame(frame, t, result, monitor)
            writer.write(frame)

            if not args.no_show:
                cv2.imshow(win, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print_report(monitor)
    print(f"\nvideo: {args.output} | events: {args.log}")


if __name__ == "__main__":
    main()
