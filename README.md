# Exam Cheating Monitor

Watches an exam-hall video and gives every student a live cheating-risk score.
Doesn't need any training: it combines pretrained **YOLO11-Pose** (people + body
keypoints), **ByteTrack** (stable IDs) and **YOLO11** (phone detection) with a set of
simple, explainable rules.

![demo](assets/demo.png)

*ID2 is leaning over to look at the next desk (PEEKING, with an arrow showing which way they're looking). ID3 has a phone on the desk.
ID5 is in REVIEW and the others are normal. The overlay above came from the included test video.*

## What it detects

| Event | How | Risk / sec |
|---|---|---|
| **PEEKING** | Head turned > 25° from the student's own baseline, towards a neighbour | +15 |
| **TALKING** | Two students turned towards each other at the same time | +20 |
| **LOOKING AROUND** | Head turned, but nobody sitting on that side | +4 |
| **UNDER DESK** | Looking down while both hands are hidden or below the hips | +8 |
| **TOO CLOSE** | Two students in the same row closer than ~0.55× body height | +4 |
| **REACHING** | A wrist stretched out into another student's box | +12 |
| **PHONE** | Phone detected; assigned to the student whose wrist is closest | +20 |

The risk score (0–100) decays when nothing is happening.
**≥ 30 → REVIEW** (orange), **≥ 50 → CHEATING RISK** (red). Examiners are shown in blue.

## Making it less noisy

Per-frame pose estimates are noisy, so most of the work goes into not raising false alarms:

- **Per-student baseline.** Every student gets their own "normal" head pose from the first
  30 frames. It slowly follows small posture changes.
- **Keypoint and box smoothing.** Exponential smoothing, applied only to confident keypoints.
- **Voting.** A rule has to fire in 60% of the last 0.5 s before it counts.
- **Minimum duration.** Each event has to last a while (0.5–2 s) before it adds risk.
- **Hysteresis.** The colour goes up immediately but only comes down once the score is
  5 points under the threshold.
- **Short occlusions.** A tighter ByteTrack config and box hold keep the same ID
  when someone is hidden for a moment. Phone boxes are tracked too, so they don't flicker.
- **Auto examiner.** Anyone walking around the room (feet moving > 0.35 box heights/s)
  is treated as the invigilator.

## Project layout

```
├── assets/demo.png        # screenshot used in this README
├── configs/
│   ├── default.yaml      # all thresholds and model settings
│   └── bytetrack.yaml    # tracker settings
├── src/
│   ├── config.py         # typed config loaded from yaml
│   ├── geometry.py       # keypoint ids, head pose, box helpers
│   ├── person.py         # per-student state: smoothing, baseline, voting
│   ├── rules.py          # peeking, under desk, reaching, phone owner, ...
│   ├── phones.py         # keeps phone boxes stable across frames
│   ├── scoring.py        # event timers, risk score, status levels
│   ├── monitor.py        # runs the models and rules on each frame
│   └── drawing.py        # overlay
├── videos/test_exam.mp4   # short test clip
└── run_monitor.py
```

## Usage

```bash
pip install -r requirements.txt

python run_monitor.py --source videos/test_exam.mp4
python run_monitor.py --source 0                          # webcam
python run_monitor.py --source videos/test_exam.mp4 --no-show --examiner 3
```

| Option | Description |
|---|---|
| `--source` | Video path or webcam index |
| `--config` | Config file (default `configs/default.yaml`) |
| `--output` | Annotated video (default `outputs/output.mp4`) |
| `--log` | Event log CSV (default `outputs/events.csv`) |
| `--examiner ID ...` | Track IDs to treat as examiners from the start |
| `--no-show` | No preview window (for Colab / servers) |

While it's running, left-click a person to mark or unmark them as an examiner. Press `q` / `Esc` to stop.
At the end it prints a per-student report:

```
ID5: risk 50 (CHEATING RISK) | PEEKING x1, TALKING x1
ID1: risk 44 (REVIEW) | TOO CLOSE x1, PEEKING x1, TALKING x1
```

Weights download automatically on the first run. On CPU, if it's too slow, switch to
`yolo11n-pose.pt` and `pose_imgsz: 640` in the config.

## Limitations

- Head yaw comes from 2D keypoints, so it's only a rough estimate. Students seen from
  behind or far away get fewer reliable signals.
- The thresholds were tuned on a few test videos. A different camera angle will probably need
  `yaw_thr`, `neighbor_ratio` and `close_ratio` adjusted.
- The output is meant to flag moments for a human to review, not to prove cheating.
