import math

import cv2

from .geometry import FACE_POINTS, NOSE, center, feet
from .scoring import LEVELS, status_level

# BGR
GREEN = (80, 200, 80)
ORANGE = (0, 165, 255)
RED = (40, 40, 230)
BLUE = (230, 140, 40)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
LEVEL_COLORS = [GREEN, ORANGE, RED]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put_text(img, txt, org, color=WHITE, scale=0.5, thick=1):
    # black outline first so the text is readable on any background
    cv2.putText(img, txt, org, FONT, scale, BLACK, thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, FONT, scale, color, thick, cv2.LINE_AA)


def put_label(img, txt, x, y, color):
    (tw, th), _ = cv2.getTextSize(txt, FONT, 0.5, 1)
    top = y - th - 8
    if top < 50:  # would overlap the header, draw it inside the box instead
        top = y
    cv2.rectangle(img, (x, top), (x + tw + 8, top + th + 8), color, -1)
    cv2.putText(img, txt, (x + 4, top + th + 3), FONT, 0.5, WHITE, 1, cv2.LINE_AA)


def draw_header(img, t):
    w = img.shape[1]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 48), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

    put_text(img, "AI ANTI-CHEATING MONITOR", (10, 20), WHITE, 0.6, 2)
    mins, secs = int(t // 60), t % 60
    put_text(img, f"CAM 01 | TIME {mins:02d}:{secs:05.2f}", (10, 40), WHITE, 0.45)

    x = w - 10
    legend = [("NORMAL", GREEN), ("REVIEW", ORANGE), ("CHEATING RISK", RED), ("EXAMINER", BLUE)]
    for name, color in reversed(legend):
        (tw, _), _ = cv2.getTextSize(name, FONT, 0.45, 1)
        x -= tw
        put_text(img, name, (x, 40), color, 0.45)
        x -= 15


def draw_person(img, tid, box, kp, person, is_examiner, cfg):
    x1, y1, x2, y2 = box
    if is_examiner:
        color, label = BLUE, "EXAMINER"
    else:
        level = status_level(person, cfg)
        color = LEVEL_COLORS[level]
        label = f"ID{tid} | {LEVELS[level]} | RISK {int(person.risk)}"

    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    put_label(img, label, x1, y1, color)

    w = x2 - x1
    cv2.ellipse(img, feet(box), (max(w // 3, 10), max(w // 10, 4)), 0, 0, 360, color, 1, cv2.LINE_AA)

    for k in FACE_POINTS:
        if kp[k][2] > cfg.kp_conf:
            cv2.circle(img, (int(kp[k][0]), int(kp[k][1])), 3, WHITE, -1, cv2.LINE_AA)

    if is_examiner:
        return

    if person.look_dir != 0 and kp[NOSE][2] > cfg.kp_conf:
        nx, ny = int(kp[NOSE][0]), int(kp[NOSE][1])
        length = max(int(w * 0.4), 20)
        cv2.arrowedLine(img, (nx, ny), (nx + person.look_dir * length, ny), ORANGE, 2,
                        cv2.LINE_AA, tipLength=0.3)

    for i, event in enumerate(sorted(person.active)):
        put_text(img, event, (x1 + 4, y2 - 10 - i * 20), RED, 0.5, 2)


def draw_close_pair(img, box_a, box_b):
    ca, cb = center(box_a), center(box_b)
    mid = ((ca[0] + cb[0]) // 2, (ca[1] + cb[1]) // 2)
    d = int(math.hypot(ca[0] - cb[0], ca[1] - cb[1]))
    angle = math.degrees(math.atan2(cb[1] - ca[1], cb[0] - ca[0]))
    cv2.ellipse(img, mid, (d // 2 + 30, 45), angle, 0, 360, RED, 2, cv2.LINE_AA)


def draw_frame(img, t, result, monitor):
    draw_header(img, t)

    for a, b in result.close_pairs:
        if "TOO CLOSE" in monitor.persons[a].active:
            draw_close_pair(img, result.people[a][0], result.people[b][0])

    for tid, (box, kp) in {**result.people, **result.held}.items():
        draw_person(img, tid, box, kp, monitor.persons[tid], tid in monitor.examiners, monitor.cfg)

    for ph in result.phones:
        cv2.rectangle(img, (ph[0], ph[1]), (ph[2], ph[3]), RED, 2)
        put_text(img, "PHONE", (ph[0], ph[1] - 5), RED, 0.5, 2)
