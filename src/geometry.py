import math

import numpy as np

# COCO keypoint ids
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
FACE_POINTS = (NOSE, L_EYE, R_EYE, L_EAR, R_EAR)


def head_pose(kp, kp_conf):
    """
    Rough head direction from face keypoints.
    Returns (yaw_deg, pitch) or None. Positive yaw = turned towards image right,
    larger pitch = looking further down. pitch is None when only an ear is visible.
    """
    nose, le, re = kp[NOSE], kp[L_EYE], kp[R_EYE]
    l_ear_ok = kp[L_EAR][2] > kp_conf
    r_ear_ok = kp[R_EAR][2] > kp_conf

    if min(nose[2], le[2], re[2]) < kp_conf:
        # eyes not visible but exactly one ear is -> head turned fully sideways
        if l_ear_ok != r_ear_ok:
            return (90.0 if r_ear_ok else -90.0), None
        return None

    eye_mid_x = (le[0] + re[0]) / 2
    eye_mid_y = (le[1] + re[1]) / 2
    eye_dist = math.hypot(le[0] - re[0], le[1] - re[1]) + 1e-6

    yaw = float(np.clip((nose[0] - eye_mid_x) / eye_dist * 2, -1, 1) * 90)
    pitch = float((nose[1] - eye_mid_y) / eye_dist)
    return yaw, pitch


def inside(x, y, box):
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2


def center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) // 2, (y1 + y2) // 2


def feet(box):
    # bottom-center of the box ~ where the person is on the floor
    x1, _, x2, y2 = box
    return (x1 + x2) // 2, y2


def box_h(box):
    return max(box[3] - box[1], 1)


def box_area(box):
    return (box[2] - box[0]) * box_h(box)


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(union, 1)
