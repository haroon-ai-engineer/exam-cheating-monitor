import math

import numpy as np

from .geometry import (L_HIP, L_SHOULDER, L_WRIST, R_HIP, R_SHOULDER, R_WRIST,
                       box_area, box_h, center, feet, inside)


def neighbor_in_direction(tid, direction, people, student_ids, neighbor_ratio):
    """Is there another student sitting on the side this student is looking at?"""
    box = people[tid][0]
    cx, cy = center(box)
    h = box_h(box)
    for other in student_ids:
        if other == tid:
            continue
        ox, oy = center(people[other][0])
        dx = ox - cx
        if dx * direction <= 0:
            continue
        if abs(dx) < neighbor_ratio * h and abs(oy - cy) < 0.6 * h:
            return True
    return False


def hands_hidden(kp, kp_conf):
    """Both wrists invisible, or both below the hips (under the desk)."""
    wrists = [kp[w] for w in (L_WRIST, R_WRIST) if kp[w][2] > kp_conf]
    if not wrists:
        return True
    hips = [kp[h] for h in (L_HIP, R_HIP) if kp[h][2] > kp_conf]
    if hips:
        hip_y = np.mean([h[1] for h in hips])
        return all(w[1] > hip_y for w in wrists)
    return False


def is_reaching(kp, other_boxes, kp_conf, reach_ratio):
    """A wrist far away from the body and inside someone else's box."""
    ls, rs = kp[L_SHOULDER], kp[R_SHOULDER]
    if min(ls[2], rs[2]) < kp_conf:
        return False
    shoulder_mid = (ls[0] + rs[0]) / 2
    shoulder_w = abs(ls[0] - rs[0]) + 1e-6

    for wi in (L_WRIST, R_WRIST):
        wx, wy, c = kp[wi]
        if c < kp_conf or abs(wx - shoulder_mid) < reach_ratio * shoulder_w:
            continue
        if any(inside(wx, wy, b) for b in other_boxes):
            return True
    return False


def looking_at_each_other(pa, pb, box_a, box_b):
    if pa.look_dir == 0 or pb.look_dir == 0:
        return False
    ax, bx = center(box_a)[0], center(box_b)[0]
    return (bx - ax) * pa.look_dir > 0 and (ax - bx) * pb.look_dir > 0


def close_pairs(people, student_ids, close_ratio):
    pairs = []
    for i, a in enumerate(student_ids):
        for b in student_ids[i + 1:]:
            ba, bb = people[a][0], people[b][0]
            ha, hb = box_h(ba), box_h(bb)
            if min(ha, hb) / max(ha, hb) < 0.7:
                continue  # different rows, so pixel distance means nothing
            fa, fb = feet(ba), feet(bb)
            if math.hypot(fa[0] - fb[0], fa[1] - fb[1]) < close_ratio * (ha + hb) / 2:
                pairs.append((a, b))
    return pairs


def phone_owner(phone, people, student_ids, kp_conf):
    """Whose box the phone is in. If several, the one with the closest wrist."""
    cx, cy = center(phone)
    candidates = [t for t in student_ids if inside(cx, cy, people[t][0])]
    if len(candidates) <= 1:
        return candidates[0] if candidates else None

    best, best_d = None, float("inf")
    for t in candidates:
        box, kp = people[t]
        for w in (L_WRIST, R_WRIST):
            if kp[w][2] > kp_conf:
                d = math.hypot(kp[w][0] - cx, kp[w][1] - cy) / box_h(box)
                if d < best_d:
                    best, best_d = t, d
    if best is not None:
        return best
    return min(candidates, key=lambda t: box_area(people[t][0]))


def is_walking(person, window_sec, speed_thr):
    """Moved more than speed_thr box-heights per second over the window."""
    hist = person.feet_hist
    if len(hist) < hist.maxlen:
        return False
    xs = [f[0] for f in hist]
    ys = [f[1] for f in hist]
    spread = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    return spread / person.last_h / window_sec > speed_thr
