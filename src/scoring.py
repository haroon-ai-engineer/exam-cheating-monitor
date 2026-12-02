import numpy as np

LEVELS = ["NORMAL", "REVIEW", "CHEATING RISK"]


def update_risk(person, passed, dt, cfg):
    """Advance event timers and the risk score. Returns (event, risk) for events that just started."""
    started = []
    anything = False

    for name, (min_sec, points) in cfg.events.items():
        # don't reset the timer on a single missed frame, let it drain slowly
        if name in passed:
            person.timers[name] += dt
        else:
            person.timers[name] = max(0.0, person.timers[name] - 2 * dt)

        if person.timers[name] >= min_sec:
            anything = True
            if name in passed:
                person.risk += points * dt
            if name not in person.active:
                person.active.add(name)
                person.counts[name] += 1
                started.append((name, int(person.risk)))
        else:
            person.active.discard(name)

    if not anything:
        person.risk -= cfg.decay * dt
    person.risk = float(np.clip(person.risk, 0, 100))
    return started


def status_level(person, cfg):
    """
    0/1/2 for normal/review/risk. Goes up immediately but only comes back down
    once the score is 5 points under the threshold, so the colour doesn't flicker.
    """
    r = person.risk
    new = 2 if r >= cfg.risk_at else 1 if r >= cfg.review_at else 0
    if person.active and new == 0:
        new = 1  # an event is running, show at least orange

    if new > person.level:
        person.level = new
    elif new < person.level:
        limit = cfg.risk_at if person.level == 2 else cfg.review_at
        if r < limit - 5:
            person.level = new
    return person.level
