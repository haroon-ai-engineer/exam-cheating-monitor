from .geometry import iou


class PhoneTracker:
    """
    Keeps phone boxes alive across frames so they don't flicker.
    New phones need a confident detection, existing ones can be kept with a weaker one.
    """

    def __init__(self, new_conf=0.4, max_missed=15, min_hits=2):
        self.new_conf = new_conf
        self.max_missed = max_missed
        self.min_hits = min_hits
        self.items = []

    def update(self, detections):
        """detections: list of (box, conf). Returns boxes worth showing."""
        for item in self.items:
            item["matched"] = False

        for box, conf in detections:
            best, best_iou = None, 0.1
            for item in self.items:
                if not item["matched"]:
                    v = iou(box, item["box"])
                    if v > best_iou:
                        best, best_iou = item, v

            if best is not None:
                best["box"] = [int(0.5 * o + 0.5 * n) for o, n in zip(best["box"], box)]
                best["hits"] += 1
                best["missed"] = 0
                best["matched"] = True
            elif conf >= self.new_conf:
                self.items.append({"box": list(box), "hits": 1, "missed": 0, "matched": True})

        for item in self.items:
            if not item["matched"]:
                item["missed"] += 1
        self.items = [it for it in self.items if it["missed"] <= self.max_missed]

        # seen at least twice -> not a one-frame false positive
        return [it["box"] for it in self.items if it["hits"] >= self.min_hits]
