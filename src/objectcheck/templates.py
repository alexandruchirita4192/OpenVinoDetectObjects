import cv2
import numpy as np
from .detection import Detection, crop


def locate(item, reference, frame, extractor, cfg):
    """Full-frame multi-scale template search for manually registered items.
    Refuse low-texture templates or multiple similarly good locations.
    """
    template = crop(reference, item.box)
    gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    if gray.std() < 12:
        return None, True
    target = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    candidates = []
    for scale in (0.85, 1.0, 1.15):
        w, h = max(8, round(gray.shape[1]*scale)), max(8, round(gray.shape[0]*scale))
        if w > target.shape[1] or h > target.shape[0]:
            continue
        t = cv2.resize(gray, (w,h))
        response = cv2.matchTemplate(target, t, cv2.TM_CCOEFF_NORMED)
        for _ in range(2):
            _, score, _, (x,y) = cv2.minMaxLoc(response)
            candidates.append((score, (x,y,x+w,y+h)))
            response[max(0,y-h//2):y+h//2+1,max(0,x-w//2):x+w//2+1] = -1
    if not candidates:
        return None, True
    candidates.sort(reverse=True)
    score, box = candidates[0]
    if score < cfg["template_threshold"]:
        return None, False
    from .matching import iou
    if any(s >= score-cfg["template_margin"] and iou(box,b) < 0.3 for s,b in candidates[1:]):
        return None, True
    return Detection(item.label, box, extractor(crop(frame,box)), float(score)), False
