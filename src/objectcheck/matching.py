from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Item:
    id: str
    label: str
    box: tuple
    feature: np.ndarray
    manual: bool = False


def similarity(a, b):
    if a.shape != b.shape:
        return -1.0
    return float(np.clip(np.dot(a, b) / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-8), -1, 1))


def displacement(a, b, shape):
    ac = np.array([(a[0]+a[2])/2, (a[1]+a[3])/2])
    bc = np.array([(b[0]+b[2])/2, (b[1]+b[3])/2])
    return float(np.linalg.norm(ac-bc) / np.hypot(*shape[:2]))


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection / max(union, 1)


def assign(items, detections, shape, threshold, margin):
    """Global one-to-one assignment, with dummy columns for unmatched items.
    Ambiguous appearance/position matches are withheld, not forced.
    """
    if not items or not detections:
        return {}, set()
    n, m = len(items), len(detections)
    scores = np.full((n, m+n), -100.0)
    scores[:, m:] = 0
    for i, item in enumerate(items):
        for j, det in enumerate(detections):
            if item.label != det.label:
                continue
            sim = similarity(item.feature, det.feature)
            if sim >= threshold:
                scores[i, j] = sim - 0.10 * min(displacement(item.box, det.box, shape) / 0.25, 1)
    rows, cols = linear_sum_assignment(-scores)
    matches, ambiguous = {}, set()
    for i, j in zip(rows, cols):
        if j >= m or scores[i, j] < 0:
            if np.any(scores[i, :m] > 0):
                ambiguous.add(i)
            continue
        row_alt = np.delete(scores[i, :m], j)
        col_alt = np.delete(scores[:, j], i)
        if (row_alt.size and scores[i,j]-row_alt.max() < margin) or (col_alt.size and scores[i,j]-col_alt.max() < margin):
            ambiguous.add(i)
            continue
        matches[i] = j
    return matches, ambiguous
