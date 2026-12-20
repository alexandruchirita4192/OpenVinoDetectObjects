import cv2
import numpy as np


def align(reference, frame, cfg, excluded=()):
    """Map current frame into baseline coordinates, or reject uncertain scene."""
    if frame.shape != reference.shape:
        if abs(frame.shape[1]/frame.shape[0] - reference.shape[1]/reference.shape[0]) > 0.01:
            return None
        frame = cv2.resize(frame, (reference.shape[1], reference.shape[0]))
    if not cfg["align"]:
        return frame
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ref = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    mask = np.full(ref.shape, 255, np.uint8)
    for x1,y1,x2,y2 in excluded:
        mask[y1:y2,x1:x2] = 0
    orb = cv2.ORB_create(1800)
    k1, d1 = orb.detectAndCompute(gray, None)
    k2, d2 = orb.detectAndCompute(ref, mask)
    if d1 is None or d2 is None:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p)==2 and p[0].distance < 0.75*p[1].distance]
    if len(good) < cfg["min_alignment_inliers"]:
        return None
    a = np.float32([k1[m.queryIdx].pt for m in good])
    b = np.float32([k2[m.trainIdx].pt for m in good])
    matrix, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3)
    if matrix is None or inliers is None or inliers.sum() < cfg["min_alignment_inliers"] or inliers.mean() < 0.5:
        return None
    scale = np.linalg.norm(matrix[:,0])
    angle = abs(np.degrees(np.arctan2(matrix[1,0], matrix[0,0])))
    if not 0.95 <= scale <= 1.05 or angle > 5 or np.linalg.norm(matrix[:,2]) > cfg["alignment_max_shift"]*np.hypot(*ref.shape):
        return None
    return cv2.warpAffine(frame, matrix, (ref.shape[1], ref.shape[0]), borderMode=cv2.BORDER_REPLICATE)
