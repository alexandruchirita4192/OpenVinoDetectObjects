from pathlib import Path
import math
import cv2


EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".m4v"}


def videos(paths):
    for value in paths:
        path = Path(value)
        if path.is_dir():
            yield from sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        elif path.is_file():
            yield path
        else:
            raise FileNotFoundError(path)


def samples(path, interval):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Video has invalid FPS: {path}")
        index, next_time = 0, 0.0
        expected = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            seconds = index / fps
            if seconds + 1e-9 >= next_time:
                yield seconds, frame
                next_time = seconds + interval
            index += 1
        if index == 0:
            raise ValueError(f"No decodable frames: {path}")
        if expected > 0 and index < expected - max(2, fps):
            raise ValueError(f"Video ended early: decoded {index} of {expected:g} frames")
    finally:
        cap.release()
