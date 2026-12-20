from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np


@dataclass
class Detection:
    label: str
    box: tuple
    feature: np.ndarray
    confidence: float


def normalize(vector):
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def crop(frame, box):
    x1, y1, x2, y2 = map(int, box)
    return frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]


def visual_feature(image):
    """CPU descriptor: spatial HSV histograms and low-resolution luminance."""
    image = cv2.resize(image, (64, 64))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    parts = []
    for y in (0, 32):
        for x in (0, 32):
            tile = hsv[y:y+32, x:x+32]
            h = cv2.calcHist([tile], [0, 1], None, [12, 8], [0, 180, 0, 256])
            parts.append(normalize(h))
    gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (16, 16))
    parts.append(normalize(gray.astype(np.float32)))
    return normalize(np.concatenate(parts))


def _compile(core, path, device):
    if not Path(path).is_file() or not Path(path).with_suffix(".bin").is_file():
        raise FileNotFoundError(f"Missing OpenVINO IR XML/BIN: {path}")
    if not any(d == device or d.startswith(device + ".") for d in core.available_devices):
        raise RuntimeError(f"{device} unavailable; devices: {core.available_devices}. "
                           "Install the legacy archive with MYRIAD and configure USB access.")
    return core.compile_model(core.read_model(str(path)), device)


def _layout(port):
    shape = list(port.shape)
    if len(shape) != 4 or shape[0] != 1:
        raise ValueError(f"Expected static batch-1 image input, got {shape}")
    if shape[1] == 3:
        return True, shape[2], shape[3]
    if shape[3] == 3:
        return False, shape[1], shape[2]
    raise ValueError(f"Unsupported image shape: {shape}")


class Detector:
    def __init__(self, cfg):
        from openvino.runtime import Core, get_version
        self.cfg = cfg
        self.core = Core()
        if cfg["device"] == "MYRIAD" and not get_version().startswith("2022.3"):
            raise RuntimeError("NCS2 requires OpenVINO 2022.3.x runtime.")
        self.model = _compile(self.core, cfg["model"], cfg["device"])
        self.layout = _layout(self.model.input(0))
        self.labels = Path(cfg["labels"]).read_text(encoding="utf-8").splitlines()
        self.embedding = None
        if cfg.get("embedding_model"):
            self.embedding = _compile(self.core, cfg["embedding_model"], cfg["embedding_device"])
            self.embedding_layout = _layout(self.embedding.input(0))

    def feature(self, image):
        base = visual_feature(image)
        if self.embedding is None:
            return base
        nchw, h, w = self.embedding_layout
        x = cv2.resize(image, (w, h)).astype(np.float32)
        if self.cfg["embedding_rgb"]:
            x = x[:, :, ::-1]
        x = (x / self.cfg["embedding_scale"] - self.cfg["embedding_mean"]) / self.cfg["embedding_std"]
        if nchw:
            x = x.transpose(2, 0, 1)
        result = self.embedding([np.ascontiguousarray(x[None], dtype=np.float32)])
        return normalize(np.concatenate([base, normalize(next(iter(result.values())))]))

    def __call__(self, frame):
        nchw, h, w = self.layout
        fh, fw = frame.shape[:2]
        image = cv2.resize(frame, (w, h))
        if nchw:
            image = image.transpose(2, 0, 1)
        result = self.model([np.ascontiguousarray(image[None], dtype=np.float32)])
        raw = np.asarray(next(iter(result.values())))
        if raw.ndim != 4 or raw.shape[-1] != 7:
            raise ValueError(f"Expected SSD [1,1,N,7] output, got {raw.shape}")
        found = []
        for image_id, cls, conf, x1, y1, x2, y2 in raw.reshape(-1, 7):
            if image_id < 0 or not np.isfinite(conf) or conf < self.cfg["confidence"]:
                continue
            idx = int(cls)
            if not 0 < idx < len(self.labels):
                continue
            label = self.labels[idx].strip()
            if not label or label.lower() in {"background", "__background__", "n/a", "na"}:
                continue
            if label in self.cfg["ignored_classes"] or (self.cfg["classes"] and label not in self.cfg["classes"]):
                continue
            box = tuple(int(v) for v in (np.clip(x1*fw, 0, fw), np.clip(y1*fh, 0, fh),
                                         np.clip(x2*fw, 0, fw), np.clip(y2*fh, 0, fh)))
            if box[2]-box[0] < 8 or box[3]-box[1] < 8:
                continue
            found.append(Detection(label, box, self.feature(crop(frame, box)), float(conf)))
        return found
