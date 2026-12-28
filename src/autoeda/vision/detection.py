"""Local, trusted YOLOv8/11 detect export, NMS disabled in the model."""

import ast
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def decode(raw, labels, scale, left, top, width, height, threshold):
    rows = np.asarray(raw)
    channels = 4 + len(labels)
    if rows.ndim != 3 or rows.shape[0:2] != (1, channels):
        raise ValueError("지원 형식은 NMS 미포함 YOLO Detect 출력 [1, 4+클래스 수, N]입니다.")
    matrix = rows[0].T
    matrix = matrix[np.isfinite(matrix).all(axis=1) & (matrix[:, 4:].max(axis=1) >= threshold)]
    if not len(matrix):
        return []
    groups = matrix[:, 4:].argmax(axis=1)
    scores = matrix[:, 4:].max(axis=1)
    cx, cy, w, h = matrix[:, :4].T
    x0 = ((cx - w / 2 - left) / scale).clip(0, width)
    y0 = ((cy - h / 2 - top) / scale).clip(0, height)
    x1 = ((cx + w / 2 - left) / scale).clip(0, width)
    y1 = ((cy + h / 2 - top) / scale).clip(0, height)
    boxes = np.stack([x0, y0, x1 - x0, y1 - y0], axis=1)
    keep = cv2.dnn.NMSBoxesBatched(boxes.tolist(), scores.tolist(), groups.tolist(), threshold, 0.45)
    return [
        {
            "object": str(labels[int(groups[i])]),
            "confidence": float(scores[i]),
            "x0": int(x0[i]),
            "y0": int(y0[i]),
            "x1": int(x1[i]),
            "y1": int(y1[i]),
            "center_x": float((x0[i] + x1[i]) / (2 * width)),
            "center_y": float((y0[i] + y1[i]) / (2 * height)),
        }
        for i in keep
        if x1[i] > x0[i] and y1[i] > y0[i]
    ]


class Yolo:
    def __init__(self, path: Path, threshold: float = 0.35):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.threshold = threshold
        self.labels = ast.literal_eval(
            self.session.get_modelmeta().custom_metadata_map.get("names", "{}")
        )
        if (
            not self.labels
            or self.input.type != "tensor(float)"
            or any(i not in self.labels for i in range(len(self.labels)))
        ):
            raise ValueError("FP32와 names 메타데이터가 포함된 모델이 필요합니다.")

    def __call__(self, image: Image.Image):
        h, w = [i if isinstance(i, int) else 640 for i in self.input.shape[2:]]
        scale = min(w / image.width, h / image.height)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        canvas = Image.new("RGB", (w, h), (114, 114, 114))
        left, top = (w - size[0]) // 2, (h - size[1]) // 2
        canvas.paste(image.resize(size), (left, top))
        x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255
        raw = self.session.run(None, {self.input.name: x})[0]
        return decode(raw, self.labels, scale, left, top, image.width, image.height, self.threshold)
