"""Optional ONNX YOLO11n-seg inference backend for coin segmentation.

Place a trained `newcoins_seg.onnx` model into `app/models/newcoins_seg.onnx`.
When present, `vision.py` automatically uses it to segment wooden (side A) and
black (side B) coins on arbitrary backgrounds and in dense touching piles,
while keeping exact calibrated size classification.

Runs via `onnxruntime` if installed, otherwise falls back to `cv2.dnn`
(zero extra dependencies required).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import cv2 as cv
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "newcoins_seg.onnx"
INPUT_SIZE = 640
CONF_THRESH = 0.68
IOU_THRESH = 0.45

_BACKEND: tuple[str, object] | None = None
_TRIED_LOAD = False


def _load_model() -> tuple[str, object] | None:
    global _BACKEND, _TRIED_LOAD
    if _TRIED_LOAD:
        return _BACKEND
    _TRIED_LOAD = True

    if os.environ.get("NEWCOINS_NO_AI") == "1":
        return None
    if not MODEL_PATH.exists():
        return None

    try:
        import onnxruntime as ort  # type: ignore

        sess = ort.InferenceSession(
            str(MODEL_PATH),
            providers=["CPUExecutionProvider"],
        )
        _BACKEND = ("ort", sess)
        return _BACKEND
    except Exception:
        pass

    try:
        net = cv.dnn.readNetFromONNX(str(MODEL_PATH))
        _BACKEND = ("cv", net)
        return _BACKEND
    except Exception:
        return None


def ai_available() -> bool:
    return _load_model() is not None


def _letterbox(img: np.ndarray, size: int = INPUT_SIZE) -> tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    scale = min(size / float(w), size / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv.resize(img, (nw, nh), interpolation=cv.INTER_LINEAR)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def _run_raw(blob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    backend = _load_model()
    assert backend is not None
    kind, engine = backend
    if kind == "ort":
        inp_name = engine.get_inputs()[0].name
        outputs = engine.run(None, {inp_name: blob})
        return outputs[0], outputs[1]
    engine.setInput(blob)
    out_names = engine.getUnconnectedOutLayersNames()
    outputs = engine.forward(out_names)
    # Ensure pred is (1, C, N) and protos is (1, 32, H, W)
    if outputs[0].ndim == 3:
        return outputs[0], outputs[1]
    return outputs[1], outputs[0]


def segment_ai(frame: np.ndarray) -> Iterator[tuple[str, list[np.ndarray]]]:
    """Yield ('A', wood_contours) and ('B', black_contours) from YOLO11-seg ONNX."""
    h0, w0 = frame.shape[:2]
    lb, scale, pad_x, pad_y = _letterbox(frame, INPUT_SIZE)
    rgb = cv.cvtColor(lb, cv.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.transpose(rgb, (2, 0, 1))[None, ...]

    pred_raw, protos_raw = _run_raw(blob)
    # pred_raw: (1, 4 + num_classes + 32, N) -> (N, 4 + num_classes + 32)
    pred = pred_raw[0].T
    protos = protos_raw[0]  # (32, mh, mw)
    num_masks, mh, mw = protos.shape
    num_classes = pred.shape[1] - 4 - num_masks

    class_scores = pred[:, 4 : 4 + num_classes]
    cls_ids = np.argmax(class_scores, axis=1)
    confs = class_scores[np.arange(len(pred)), cls_ids]

    keep = confs >= CONF_THRESH
    if not np.any(keep):
        yield "A", []
        yield "B", []
        return

    pred_k = pred[keep]
    confs_k = confs[keep]
    cls_k = cls_ids[keep]

    cx, cy, bw, bh = pred_k[:, 0], pred_k[:, 1], pred_k[:, 2], pred_k[:, 3]
    x1 = cx - bw / 2.0
    y1 = cy - bh / 2.0
    boxes_xywh = np.stack([x1, y1, bw, bh], axis=1).tolist()

    idxs = cv.dnn.NMSBoxes(boxes_xywh, confs_k.tolist(), CONF_THRESH, IOU_THRESH)
    if len(idxs) == 0:
        yield "A", []
        yield "B", []
        return

    flat_idxs = np.asarray(idxs).flatten()
    protos_flat = protos.reshape(num_masks, -1)

    contours_by_side: dict[str, list[np.ndarray]] = {"A": [], "B": []}
    scale_mx = mw / float(INPUT_SIZE)
    scale_my = mh / float(INPUT_SIZE)

    for idx in flat_idxs:
        row = pred_k[idx]
        coeffs = row[4 + num_classes :]
        raw_mask = coeffs @ protos_flat
        raw_mask = 1.0 / (1.0 + np.exp(-np.clip(raw_mask, -20.0, 20.0)))
        m_small = raw_mask.reshape(mh, mw)

        # Crop mask to predicted box in prototype coordinates
        bx1 = int(np.clip(np.floor((row[0] - row[2] / 2.0) * scale_mx), 0, mw - 1))
        by1 = int(np.clip(np.floor((row[1] - row[3] / 2.0) * scale_my), 0, mh - 1))
        bx2 = int(np.clip(np.ceil((row[0] + row[2] / 2.0) * scale_mx), bx1 + 1, mw))
        by2 = int(np.clip(np.ceil((row[1] + row[3] / 2.0) * scale_my), by1 + 1, mh))

        cropped = np.zeros_like(m_small)
        cropped[by1:by2, bx1:bx2] = m_small[by1:by2, bx1:bx2]

        # Upsample to letterbox size, remove padding, then map to original frame size
        m_lb = cv.resize(cropped, (INPUT_SIZE, INPUT_SIZE), interpolation=cv.INTER_LINEAR)
        nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
        m_unpad = m_lb[pad_y : pad_y + nh, pad_x : pad_x + nw]
        m_orig = cv.resize(m_unpad, (w0, h0), interpolation=cv.INTER_LINEAR)
        binary = (m_orig >= 0.5).astype(np.uint8) * 255

        cnts, _ = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        largest = max(cnts, key=cv.contourArea)
        if cv.contourArea(largest) < 50:
            continue
        # Verify side A (wood) vs side B (black) using mean pixel luminance inside the mask
        mask_mean_v = float(cv.mean(frame, mask=binary)[1])  # Green channel proxy for luminance
        if mask_mean_v < 78.0:
            side = "B"
        elif mask_mean_v > 115.0:
            side = "A"
        else:
            side = "A" if int(cls_k[idx]) == 0 else "B"
        contours_by_side[side].append(largest)

    yield "A", contours_by_side["A"]
    yield "B", contours_by_side["B"]
