"""Motore locale di rilevamento volti, stima età (FairFace ViT) e riconoscimento (ArcFace)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort

# Template standard ArcFace 112x112 per i 5 punti chiave del volto
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

FAIRFACE_LABELS = [
    "0-2",
    "3-9",
    "10-19",
    "20-29",
    "30-39",
    "40-49",
    "50-59",
    "60-69",
    "70+",
]
FAIRFACE_CENTERS = np.array([1.5, 6.0, 14.5, 24.5, 34.5, 44.5, 54.5, 64.5, 75.0], dtype=np.float32)


def get_resource_path(rel_path: str) -> Path:
    """Restituisce il percorso di una risorsa sia da sorgente che dentro un eseguibile PyInstaller."""
    if hasattr(sys, "_MEIPASS"):
        candidate = Path(getattr(sys, "_MEIPASS")) / rel_path
        if candidate.exists():
            return candidate
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        for base in (exe_dir, exe_dir / "_internal"):
            candidate = base / rel_path
            if candidate.exists():
                return candidate
    return Path(__file__).resolve().parent / rel_path


@dataclass
class FaceDetection:
    bbox: np.ndarray  # [x1, y1, x2, y2] float32
    score: float
    kps: np.ndarray  # shape (5, 2) float32
    embedding: np.ndarray  # shape (512,) float32 L2-normalized
    frontal_score: float  # 0..1 stima di quanto il volto è frontale


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, 0] + distance[:, i]
        py = points[:, 1] + distance[:, i + 1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)


def _nms(dets: np.ndarray, iou_thresh: float = 0.4) -> List[int]:
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-12)

        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def _compute_frontal_score(kps: np.ndarray) -> float:
    """Stima grossolana (0..1) di quanto il volto è frontale usando la simmetria occhi-naso."""
    left_eye, right_eye, nose = kps[0], kps[1], kps[2]
    eye_dist = float(np.linalg.norm(right_eye - left_eye))
    if eye_dist < 1e-3:
        return 0.0
    d_left = float(np.linalg.norm(nose - left_eye))
    d_right = float(np.linalg.norm(nose - right_eye))
    ratio = min(d_left, d_right) / (max(d_left, d_right) + 1e-6)
    return float(np.clip(ratio, 0.0, 1.0))


def extract_square_face_crop(img: np.ndarray, bbox: np.ndarray, pad: float = 0.25) -> np.ndarray:
    """
    Estrae un ritaglio quadrato centrato sul volto con margine (stile FairFace),
    usando padding replicato se il volto è vicino ai bordi per non deformare le proporzioni.
    """
    h_img, w_img = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * pad)
    half = side * 0.5

    ix1 = int(np.floor(cx - half))
    iy1 = int(np.floor(cy - half))
    ix2 = int(np.ceil(cx + half))
    iy2 = int(np.ceil(cy + half))

    pad_left = max(0, -ix1)
    pad_top = max(0, -iy1)
    pad_right = max(0, ix2 - w_img)
    pad_bottom = max(0, iy2 - h_img)

    cx1 = max(0, ix1)
    cy1 = max(0, iy1)
    cx2 = min(w_img, ix2)
    cy2 = min(h_img, iy2)

    crop = img[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return np.zeros((224, 224, 3), dtype=np.uint8)

    if pad_left or pad_top or pad_right or pad_bottom:
        crop = cv2.copyMakeBorder(
            crop, pad_top, pad_bottom, pad_left, pad_right, borderType=cv2.BORDER_REPLICATE
        )
    return crop


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / (np.sum(exps) + 1e-12)


class FaceEngine:
    """Wrapper leggero ONNX Runtime per rilevamento volti, embedding ArcFace e stima età FairFace ViT."""

    def __init__(
        self,
        model_dir: Path,
        age_model_path: Path,
        det_size: int = 640,
        det_thresh: float = 0.45,
        use_coreml: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.age_model_path = Path(age_model_path)
        self.det_size = (det_size, det_size)
        self.det_thresh = det_thresh
        self.nms_thresh = 0.4
        self._anchor_cache: dict[Tuple[int, int, int], np.ndarray] = {}

        det_path = self.model_dir / "det_10g.onnx"
        rec_path = self.model_dir / "w600k_r50.onnx"

        for p in (det_path, rec_path, self.age_model_path):
            if not p.exists():
                raise FileNotFoundError(f"Modello ONNX mancante: {p}")

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3

        providers = ["CPUExecutionProvider"]
        if use_coreml and "CoreMLExecutionProvider" in ort.get_available_providers():
            providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]

        self.det_sess = ort.InferenceSession(str(det_path), sess_options=sess_opts, providers=providers)
        self.rec_sess = ort.InferenceSession(str(rec_path), sess_options=sess_opts, providers=providers)
        # FairFace ViT quantizzato INT8 gira velocissimo su CPU Apple Silicon
        self.age_sess = ort.InferenceSession(
            str(self.age_model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )

        self.det_input_name = self.det_sess.get_inputs()[0].name
        self.rec_input_name = self.rec_sess.get_inputs()[0].name
        self.age_input_name = self.age_sess.get_inputs()[0].name

        self._fmc = 3
        self._feat_stride_fpn = [8, 16, 32]
        self._num_anchors = 2

    def _get_anchors(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        if key not in self._anchor_cache:
            anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
            anchor_centers = (anchor_centers * stride).reshape((-1, 2))
            if self._num_anchors > 1:
                anchor_centers = np.stack([anchor_centers] * self._num_anchors, axis=1).reshape((-1, 2))
            self._anchor_cache[key] = anchor_centers
        return self._anchor_cache[key]

    def detect_raw(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Rileva solo bbox+score (N, 5) e keypoints (N, 5, 2)."""
        input_w, input_h = self.det_size
        im_ratio = float(img.shape[0]) / img.shape[1]
        model_ratio = float(input_h) / input_w
        if im_ratio > model_ratio:
            new_height = input_h
            new_width = int(new_height / im_ratio)
        else:
            new_width = input_w
            new_height = int(new_width * im_ratio)

        det_scale = float(new_height) / img.shape[0]
        resized_img = cv2.resize(img, (new_width, new_height))
        det_img = np.zeros((input_h, input_w, 3), dtype=np.uint8)
        det_img[:new_height, :new_width, :] = resized_img

        blob = cv2.dnn.blobFromImage(
            det_img,
            1.0 / 128.0,
            (input_w, input_h),
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        net_outs = self.det_sess.run(None, {self.det_input_name: blob})

        scores_list = []
        bboxes_list = []
        kpss_list = []

        for idx, stride in enumerate(self._feat_stride_fpn):
            scores = net_outs[idx]
            bbox_preds = net_outs[idx + self._fmc] * stride
            kps_preds = net_outs[idx + self._fmc * 2] * stride

            height = input_h // stride
            width = input_w // stride
            anchor_centers = self._get_anchors(height, width, stride)

            pos_inds = np.where(scores >= self.det_thresh)[0]
            if pos_inds.size == 0:
                continue

            bboxes = _distance2bbox(anchor_centers, bbox_preds)
            kpss = _distance2kps(anchor_centers, kps_preds).reshape((-1, 5, 2))

            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes[pos_inds])
            kpss_list.append(kpss[pos_inds])

        if not scores_list:
            return np.empty((0, 5), dtype=np.float32), np.empty((0, 5, 2), dtype=np.float32)

        scores = np.vstack(scores_list)
        bboxes = np.vstack(bboxes_list) / det_scale
        kpss = np.vstack(kpss_list) / det_scale

        order = scores.ravel().argsort()[::-1]
        pre_det = np.hstack((bboxes, scores)).astype(np.float32, copy=False)
        pre_det = pre_det[order, :]
        kpss = kpss[order, :, :]

        keep = _nms(pre_det, self.nms_thresh)
        return pre_det[keep, :], kpss[keep, :, :]

    def predict_age_probs_from_crop(self, face_crop_bgr: np.ndarray) -> np.ndarray:
        """
        Stima la distribuzione di probabilità sulle 9 fasce d'età FairFace
        ('0-2', '3-9', '10-19', '20-29', '30-39', '40-49', '50-59', '60-69', '70+').
        """
        resized = cv2.resize(face_crop_bgr, (224, 224), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        # Pre-processing ViT FairFace: rescale 1/255, normalize mean=0.5, std=0.5 => (x - 127.5) / 127.5
        norm = (rgb - 127.5) / 127.5
        blob = np.transpose(norm, (2, 0, 1))[None, :, :, :]
        logits = self.age_sess.run(None, {self.age_input_name: blob})[0][0]
        return _softmax(logits).astype(np.float32)

    def get_embedding(self, img: np.ndarray, kps: np.ndarray) -> np.ndarray:
        M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS)
        if M is None:
            aligned = cv2.resize(img, (112, 112))
        else:
            aligned = cv2.warpAffine(img, M, (112, 112), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(
            aligned,
            1.0 / 127.5,
            (112, 112),
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        emb = self.rec_sess.run(None, {self.rec_input_name: blob})[0][0].astype(np.float32)
        norm = float(np.linalg.norm(emb))
        if norm > 1e-12:
            emb = emb / norm
        return emb

    def analyze(self, img: np.ndarray, min_face_px: int = 20) -> List[FaceDetection]:
        """Rileva tutti i volti visibili nell'immagine con embedding ArcFace."""
        dets, kpss = self.detect_raw(img)
        results: List[FaceDetection] = []
        h_img, w_img = img.shape[:2]

        for i in range(len(dets)):
            bbox = dets[i, :4].copy()
            score = float(dets[i, 4])
            kps = kpss[i]

            bw = min(w_img, bbox[2]) - max(0.0, bbox[0])
            bh = min(h_img, bbox[3]) - max(0.0, bbox[1])
            if bw < min_face_px or bh < min_face_px:
                continue

            emb = self.get_embedding(img, kps)
            frontal = _compute_frontal_score(kps)
            results.append(
                FaceDetection(
                    bbox=bbox,
                    score=score,
                    kps=kps,
                    embedding=emb,
                    frontal_score=frontal,
                )
            )
        return results
