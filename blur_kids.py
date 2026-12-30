#!/usr/bin/env python3
"""
Motore core e CLI di BimbiSafe: oscura localmente i volti dei soli bambini in un video,
lasciando in chiaro gli adulti e senza oscurare chi è ripreso di spalle.
"""

from __future__ import annotations

import argparse
import heapq
import subprocess
import sys
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import cv2
import imageio_ffmpeg
import numpy as np

from face_engine import (
    FAIRFACE_CENTERS,
    FAIRFACE_LABELS,
    FaceDetection,
    FaceEngine,
    extract_square_face_crop,
    get_resource_path,
)
from select_ui import run_interactive_selection

ProgressCallback = Callable[[int, int, str], None]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def imread_unicode(path: Path) -> np.ndarray:
    """Legge un'immagine supportando percorsi Unicode (accenti su Windows) e orientamento EXIF."""
    raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Impossibile decodificare l'immagine: {path}")
    return img


def imwrite_unicode(path: Path, img: np.ndarray, quality: int = 95) -> None:
    """Salva un'immagine supportando percorsi Unicode su Windows e macOS."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        ext = ".jpg"
    params: List[int] = []
    if ext in {".jpg", ".jpeg"}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    elif ext == ".webp":
        params = [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"Impossibile salvare l'immagine: {path}")
    path.write_bytes(buf.tobytes())


class CancelledError(Exception):
    """Sollevata quando l'utente annulla l'analisi o l'esportazione."""


@dataclass
class TrackObs:
    frame_idx: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    score: float
    embedding: np.ndarray
    frontal_score: float


@dataclass
class CropSample:
    quality: float
    frame_idx: int
    crop: np.ndarray


@dataclass
class Tracklet:
    track_id: int
    observations: List[TrackObs] = field(default_factory=list)
    _top_crops: List[Tuple[float, int, np.ndarray]] = field(default_factory=list)
    _max_crops: int = 12

    @property
    def last_obs(self) -> TrackObs:
        return self.observations[-1]

    @property
    def frame_set(self) -> Set[int]:
        return {o.frame_idx for o in self.observations}

    def add_crop_candidate(self, frame: np.ndarray, det: FaceDetection, frame_idx: int) -> None:
        bw = float(det.bbox[2] - det.bbox[0])
        bh = float(det.bbox[3] - det.bbox[1])
        area_term = np.sqrt(max(1.0, bw * bh))
        base_q = float(det.score * (0.25 + 0.75 * det.frontal_score) * area_term)

        if len(self._top_crops) >= self._max_crops and base_q * 2.0 < self._top_crops[0][0]:
            return

        crop = extract_square_face_crop(frame, det.bbox, pad=0.25)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if gray.shape[0] > 96:
            gray = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharp_factor = float(np.clip(np.log1p(sharpness) / 5.0, 0.3, 1.8))
        quality = base_q * sharp_factor

        item = (quality, frame_idx, crop)
        if len(self._top_crops) < self._max_crops:
            heapq.heappush(self._top_crops, item)
        elif quality > self._top_crops[0][0]:
            heapq.heapreplace(self._top_crops, item)

    def get_best_crops(self) -> List[CropSample]:
        return [
            CropSample(quality=q, frame_idx=f, crop=c)
            for q, f, c in sorted(self._top_crops, key=lambda x: x[0], reverse=True)
        ]

    def mean_embedding(self) -> np.ndarray:
        weights = np.array(
            [max(0.1, o.score * (0.4 + 0.6 * o.frontal_score)) for o in self.observations],
            dtype=np.float32,
        )
        embs = np.stack([o.embedding for o in self.observations], axis=0)
        avg = (embs * weights[:, None]).sum(axis=0)
        norm = float(np.linalg.norm(avg))
        return avg / (norm + 1e-12)


@dataclass
class PersonCluster:
    person_id: int
    tracklets: List[Tracklet] = field(default_factory=list)
    estimated_age: float = 0.0
    age_probs: Optional[np.ndarray] = None
    top_bucket: str = ""
    top_bucket_prob: float = 0.0
    is_child: bool = False
    reason: str = ""
    best_crop: Optional[np.ndarray] = None

    @property
    def total_frames(self) -> int:
        return sum(len(t.observations) for t in self.tracklets)

    def all_observations(self) -> List[TrackObs]:
        obs: List[TrackObs] = []
        for t in self.tracklets:
            obs.extend(t.observations)
        return obs

    def top_crop_samples(self, limit: int = 15) -> List[CropSample]:
        samples: List[CropSample] = []
        for t in self.tracklets:
            samples.extend(t.get_best_crops())
        samples.sort(key=lambda s: s.quality, reverse=True)
        return samples[:limit]

    def mean_embedding(self) -> np.ndarray:
        all_obs = self.all_observations()
        weights = np.array(
            [max(0.1, o.score * (0.4 + 0.6 * o.frontal_score)) for o in all_obs],
            dtype=np.float32,
        )
        embs = np.stack([o.embedding for o in all_obs], axis=0)
        avg = (embs * weights[:, None]).sum(axis=0)
        norm = float(np.linalg.norm(avg))
        return avg / (norm + 1e-12)


@dataclass
class VideoAnalysis:
    input_path: Path
    width: int
    height: int
    fps: float
    total_frames: int
    clusters: List[PersonCluster]
    is_image: bool = False


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    xx1 = max(float(a[0]), float(b[0]))
    yy1 = max(float(a[1]), float(b[1]))
    xx2 = min(float(a[2]), float(b[2]))
    yy2 = min(float(a[3]), float(b[3]))
    w = max(0.0, xx2 - xx1)
    h = max(0.0, yy2 - yy1)
    inter = w * h
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / (area_a + area_b - inter + 1e-12)


def _normalized_center_dist(a: np.ndarray, b: np.ndarray) -> float:
    ca = np.array([(a[0] + a[2]) * 0.5, (a[1] + a[3]) * 0.5], dtype=np.float32)
    cb = np.array([(b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5], dtype=np.float32)
    size = max(
        float(a[2] - a[0]),
        float(a[3] - a[1]),
        float(b[2] - b[0]),
        float(b[3] - b[1]),
        1.0,
    )
    return float(np.linalg.norm(ca - cb)) / size


def load_reference_embeddings(ref_dir: Optional[Path], engine: FaceEngine) -> List[np.ndarray]:
    if ref_dir is None:
        return []
    if not ref_dir.is_dir():
        raise FileNotFoundError(f"Cartella di riferimento non trovata: {ref_dir}")

    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    embs: List[np.ndarray] = []
    for p in sorted(ref_dir.iterdir()):
        if p.suffix.lower() not in exts:
            continue
        try:
            img = imread_unicode(p)
        except Exception:
            continue
        dets = engine.analyze(img)
        if not dets:
            if sys.stderr is not None:
                print(f"[Avviso] Nessun volto rilevato in {p.name}", file=sys.stderr)
            continue
        biggest = max(dets, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
        embs.append(biggest.embedding)
    return embs


def cluster_tracklets(tracklets: List[Tracklet], reid_thresh: float = 0.42) -> List[PersonCluster]:
    if not tracklets:
        return []

    sorted_tracks = sorted(tracklets, key=lambda t: len(t.observations), reverse=True)
    clusters: List[PersonCluster] = []
    cluster_frames: List[Set[int]] = []

    for tr in sorted_tracks:
        tr_emb = tr.mean_embedding()
        tr_frames = tr.frame_set

        best_idx = -1
        best_sim = -1.0

        for idx, cl in enumerate(clusters):
            if tr_frames & cluster_frames[idx]:
                continue
            sim = float(np.dot(tr_emb, cl.mean_embedding()))
            if sim >= reid_thresh and sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx >= 0:
            clusters[best_idx].tracklets.append(tr)
            cluster_frames[best_idx].update(tr_frames)
        else:
            clusters.append(PersonCluster(person_id=len(clusters) + 1, tracklets=[tr]))
            cluster_frames.append(set(tr_frames))

    clusters.sort(key=lambda c: c.total_frames, reverse=True)
    for i, c in enumerate(clusters, start=1):
        c.person_id = i
    return clusters


def classify_persons(
    clusters: List[PersonCluster],
    engine: FaceEngine,
    max_age: float,
    exclude_embs: List[np.ndarray],
    include_embs: List[np.ndarray],
    blur_ids: Set[int],
    keep_ids: Set[int],
    ref_thresh: float = 0.38,
) -> None:
    for cl in clusters:
        samples = cl.top_crop_samples(limit=15)
        if samples:
            cl.best_crop = samples[0].crop
            probs_list = []
            weights = []
            for s in samples:
                probs_list.append(engine.predict_age_probs_from_crop(s.crop))
                weights.append(max(0.1, s.quality))
            w = np.array(weights, dtype=np.float32)
            w /= w.sum()
            mean_probs = (np.stack(probs_list, axis=0) * w[:, None]).sum(axis=0)
            cl.age_probs = mean_probs
            cl.estimated_age = float(np.dot(mean_probs, FAIRFACE_CENTERS))
            top_idx = int(np.argmax(mean_probs))
            cl.top_bucket = FAIRFACE_LABELS[top_idx]
            cl.top_bucket_prob = float(mean_probs[top_idx])
        else:
            cl.age_probs = np.zeros(len(FAIRFACE_LABELS), dtype=np.float32)
            cl.estimated_age = 30.0
            cl.top_bucket = "N/A"
            cl.top_bucket_prob = 0.0

        if cl.person_id in keep_ids:
            cl.is_child = False
            cl.reason = "escluso manualmente (--keep-ids)"
            continue
        if cl.person_id in blur_ids:
            cl.is_child = True
            cl.reason = "incluso manualmente (--blur-ids)"
            continue

        cl_emb = cl.mean_embedding()

        if exclude_embs:
            max_exc = max(float(np.dot(cl_emb, e)) for e in exclude_embs)
            if max_exc >= ref_thresh:
                cl.is_child = False
                cl.reason = f"foto adulto (--exclude-dir, sim={max_exc:.2f})"
                continue

        if include_embs:
            max_inc = max(float(np.dot(cl_emb, e)) for e in include_embs)
            if max_inc >= ref_thresh:
                cl.is_child = True
                cl.reason = f"foto bambino (--include-dir, sim={max_inc:.2f})"
                continue

        p_under_20 = float(cl.age_probs[0] + cl.age_probs[1] + cl.age_probs[2])
        if cl.estimated_age <= max_age:
            cl.is_child = True
            cl.reason = f"età {cl.estimated_age:.1f} <= {max_age:g}"
        elif max_age >= 10.0 and cl.top_bucket in {"0-2", "3-9"}:
            cl.is_child = True
            cl.reason = f"fascia principale {cl.top_bucket} ({cl.top_bucket_prob*100:.0f}%)"
        elif max_age >= 15.0 and p_under_20 >= 0.55:
            cl.is_child = True
            cl.reason = f"probabilità <20 anni = {p_under_20*100:.0f}%"
        else:
            cl.is_child = False
            cl.reason = f"età {cl.estimated_age:.1f} > {max_age:g}"


def build_frame_boxes(
    clusters: List[PersonCluster],
    interp_gap: int = 5,
    smooth_window: int = 3,
) -> Tuple[Dict[int, List[Tuple[np.ndarray, int, float, bool]]], Dict[int, List[np.ndarray]]]:
    blur_boxes: Dict[int, List[np.ndarray]] = defaultdict(list)
    debug_boxes: Dict[int, List[Tuple[np.ndarray, int, float, bool]]] = defaultdict(list)

    for cl in clusters:
        for tr in cl.tracklets:
            obs = sorted(tr.observations, key=lambda o: o.frame_idx)
            if not obs:
                continue

            segments: List[List[Tuple[int, np.ndarray]]] = []
            cur_seg: List[Tuple[int, np.ndarray]] = [(obs[0].frame_idx, obs[0].bbox.copy())]

            for prev_o, next_o in zip(obs, obs[1:]):
                gap = next_o.frame_idx - prev_o.frame_idx - 1
                dist = _normalized_center_dist(prev_o.bbox, next_o.bbox)
                if 0 < gap <= interp_gap and dist < 2.2:
                    for step in range(1, gap + 1):
                        alpha = step / float(gap + 1)
                        interp_box = (1.0 - alpha) * prev_o.bbox + alpha * next_o.bbox
                        cur_seg.append((prev_o.frame_idx + step, interp_box))
                    cur_seg.append((next_o.frame_idx, next_o.bbox.copy()))
                elif gap == 0:
                    cur_seg.append((next_o.frame_idx, next_o.bbox.copy()))
                else:
                    segments.append(cur_seg)
                    cur_seg = [(next_o.frame_idx, next_o.bbox.copy())]
            segments.append(cur_seg)

            half_w = max(0, smooth_window // 2)
            for seg in segments:
                boxes = np.stack([b for _, b in seg], axis=0)
                n = len(seg)
                for i in range(n):
                    lo = max(0, i - half_w)
                    hi = min(n, i + half_w + 1)
                    smooth_box = boxes[lo:hi].mean(axis=0)
                    fidx = seg[i][0]
                    debug_boxes[fidx].append((smooth_box, cl.person_id, cl.estimated_age, cl.is_child))
                    if cl.is_child:
                        blur_boxes[fidx].append(smooth_box)

    return debug_boxes, blur_boxes


def apply_oval_blur(
    frame: np.ndarray,
    bbox: np.ndarray,
    padding: float = 0.25,
    strength: float = 1.0,
) -> None:
    """Applica una sfocatura gaussiana morbida a forma ovale (con bordi sfumati) direttamente sul frame."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = x2 - x1
    bh = y2 - y1
    if bw < 2 or bh < 2:
        return

    pad_x = bw * padding
    pad_y = bh * padding
    ex1 = max(0, int(np.floor(x1 - pad_x)))
    ey1 = max(0, int(np.floor(y1 - pad_y)))
    ex2 = min(w_img, int(np.ceil(x2 + pad_x)))
    ey2 = min(h_img, int(np.ceil(y2 + pad_y)))

    roi_w = ex2 - ex1
    roi_h = ey2 - ey1
    if roi_w < 4 or roi_h < 4:
        return

    roi = frame[ey1:ey2, ex1:ex2]

    base_k = int(max(roi_w, roi_h) * 0.45 * strength)
    ksize = max(15, base_k | 1)
    if ksize > 75:
        scale = 75.0 / ksize
        small = cv2.resize(
            roi,
            (max(4, int(roi_w * scale)), max(4, int(roi_h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        small_blur = cv2.GaussianBlur(small, (0, 0), sigmaX=12.0 * strength, sigmaY=12.0 * strength)
        blurred = cv2.resize(small_blur, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
    else:
        sigma = max(5.0, ksize * 0.35)
        blurred = cv2.GaussianBlur(roi, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

    mask = np.zeros((roi_h, roi_w), dtype=np.float32)
    center = (roi_w // 2, roi_h // 2)
    axes = (max(1, int(roi_w * 0.42)), max(1, int(roi_h * 0.44)))
    cv2.ellipse(mask, center, axes, 0.0, 0.0, 360.0, 1.0, -1)

    feather_k = max(7, int(min(roi_w, roi_h) * 0.22) | 1)
    mask = cv2.GaussianBlur(mask, (feather_k, feather_k), 0)
    mask = np.clip(mask, 0.0, 1.0)[:, :, None]

    blended = roi.astype(np.float32) * (1.0 - mask) + blurred.astype(np.float32) * mask
    frame[ey1:ey2, ex1:ex2] = np.clip(blended, 0, 255).astype(np.uint8)


def save_face_thumbnails(clusters: List[PersonCluster], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for cl in clusters:
        if cl.best_crop is None:
            continue
        tag = "BAMBINO_OSCURATO" if cl.is_child else "ADULTO_MANTENUTO"
        filename = f"id_{cl.person_id:02d}_fascia_{cl.top_bucket}_eta_{cl.estimated_age:.0f}_{tag}.jpg"
        cv2.imwrite(str(out_dir / filename), cl.best_crop)


def parse_id_list(raw: Optional[str]) -> Set[int]:
    if not raw:
        return set()
    ids: Set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if part:
            ids.add(int(part))
    return ids


def analyze_image(
    input_path: Path,
    engine: FaceEngine,
    max_age: float = 16.0,
    min_face: int = 20,
    exclude_embs: Optional[List[np.ndarray]] = None,
    include_embs: Optional[List[np.ndarray]] = None,
    blur_ids: Optional[Set[int]] = None,
    keep_ids: Optional[Set[int]] = None,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> VideoAnalysis:
    """Analizza una singola fotografia rilevando tutti i volti e stimando l'età con FairFace ViT."""
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("Analisi annullata.")
    if progress_cb is not None:
        progress_cb(0, 1, "Lettura immagine e rilevamento volti...")

    img = imread_unicode(input_path)
    height, width = img.shape[:2]
    dets = engine.analyze(img, min_face_px=min_face)

    # Ordina i volti da sinistra a destra per assegnare ID intuitivi nella foto
    dets.sort(key=lambda d: float(d.bbox[0]))

    clusters: List[PersonCluster] = []
    for idx, det in enumerate(dets, start=1):
        tr = Tracklet(
            track_id=idx,
            observations=[
                TrackObs(
                    frame_idx=0,
                    bbox=det.bbox,
                    score=det.score,
                    embedding=det.embedding,
                    frontal_score=det.frontal_score,
                )
            ],
        )
        tr.add_crop_candidate(img, det, 0)
        clusters.append(PersonCluster(person_id=idx, tracklets=[tr]))

    if progress_cb is not None:
        progress_cb(1, 1, "Stima età sui volti rilevati...")

    classify_persons(
        clusters=clusters,
        engine=engine,
        max_age=max_age,
        exclude_embs=exclude_embs or [],
        include_embs=include_embs or [],
        blur_ids=blur_ids or set(),
        keep_ids=keep_ids or set(),
    )

    return VideoAnalysis(
        input_path=input_path,
        width=width,
        height=height,
        fps=1.0,
        total_frames=1,
        clusters=clusters,
        is_image=True,
    )


def analyze_video(
    input_path: Path,
    engine: FaceEngine,
    max_age: float = 16.0,
    min_face: int = 20,
    reid_thresh: float = 0.42,
    exclude_embs: Optional[List[np.ndarray]] = None,
    include_embs: Optional[List[np.ndarray]] = None,
    blur_ids: Optional[Set[int]] = None,
    keep_ids: Optional[Set[int]] = None,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> VideoAnalysis:
    """Passo 1: analizza un video (o una singola immagine), traccia i volti e stima l'età per persona."""
    if is_image_file(input_path):
        return analyze_image(
            input_path=input_path,
            engine=engine,
            max_age=max_age,
            min_face=min_face,
            exclude_embs=exclude_embs,
            include_embs=include_embs,
            blur_ids=blur_ids,
            keep_ids=keep_ids,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    est_total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    tracklets: List[Tracklet] = []
    active_tracks: List[Tracklet] = []
    max_track_gap = max(12, int(round(fps * 0.6)))

    frame_idx = 0
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Analisi annullata.")

            ret, frame = cap.read()
            if not ret:
                break

            dets: List[FaceDetection] = engine.analyze(frame, min_face_px=min_face)
            active_tracks = [t for t in active_tracks if frame_idx - t.last_obs.frame_idx <= max_track_gap]

            used_tracks: Set[int] = set()
            used_dets: Set[int] = set()

            pairs: List[Tuple[float, int, int]] = []
            for d_idx, det in enumerate(dets):
                for t_idx, tr in enumerate(active_tracks):
                    last = tr.last_obs
                    iou = _bbox_iou(det.bbox, last.bbox)
                    cdist = _normalized_center_dist(det.bbox, last.bbox)
                    sim = float(np.dot(det.embedding, last.embedding))

                    dt = frame_idx - last.frame_idx
                    max_dist = 1.1 + 0.12 * dt
                    if (iou > 0.25 and sim > 0.15) or (cdist < max_dist and sim > 0.35) or (iou > 0.45):
                        score = 0.55 * sim + 0.30 * iou + 0.15 * max(0.0, 1.0 - cdist / max_dist)
                        pairs.append((score, d_idx, t_idx))

            pairs.sort(key=lambda x: x[0], reverse=True)
            for score, d_idx, t_idx in pairs:
                if d_idx in used_dets or t_idx in used_tracks:
                    continue
                used_dets.add(d_idx)
                used_tracks.add(t_idx)
                det = dets[d_idx]
                tr = active_tracks[t_idx]
                tr.observations.append(
                    TrackObs(
                        frame_idx=frame_idx,
                        bbox=det.bbox,
                        score=det.score,
                        embedding=det.embedding,
                        frontal_score=det.frontal_score,
                    )
                )
                tr.add_crop_candidate(frame, det, frame_idx)

            for d_idx, det in enumerate(dets):
                if d_idx in used_dets:
                    continue
                tr = Tracklet(
                    track_id=len(tracklets) + 1,
                    observations=[
                        TrackObs(
                            frame_idx=frame_idx,
                            bbox=det.bbox,
                            score=det.score,
                            embedding=det.embedding,
                            frontal_score=det.frontal_score,
                        )
                    ],
                )
                tr.add_crop_candidate(frame, det, frame_idx)
                tracklets.append(tr)
                active_tracks.append(tr)

            frame_idx += 1
            if progress_cb is not None:
                progress_cb(frame_idx, max(est_total, frame_idx), "Analisi fotogrammi e tracciamento volti...")
    finally:
        cap.release()

    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("Analisi annullata.")

    if progress_cb is not None:
        progress_cb(frame_idx, max(1, frame_idx), "Raggruppamento identità e stima età...")

    clusters = cluster_tracklets(tracklets, reid_thresh=reid_thresh)
    classify_persons(
        clusters=clusters,
        engine=engine,
        max_age=max_age,
        exclude_embs=exclude_embs or [],
        include_embs=include_embs or [],
        blur_ids=blur_ids or set(),
        keep_ids=keep_ids or set(),
    )

    return VideoAnalysis(
        input_path=input_path,
        width=width,
        height=height,
        fps=fps,
        total_frames=frame_idx,
        clusters=clusters,
    )


def render_blurred_image(
    analysis: VideoAnalysis,
    output_path: Path,
    padding: float = 0.25,
    strength: float = 1.0,
    debug: bool = False,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    """Applica la sfocatura ovale ai volti selezionati in una singola foto e salva il file."""
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("Esportazione annullata.")

    img = imread_unicode(analysis.input_path)
    for cl in analysis.clusters:
        for obs in cl.all_observations():
            if cl.is_child:
                apply_oval_blur(img, obs.bbox, padding=padding, strength=strength)
            if debug:
                x1, y1, x2, y2 = [int(round(v)) for v in obs.bbox]
                color = (0, 80, 255) if cl.is_child else (0, 220, 80)
                label = f"ID {cl.person_id} ({cl.estimated_age:.0f}a) {'BLUR' if cl.is_child else 'OK'}"
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    img,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                    cv2.LINE_AA,
                )

    imwrite_unicode(output_path, img, quality=95)
    if progress_cb is not None:
        progress_cb(1, 1, "Immagine salvata con successo!")


def render_blurred_video(
    analysis: VideoAnalysis,
    output_path: Path,
    padding: float = 0.25,
    strength: float = 1.0,
    interp_gap: int = 5,
    smooth: int = 3,
    crf: int = 18,
    debug: bool = False,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    """Passo 2: applica la sfocatura ovale ai volti selezionati ed esporta video MP4 o immagine."""
    if analysis.is_image:
        render_blurred_image(
            analysis=analysis,
            output_path=output_path,
            padding=padding,
            strength=strength,
            debug=debug,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
        return

    debug_boxes, blur_boxes = build_frame_boxes(
        analysis.clusters,
        interp_gap=interp_gap,
        smooth_window=smooth,
    )

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{analysis.width}x{analysis.height}",
        "-r",
        f"{analysis.fps:.6f}",
        "-i",
        "-",
        "-i",
        str(analysis.input_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(output_path),
    ]

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )
    assert proc.stdin is not None

    cap = cv2.VideoCapture(str(analysis.input_path))
    out_idx = 0
    cancelled = False
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break

            ret, frame = cap.read()
            if not ret:
                break

            for box in blur_boxes.get(out_idx, []):
                apply_oval_blur(frame, box, padding=padding, strength=strength)

            if debug:
                for box, pid, est_age, is_child in debug_boxes.get(out_idx, []):
                    x1, y1, x2, y2 = [int(round(v)) for v in box]
                    color = (0, 80, 255) if is_child else (0, 220, 80)
                    label = f"ID {pid} ({est_age:.0f}a) {'BLUR' if is_child else 'OK'}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

            proc.stdin.write(frame.tobytes())
            out_idx += 1
            if progress_cb is not None:
                progress_cb(
                    out_idx,
                    max(1, analysis.total_frames),
                    "Applicazione sfocatura ed esportazione video...",
                )
    finally:
        cap.release()
        try:
            proc.stdin.close()
        except Exception:
            pass
        if cancelled:
            proc.terminate()
            proc.wait()
            if output_path.exists():
                try:
                    output_path.unlink()
                except OSError:
                    pass
            raise CancelledError("Esportazione annullata.")
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        retcode = proc.wait()

    if retcode != 0:
        raise RuntimeError(f"Errore FFmpeg (codice {retcode}):\n{stderr_out}")


def process_video(args: argparse.Namespace) -> None:
    from tqdm import tqdm

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        print(f"Errore: file non trovato: {input_path}", file=sys.stderr)
        sys.exit(1)

    is_img = is_image_file(input_path)
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    elif is_img:
        out_ext = input_path.suffix.lower() if input_path.suffix.lower() in {".png", ".webp"} else ".jpg"
        output_path = input_path.with_name(f"{input_path.stem}_blurred{out_ext}")
    else:
        output_path = input_path.with_name(f"{input_path.stem}_blurred.mp4")

    model_dir = Path(args.models_dir).expanduser().resolve()
    age_model_path = Path(args.age_model).expanduser().resolve()
    print("Caricamento modelli locali (SCRFD + ArcFace + FairFace ViT)...")
    engine = FaceEngine(
        model_dir=model_dir,
        age_model_path=age_model_path,
        det_size=args.det_size,
        det_thresh=args.det_thresh,
        use_coreml=args.coreml,
    )

    exclude_embs = load_reference_embeddings(
        Path(args.exclude_dir).expanduser().resolve() if args.exclude_dir else None,
        engine,
    )
    include_embs = load_reference_embeddings(
        Path(args.include_dir).expanduser().resolve() if args.include_dir else None,
        engine,
    )
    blur_ids = parse_id_list(args.blur_ids)
    keep_ids = parse_id_list(args.keep_ids)

    if is_img:
        probe_img = imread_unicode(input_path)
        height, width = probe_img.shape[:2]
        fps, total_frames = 1.0, 1
        print(f"Immagine: {input_path.name} ({width}x{height})")
    else:
        cap_probe = cv2.VideoCapture(str(input_path))
        if not cap_probe.isOpened():
            print(f"Errore: impossibile aprire il video {input_path}", file=sys.stderr)
            sys.exit(1)
        fps = cap_probe.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT))
        cap_probe.release()
        print(f"Video: {input_path.name} ({width}x{height} @ {fps:.2f} fps, ~{total_frames} frame)")

    pbar1 = tqdm(total=total_frames if total_frames > 0 else None, desc="1/2 Analisi volti", unit="frame")
    last_f = 0

    def _on_p1(done: int, total: int, _msg: str) -> None:
        nonlocal last_f
        if done > last_f:
            pbar1.update(done - last_f)
            last_f = done

    analysis = analyze_video(
        input_path=input_path,
        engine=engine,
        max_age=args.max_age,
        min_face=args.min_face,
        reid_thresh=args.reid_thresh,
        exclude_embs=exclude_embs,
        include_embs=include_embs,
        blur_ids=blur_ids,
        keep_ids=keep_ids,
        progress_cb=_on_p1,
    )
    pbar1.close()

    clusters = analysis.clusters
    print("\n--- Riepilogo persone rilevate ---")
    if not clusters:
        print("Nessun volto rilevato nel video.")
    else:
        for cl in clusters:
            status = "OSCURATO (bambino)" if cl.is_child else "MANTENUTO (adulto)"
            print(
                f"  ID {cl.person_id:2d} | {cl.total_frames:4d} frame | "
                f"fascia: {cl.top_bucket:>5s} ({cl.top_bucket_prob*100:2.0f}%) | "
                f"età: {cl.estimated_age:4.1f} | {status} [{cl.reason}]"
            )
    print("----------------------------------\n")

    if args.save_faces:
        faces_dir = Path(args.save_faces).expanduser().resolve()
        save_face_thumbnails(clusters, faces_dir)
        print(f"Miniature dei volti salvate in: {faces_dir}")

    if args.select and clusters:
        selected_ids = run_interactive_selection(
            clusters=clusters,
            video_name=input_path.name,
            initial_max_age=args.max_age,
        )
        if selected_ids is None:
            sys.exit(0)
        for cl in clusters:
            cl.is_child = cl.person_id in selected_ids
            cl.reason = "selezione manuale (--select)"
        print(f"Selezione confermata: {len(selected_ids)} persone da oscurare su {len(clusters)}.\n")

    pbar2 = tqdm(total=analysis.total_frames, desc="2/2 Oscuramento & export", unit="frame")
    last_out = 0

    def _on_p2(done: int, _total: int, _msg: str) -> None:
        nonlocal last_out
        if done > last_out:
            pbar2.update(done - last_out)
            last_out = done

    try:
        render_blurred_video(
            analysis=analysis,
            output_path=output_path,
            padding=args.padding,
            strength=args.strength,
            interp_gap=args.interp_gap,
            smooth=args.smooth,
            crf=args.crf,
            debug=args.debug,
            progress_cb=_on_p2,
        )
    finally:
        pbar2.close()

    print(f"Fatto! Video salvato in: {output_path}")


def build_parser() -> argparse.ArgumentParser:
    default_models = get_resource_path("models/buffalo_l")
    default_age_model = get_resource_path("models/fairface_age/model_quantized.onnx")

    parser = argparse.ArgumentParser(
        description="BimbiSafe CLI — Oscura automaticamente i volti dei soli bambini in un video (100% locale)."
    )
    parser.add_argument("input", help="Percorso del video di ingresso (es. video.mp4, .mov)")
    parser.add_argument("-o", "--output", help="Percorso del video di uscita (default: <nome>_blurred.mp4)")
    parser.add_argument(
        "--max-age",
        type=float,
        default=16.0,
        help="Età massima stimata (anni) per considerare un volto come bambino (default: 16)",
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=0.25,
        help="Margine extra attorno al volto per la sfocatura ovale (default: 0.25)",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="Intensità della sfocatura gaussiana (default: 1.0; aumenta a 1.3 per blur ancora più forte)",
    )
    parser.add_argument(
        "--det-thresh",
        type=float,
        default=0.45,
        help="Soglia di confidenza del rilevatore volti (default: 0.45; abbassa a 0.35 per volti sfocati/di profilo)",
    )
    parser.add_argument(
        "--det-size",
        type=int,
        default=640,
        help="Risoluzione di rilevamento (default: 640; usa 960 o 1280 se i bambini sono molto lontani)",
    )
    parser.add_argument(
        "--min-face",
        type=int,
        default=20,
        help="Dimensione minima in pixel di un volto rilevabile (default: 20)",
    )
    parser.add_argument(
        "--interp-gap",
        type=int,
        default=5,
        help="Numero massimo di frame mancanti da interpolare contro lo sfarfallio (default: 5)",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=3,
        help="Finestra di smoothing temporale (in frame) della posizione dell'ovale (default: 3)",
    )
    parser.add_argument(
        "--reid-thresh",
        type=float,
        default=0.42,
        help="Soglia di similarità per raggruppare la stessa persona se si gira e riappare (default: 0.42)",
    )
    parser.add_argument(
        "--exclude-dir",
        help="Cartella opzionale con foto degli adulti da NON oscurare mai",
    )
    parser.add_argument(
        "--include-dir",
        help="Cartella opzionale con foto dei bambini da oscurare sempre",
    )
    parser.add_argument(
        "--blur-ids",
        help="ID persona (separati da virgola, es. 1,3) da forzare come oscurati",
    )
    parser.add_argument(
        "--keep-ids",
        help="ID persona (separati da virgola, es. 2) da NON oscurare",
    )
    parser.add_argument(
        "--save-faces",
        help="Cartella opzionale in cui salvare una miniatura per ciascun ID rilevato",
    )
    parser.add_argument(
        "--select",
        action="store_true",
        help="Apre una pagina locale nel browser con le miniature dei volti per confermare/modificare chi oscurare prima di esportare",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Disegna riquadri, ID ed età stimata sul video finale per verificare le soglie",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=18,
        help="Qualità video H.264 (18 = ottima qualità, 23 = file più leggero; default: 18)",
    )
    parser.add_argument(
        "--coreml",
        action="store_true",
        help="Abilita accelerazione sperimentale CoreML (default: CPU Apple Silicon)",
    )
    parser.add_argument(
        "--models-dir",
        default=str(default_models),
        help="Cartella contenente i modelli ONNX buffalo_l",
    )
    parser.add_argument(
        "--age-model",
        default=str(default_age_model),
        help="Percorso del modello ONNX FairFace ViT per la stima età",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    process_video(args)


if __name__ == "__main__":
    main()
