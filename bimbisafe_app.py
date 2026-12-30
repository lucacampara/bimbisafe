#!/usr/bin/env python3
"""
BimbiSafe — Applicazione Desktop (Windows & macOS) per oscurare i volti dei bambini nei video.
Funziona al 100% in locale tramite pywebview + ONNX Runtime + FFmpeg integrato.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import webview
from webview.dom import DOMEventHandler

from blur_kids import (
    IMAGE_EXTENSIONS,
    CancelledError,
    VideoAnalysis,
    analyze_video,
    imread_unicode,
    is_image_file,
    render_blurred_video,
)
from face_engine import FaceEngine, get_resource_path
from select_ui import _encode_thumb_b64, _select_diverse_crops

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mts", ".m2ts", ".wmv"}
SUPPORTED_EXTENSIONS = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS


def _format_duration(seconds: float) -> str:
    if seconds <= 0 or not (seconds < 1e9):
        return "0:00"
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


def _probe_media(path: Path) -> Dict[str, Any]:
    size_mb = path.stat().st_size / (1024.0 * 1024.0)
    if is_image_file(path):
        img = imread_unicode(path)
        height, width = img.shape[:2]
        return {
            "path": str(path),
            "name": path.name,
            "is_image": True,
            "width": width,
            "height": height,
            "fps": 0,
            "frames": 1,
            "duration_str": "Foto",
            "size_mb": f"{size_mb:.1f} MB",
        }

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("Impossibile leggere questo file video.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if width <= 0 or height <= 0:
        raise RuntimeError("Formato video non valido o non supportato.")
    duration = frames / fps if fps > 0 and frames > 0 else 0.0
    return {
        "path": str(path),
        "name": path.name,
        "is_image": False,
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "frames": frames,
        "duration_str": _format_duration(duration),
        "size_mb": f"{size_mb:.1f} MB",
    }


class BimbiSafeAPI:
    """API Python esposta all'interfaccia grafica pywebview."""

    def __init__(self) -> None:
        self._window: Optional[webview.Window] = None
        self._lock = threading.Lock()
        self._engine_cache: Dict[Tuple[int, float], FaceEngine] = {}
        self._cancel_event = threading.Event()

        self._selected_video: Optional[Path] = None
        self._dropped_path: Optional[Path] = None
        self._analysis: Optional[VideoAnalysis] = None
        self._persons_payload: List[Dict[str, Any]] = []
        self._output_path: Optional[Path] = None

        self._phase: str = "idle"
        self._done: int = 0
        self._total: int = 1
        self._message: str = ""
        self._error: str = ""
        self._start_ts: float = 0.0

    def bind_window(self, window: webview.Window) -> None:
        self._window = window

    def set_dropped_path(self, raw_path: str) -> None:
        p = Path(raw_path).expanduser().resolve()
        if p.is_file():
            with self._lock:
                self._dropped_path = p

    def consume_dropped_video(self) -> Dict[str, Any]:
        with self._lock:
            p = self._dropped_path
            self._dropped_path = None
        if p is None:
            return {"ok": False}
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return {
                "ok": False,
                "error": f"Formato non supportato ({p.suffix}). Scegli un video (MP4, MOV, AVI, MKV) o una foto (JPG, PNG, WebP).",
            }
        try:
            info = _probe_media(p)
            self._selected_video = p
            return {"ok": True, "video": info}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def pick_video(self) -> Dict[str, Any]:
        if self._window is None:
            return {"ok": False, "error": "Finestra non pronta."}
        open_type = getattr(webview.FileDialog, "OPEN", webview.OPEN_DIALOG)
        start_dir = str(self._selected_video.parent) if self._selected_video else ""
        res = self._window.create_file_dialog(
            open_type,
            directory=start_dir,
            allow_multiple=False,
            file_types=(
                "Video e Foto (*.mp4;*.mov;*.m4v;*.avi;*.mkv;*.webm;*.wmv;*.jpg;*.jpeg;*.png;*.webp;*.bmp;*.tif;*.tiff)",
                "Solo Video (*.mp4;*.mov;*.m4v;*.avi;*.mkv;*.webm;*.wmv)",
                "Solo Foto (*.jpg;*.jpeg;*.png;*.webp;*.bmp;*.tif;*.tiff)",
                "Tutti i file (*.*)",
            ),
        )
        if not res:
            return {"ok": False, "cancelled": True}
        chosen = res[0] if isinstance(res, (list, tuple)) else res
        if not chosen:
            return {"ok": False, "cancelled": True}

        p = Path(chosen).expanduser().resolve()
        try:
            info = _probe_media(p)
            self._selected_video = p
            return {"ok": True, "video": info}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _get_engine(self, det_size: int, det_thresh: float) -> FaceEngine:
        key = (det_size, round(det_thresh, 3))
        if key not in self._engine_cache:
            models_dir = get_resource_path("models/buffalo_l")
            age_model = get_resource_path("models/fairface_age/model_quantized.onnx")
            self._engine_cache[key] = FaceEngine(
                model_dir=models_dir,
                age_model_path=age_model,
                det_size=det_size,
                det_thresh=det_thresh,
            )
        return self._engine_cache[key]

    def start_analysis(self, scene_mode: str = "normal", max_age: float = 16.0) -> Dict[str, Any]:
        if self._selected_video is None or not self._selected_video.is_file():
            return {"ok": False, "error": "Seleziona prima un file video valido."}

        with self._lock:
            if self._phase in ("analyzing", "rendering"):
                return {"ok": False, "error": "Un'operazione è già in corso."}
            self._cancel_event = threading.Event()
            self._phase = "analyzing"
            self._done = 0
            self._total = 1
            self._message = "Avvio motore AI locale..."
            self._error = ""
            self._analysis = None
            self._persons_payload = []
            self._start_ts = time.time()

        input_path = self._selected_video
        t = threading.Thread(
            target=self._run_analysis_worker,
            args=(input_path, scene_mode, float(max_age)),
            daemon=True,
        )
        t.start()
        return {"ok": True}

    def _run_analysis_worker(self, input_path: Path, scene_mode: str, max_age: float) -> None:
        try:
            if scene_mode == "action":
                det_size, det_thresh, min_face = 960, 0.35, 16
            else:
                det_size, det_thresh, min_face = 640, 0.45, 20

            engine = self._get_engine(det_size=det_size, det_thresh=det_thresh)
            with self._lock:
                self._start_ts = time.time()

            def _on_progress(done: int, total: int, msg: str) -> None:
                with self._lock:
                    self._done = done
                    self._total = max(1, total)
                    self._message = msg

            analysis = analyze_video(
                input_path=input_path,
                engine=engine,
                max_age=max_age,
                min_face=min_face,
                progress_cb=_on_progress,
                cancel_event=self._cancel_event,
            )

            persons: List[Dict[str, Any]] = []
            for cl in analysis.clusters:
                samples = cl.top_crop_samples(limit=15)
                crops = _select_diverse_crops(samples, count=3)
                thumbs = [_encode_thumb_b64(c, max_side=160) for c in crops]
                persons.append(
                    {
                        "id": cl.person_id,
                        "frames": cl.total_frames,
                        "top_bucket": cl.top_bucket,
                        "top_prob": int(round(cl.top_bucket_prob * 100)),
                        "est_age": f"{cl.estimated_age:.1f}",
                        "est_age_num": round(float(cl.estimated_age), 2),
                        "initial_blur": bool(cl.is_child),
                        "thumbs": thumbs,
                    }
                )

            with self._lock:
                self._analysis = analysis
                self._persons_payload = persons
                self._phase = "ready_to_select"
                self._message = "Analisi completata."
        except CancelledError:
            with self._lock:
                self._phase = "cancelled"
                self._message = "Operazione annullata."
        except Exception as exc:
            with self._lock:
                self._phase = "error"
                self._error = str(exc)

    def get_analysis_results(self) -> Dict[str, Any]:
        with self._lock:
            return {"persons": self._persons_payload}

    def pick_output_and_render(
        self,
        blur_ids: List[int],
        blur_preset: str = "standard",
        scene_mode: str = "normal",
    ) -> Dict[str, Any]:
        if self._window is None or self._analysis is None:
            return {"started": False, "error": "Analisi non disponibile."}

        inp = self._analysis.input_path
        save_type = getattr(webview.FileDialog, "SAVE", webview.SAVE_DIALOG)
        if self._analysis.is_image:
            in_ext = inp.suffix.lower()
            if in_ext == ".png":
                out_ext = ".png"
                ftypes = ("Immagine PNG (*.png)", "Immagine JPEG (*.jpg)")
            elif in_ext == ".webp":
                out_ext = ".webp"
                ftypes = ("Immagine WebP (*.webp)", "Immagine JPEG (*.jpg)")
            else:
                out_ext = ".jpg"
                ftypes = ("Immagine JPEG (*.jpg)", "Immagine PNG (*.png)")
            default_name = f"{inp.stem}_bimbisafe{out_ext}"
        else:
            out_ext = ".mp4"
            ftypes = ("Video MP4 (*.mp4)",)
            default_name = f"{inp.stem}_bimbisafe.mp4"

        res = self._window.create_file_dialog(
            save_type,
            directory=str(inp.parent),
            save_filename=default_name,
            file_types=ftypes,
        )
        if not res:
            return {"started": False, "cancelled": True}
        chosen = res[0] if isinstance(res, (list, tuple)) else res
        if not chosen:
            return {"started": False, "cancelled": True}

        out_path = Path(chosen).expanduser().resolve()
        if self._analysis.is_image:
            if out_path.suffix.lower() not in IMAGE_EXTENSIONS:
                out_path = out_path.with_suffix(out_ext)
        else:
            if out_path.suffix.lower() != ".mp4":
                out_path = out_path.with_suffix(".mp4")

        if out_path == inp.resolve():
            out_path = inp.with_name(f"{inp.stem}_bimbisafe{out_ext}")

        selected_set = {int(x) for x in blur_ids}
        for cl in self._analysis.clusters:
            cl.is_child = cl.person_id in selected_set

        with self._lock:
            if self._phase in ("analyzing", "rendering"):
                return {"started": False, "error": "Un'operazione è già in corso."}
            self._cancel_event = threading.Event()
            self._output_path = out_path
            self._phase = "rendering"
            self._done = 0
            self._total = max(1, self._analysis.total_frames)
            self._message = "Preparazione esportazione video..."
            self._error = ""
            self._start_ts = time.time()

        t = threading.Thread(
            target=self._run_render_worker,
            args=(self._analysis, out_path, blur_preset, scene_mode),
            daemon=True,
        )
        t.start()
        return {"started": True, "output_path": str(out_path)}

    def _run_render_worker(
        self,
        analysis: VideoAnalysis,
        out_path: Path,
        blur_preset: str,
        scene_mode: str,
    ) -> None:
        try:
            if blur_preset == "soft":
                padding, strength = 0.22, 0.85
            elif blur_preset == "strong":
                padding, strength = 0.32, 1.40
            else:
                padding, strength = 0.26, 1.05

            interp_gap = 8 if scene_mode == "action" else 5

            def _on_progress(done: int, total: int, msg: str) -> None:
                with self._lock:
                    self._done = done
                    self._total = max(1, total)
                    self._message = msg

            render_blurred_video(
                analysis=analysis,
                output_path=out_path,
                padding=padding,
                strength=strength,
                interp_gap=interp_gap,
                smooth=3,
                crf=18,
                progress_cb=_on_progress,
                cancel_event=self._cancel_event,
            )
            with self._lock:
                self._phase = "done"
                self._message = "Video salvato con successo!"
        except CancelledError:
            with self._lock:
                self._phase = "ready_to_select"
                self._message = "Esportazione annullata."
        except Exception as exc:
            with self._lock:
                self._phase = "error"
                self._error = str(exc)

    def cancel_task(self) -> Dict[str, Any]:
        self._cancel_event.set()
        return {"ok": True}

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            pct = int(min(100, round(self._done * 100.0 / max(1, self._total))))
            eta_str = ""
            if self._phase in ("analyzing", "rendering") and self._done > 5 and self._total > self._done:
                elapsed = max(0.1, time.time() - self._start_ts)
                fps_rate = self._done / elapsed
                if fps_rate > 0.1:
                    rem = (self._total - self._done) / fps_rate
                    eta_str = f"~{_format_duration(rem)} rimanenti"
            return {
                "phase": self._phase,
                "done": self._done,
                "total": self._total,
                "percent": pct,
                "message": self._message,
                "eta_str": eta_str,
                "error": self._error,
                "output_path": str(self._output_path) if self._output_path else "",
            }

    def reveal_in_folder(self, raw_path: str) -> Dict[str, Any]:
        p = Path(raw_path)
        if not p.exists():
            return {"ok": False}
        try:
            if sys.platform == "win32":
                subprocess.Popen(["explorer", f"/select,{os.path.normpath(str(p))}"])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-R", str(p)])
            else:
                subprocess.Popen(["xdg-open", str(p.parent)])
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def open_video(self, raw_path: str) -> Dict[str, Any]:
        p = Path(raw_path)
        if not p.exists():
            return {"ok": False}
        try:
            if sys.platform == "win32":
                os.startfile(str(p))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(p)])
            else:
                subprocess.Popen(["xdg-open", str(p)])
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def reset(self) -> Dict[str, Any]:
        with self._lock:
            self._cancel_event.set()
            self._selected_video = None
            self._analysis = None
            self._persons_payload = []
            self._output_path = None
            self._phase = "idle"
            self._done = 0
            self._total = 1
            self._message = ""
            self._error = ""
        return {"ok": True}


APP_HTML = """<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>BimbiSafe</title>
<style>
  :root {
    --bg: #0d1017;
    --surface: #161b26;
    --surface-2: #1d2433;
    --border: #2a3347;
    --text: #eef2f8;
    --muted: #93a0b8;
    --primary: #ff6b35;
    --primary-hover: #ff5719;
    --primary-soft: rgba(255, 107, 53, 0.14);
    --green: #22c55e;
    --green-soft: rgba(34, 197, 94, 0.13);
    --danger: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    user-select: none;
  }
  header {
    background: rgba(13, 16, 23, 0.94);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
    padding: 14px 24px;
    position: sticky;
    top: 0;
    z-index: 30;
  }
  .topbar {
    max-width: 1120px;
    margin: 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 11px;
  }
  .logo-badge {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: linear-gradient(135deg, #ff7e47 0%, #ff512f 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 14px rgba(255, 107, 53, 0.3);
  }
  .logo-badge svg {
    width: 20px;
    height: 20px;
    fill: none;
    stroke: #fff;
    stroke-width: 2.2;
    stroke-linecap: round;
    stroke-linejoin: round;
  }
  .brand-title {
    font-size: 18px;
    font-weight: 750;
    letter-spacing: -0.01em;
  }
  .brand-sub {
    font-size: 12px;
    color: var(--muted);
  }
  .steps {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12.5px;
    color: var(--muted);
  }
  .step-pill {
    padding: 5px 11px;
    border-radius: 999px;
    background: var(--surface);
    border: 1px solid var(--border);
    font-weight: 550;
  }
  .step-pill.active {
    background: var(--primary-soft);
    border-color: var(--primary);
    color: #fff;
  }
  .step-pill.done {
    border-color: rgba(34, 197, 94, 0.45);
    color: var(--green);
  }
  main {
    flex: 1;
    width: 100%;
    max-width: 1120px;
    margin: 0 auto;
    padding: 26px 24px 40px;
  }
  .screen { display: none; }
  .screen.active { display: block; }

  /* Screen 1: Setup */
  .setup-wrap {
    max-width: 680px;
    margin: 8px auto 0;
  }
  .dropzone {
    background: var(--surface);
    border: 2px dashed #384560;
    border-radius: 18px;
    padding: 36px 24px;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.15s ease, background 0.15s ease;
  }
  .dropzone:hover, .dropzone.dragover {
    border-color: var(--primary);
    background: rgba(255, 107, 53, 0.06);
  }
  .drop-icon {
    width: 54px;
    height: 54px;
    margin: 0 auto 12px;
    border-radius: 14px;
    background: var(--surface-2);
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--primary);
  }
  .dropzone h2 {
    margin: 0 0 6px;
    font-size: 18px;
    font-weight: 650;
  }
  .dropzone p {
    margin: 0 0 16px;
    font-size: 13.5px;
    color: var(--muted);
  }
  .video-selected {
    margin-top: 16px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 18px;
    display: none;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .video-selected.visible { display: flex; }
  .video-info strong {
    display: block;
    font-size: 15px;
    margin-bottom: 3px;
    word-break: break-all;
  }
  .video-info span {
    font-size: 12.5px;
    color: var(--muted);
  }
  .options-card {
    margin-top: 18px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px 20px;
  }
  .opt-row {
    margin-bottom: 16px;
  }
  .opt-row:last-child { margin-bottom: 0; }
  .opt-label {
    font-size: 13.5px;
    font-weight: 650;
    margin-bottom: 8px;
    display: block;
  }
  .seg-group {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }
  .seg-group.three {
    grid-template-columns: 1fr 1fr 1fr;
  }
  .seg-btn {
    text-align: left;
    background: var(--surface-2);
    border: 1.5px solid var(--border);
    border-radius: 12px;
    padding: 10px 13px;
    color: var(--text);
    cursor: pointer;
    transition: border-color 0.15s ease, background 0.15s ease;
  }
  .seg-btn:hover { border-color: #465372; }
  .seg-btn.selected {
    border-color: var(--primary);
    background: var(--primary-soft);
  }
  .seg-btn .t {
    font-size: 13.5px;
    font-weight: 650;
    display: block;
  }
  .seg-btn .d {
    font-size: 12px;
    color: var(--muted);
    margin-top: 2px;
    display: block;
  }
  .setup-actions {
    margin-top: 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .privacy-note {
    font-size: 12.5px;
    color: var(--muted);
    display: flex;
    align-items: center;
    gap: 6px;
  }

  /* Buttons */
  button {
    font-family: inherit;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text);
    border-radius: 11px;
    padding: 9px 15px;
    font-size: 13.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease, transform 0.08s ease;
  }
  button:hover:not(:disabled) {
    background: #273146;
    border-color: #3f4d6b;
  }
  button:active:not(:disabled) { transform: scale(0.98); }
  button:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  button.primary {
    background: var(--primary);
    border-color: var(--primary);
    color: #fff;
    padding: 11px 22px;
    font-size: 14px;
    font-weight: 650;
  }
  button.primary:hover:not(:disabled) {
    background: var(--primary-hover);
    border-color: var(--primary-hover);
  }
  button.danger {
    color: #fca5a5;
    border-color: rgba(239, 68, 68, 0.35);
  }

  /* Screen 2 & 4: Progress */
  .progress-card {
    max-width: 560px;
    margin: 56px auto 0;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 32px 28px;
    text-align: center;
  }
  .progress-card h2 {
    margin: 0 0 8px;
    font-size: 19px;
  }
  .progress-sub {
    color: var(--muted);
    font-size: 13.5px;
    margin-bottom: 22px;
  }
  .bar-bg {
    height: 12px;
    background: var(--surface-2);
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid var(--border);
  }
  .bar-fill {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #ff6b35 0%, #ff9248 100%);
    transition: width 0.2s ease;
  }
  .progress-stats {
    display: flex;
    justify-content: space-between;
    font-size: 12.5px;
    color: var(--muted);
    margin: 10px 0 22px;
  }

  /* Screen 3: Selection Grid */
  .toolbar {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 12px 16px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 14px;
  }
  .toolbar-left, .toolbar-right {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .slider-pill {
    display: flex;
    align-items: center;
    gap: 8px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 6px 12px;
    font-size: 13px;
  }
  .slider-pill input[type="range"] {
    width: 105px;
    accent-color: var(--primary);
  }
  .hint-bar {
    font-size: 13px;
    color: var(--muted);
    margin-bottom: 14px;
  }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(225px, 1fr));
    gap: 14px;
  }
  .card {
    background: var(--surface);
    border: 2px solid var(--border);
    border-radius: 14px;
    padding: 12px;
    cursor: pointer;
    transition: border-color 0.14s ease, transform 0.08s ease, background 0.14s ease;
  }
  .card:hover { transform: translateY(-1px); }
  .card.is-blur {
    border-color: var(--primary);
    background: linear-gradient(180deg, var(--primary-soft) 0%, var(--surface) 58%);
  }
  .card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 8px;
  }
  .pid { font-weight: 700; font-size: 14.5px; }
  .badge {
    font-size: 11px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .card.is-blur .badge {
    background: var(--primary);
    color: #fff;
  }
  .card.is-keep .badge {
    background: var(--green-soft);
    color: var(--green);
    border: 1px solid rgba(34, 197, 94, 0.35);
  }
  .thumbs {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 6px;
    margin-bottom: 9px;
  }
  .thumbs.single { grid-template-columns: 1fr; }
  .thumbs.double { grid-template-columns: 1fr 1fr; }
  .thumbs img {
    width: 100%;
    aspect-ratio: 1 / 1;
    object-fit: cover;
    border-radius: 8px;
    background: #0a0c10;
    display: block;
  }
  .meta {
    font-size: 12.5px;
    color: var(--muted);
    line-height: 1.45;
  }
  .empty-faces {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 36px 24px;
    text-align: center;
    color: var(--muted);
  }

  /* Screen 5: Done */
  .done-card {
    max-width: 580px;
    margin: 48px auto 0;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 34px 28px;
    text-align: center;
  }
  .done-icon {
    width: 56px;
    height: 56px;
    border-radius: 50%;
    background: var(--green-soft);
    color: var(--green);
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 auto 14px;
    font-size: 28px;
  }
  .out-path {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    font-size: 12.5px;
    color: var(--muted);
    word-break: break-all;
    margin: 14px 0 22px;
    user-select: text;
  }
  .done-actions {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 10px;
  }
  .error-banner {
    display: none;
    background: rgba(239, 68, 68, 0.13);
    border: 1px solid rgba(239, 68, 68, 0.4);
    color: #fecaca;
    padding: 11px 15px;
    border-radius: 12px;
    font-size: 13.5px;
    margin-bottom: 16px;
  }
  .error-banner.visible { display: block; }
</style>
</head>
<body>
<header>
  <div class="topbar">
    <div class="brand">
      <div class="logo-badge">
        <svg viewBox="0 0 24 24">
          <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
          <path d="M9 12l2 2 4-4"></path>
        </svg>
      </div>
      <div>
        <div class="brand-title">BimbiSafe</div>
        <div class="brand-sub">Protezione privacy volti in video e foto · 100% locale</div>
      </div>
    </div>
    <div class="steps">
      <span class="step-pill active" id="st1">1. File</span>
      <span class="step-pill" id="st2">2. Analisi</span>
      <span class="step-pill" id="st3">3. Volti</span>
      <span class="step-pill" id="st4">4. Esporta</span>
    </div>
  </div>
</header>

<main>
  <div class="error-banner" id="errorBanner"></div>

  <!-- SCHERMATA 1: SCELTA VIDEO -->
  <section class="screen active" id="screenSetup">
    <div class="setup-wrap">
      <div class="dropzone" id="dropzone">
        <div class="drop-icon">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <rect x="2" y="4" width="20" height="16" rx="3"></rect>
            <polygon points="10 9 15 12 10 15 10 9"></polygon>
          </svg>
        </div>
        <h2>Trascina qui un video o una foto, oppure clicca per scegliere</h2>
        <p>Supporta Video (MP4, MOV, AVI, MKV) e Foto (JPG, PNG, WebP) · 100% offline</p>
        <button type="button" id="btnBrowse">Sfoglia video o foto...</button>
      </div>

      <div class="video-selected" id="videoCard">
        <div class="video-info">
          <strong id="vidName">—</strong>
          <span id="vidMeta">—</span>
        </div>
        <button type="button" id="btnChangeVid">Cambia</button>
      </div>

      <div class="options-card">
        <div class="opt-row">
          <span class="opt-label">Tipo di ripresa</span>
          <div class="seg-group" id="sceneGroup">
            <div class="seg-btn selected" data-val="normal">
              <span class="t">Ripresa normale</span>
              <span class="d">Veloce, ideale per volti vicini o a media distanza</span>
            </div>
            <div class="seg-btn" data-val="action">
              <span class="t">Movimento rapido / Lontani</span>
              <span class="d">Più sensibile per bambini che corrono o cortili ampi</span>
            </div>
          </div>
        </div>

        <div class="opt-row">
          <span class="opt-label">Intensità della sfocatura ovale</span>
          <div class="seg-group three" id="blurGroup">
            <div class="seg-btn" data-val="soft">
              <span class="t">Morbida</span>
              <span class="d">Leggera e discreta</span>
            </div>
            <div class="seg-btn selected" data-val="standard">
              <span class="t">Standard</span>
              <span class="d">Consigliata</span>
            </div>
            <div class="seg-btn" data-val="strong">
              <span class="t">Molto coprente</span>
              <span class="d">Massima privacy</span>
            </div>
          </div>
        </div>
      </div>

      <div class="setup-actions">
        <div class="privacy-note">
          <span>🔒</span>
          <span>Nessun dato viene inviato online: tutto avviene sul tuo PC.</span>
        </div>
        <button type="button" class="primary" id="btnStartAnalysis" disabled>Analizza volti →</button>
      </div>
    </div>
  </section>

  <!-- SCHERMATA 2 & 4: PROGRESSO -->
  <section class="screen" id="screenProgress">
    <div class="progress-card">
      <h2 id="progTitle">Analisi in corso...</h2>
      <div class="progress-sub" id="progSub">Preparazione...</div>
      <div class="bar-bg"><div class="bar-fill" id="progBar"></div></div>
      <div class="progress-stats">
        <span id="progFrames">0%</span>
        <span id="progEta"></span>
      </div>
      <button type="button" class="danger" id="btnCancelTask">Annulla</button>
    </div>
  </section>

  <!-- SCHERMATA 3: SELEZIONE VOLTI -->
  <section class="screen" id="screenSelect">
    <div class="toolbar">
      <div class="toolbar-left">
        <button type="button" id="btnBackSetup">← Indietro</button>
        <strong id="selCounter" style="margin-left:6px; font-size:14px;"></strong>
      </div>
      <div class="toolbar-right">
        <label class="slider-pill" title="Seleziona automaticamente chi ha età stimata inferiore o uguale">
          <span>Età &le; <strong id="ageVal">16</strong></span>
          <input id="ageSlider" type="range" min="5" max="35" step="1" value="16" />
        </label>
        <button type="button" id="btnSelAll">Seleziona tutti</button>
        <button type="button" id="btnSelAuto">Auto (Bambini)</button>
        <button type="button" id="btnSelNone">Deseleziona tutti</button>
        <button type="button" class="primary" id="btnExport">Salva video oscurato...</button>
      </div>
    </div>

    <div class="hint-bar">
      Clicca su qualsiasi riquadro per scegliere chi <strong>Oscurare</strong> (arancione) e chi <strong>Mantenere visibile</strong> (verde).
      Se ci sono molti bambini e pochi adulti, premi <strong>Seleziona tutti</strong> e clicca solo sugli adulti.
    </div>

    <div id="facesContainer"></div>
  </section>

  <!-- SCHERMATA 5: COMPLETATO -->
  <section class="screen" id="screenDone">
    <div class="done-card">
      <div class="done-icon">✓</div>
      <h2 id="doneTitle" style="margin:0 0 6px;">File pronto!</h2>
      <div id="doneSub" style="color:var(--muted); font-size:14px;">I volti selezionati sono stati oscurati.</div>
      <div class="out-path" id="donePath"></div>
      <div class="done-actions">
        <button type="button" class="primary" id="btnReveal">Mostra nella cartella</button>
        <button type="button" id="btnPlay">Apri file</button>
        <button type="button" id="btnAnother">Elabora un altro file</button>
      </div>
    </div>
  </section>
</main>

<script>
let sceneMode = 'normal';
let blurPreset = 'standard';
let currentVideo = null;
let persons = [];
const blurState = new Map();
let pollTimer = null;
let lastOutputPath = '';

function showError(msg) {
  const el = document.getElementById('errorBanner');
  if (!msg) {
    el.classList.remove('visible');
    el.textContent = '';
  } else {
    el.textContent = msg;
    el.classList.add('visible');
  }
}

function setStep(stepNum) {
  const ids = ['st1', 'st2', 'st3', 'st4'];
  ids.forEach((id, idx) => {
    const el = document.getElementById(id);
    el.classList.remove('active', 'done');
    if (idx + 1 < stepNum) el.classList.add('done');
    else if (idx + 1 === stepNum) el.classList.add('active');
  });
}

function showScreen(screenId, stepNum) {
  document.querySelectorAll('.screen').forEach(s => s.classList.remove('active'));
  document.getElementById(screenId).classList.add('active');
  setStep(stepNum);
}

function setupSegmented(groupId, onChange) {
  const group = document.getElementById(groupId);
  group.querySelectorAll('.seg-btn').forEach(btn => {
    btn.onclick = () => {
      group.querySelectorAll('.seg-btn').forEach(b => b.classList.remove('selected'));
      btn.classList.add('selected');
      onChange(btn.dataset.val);
    };
  });
}

setupSegmented('sceneGroup', val => { sceneMode = val; });
setupSegmented('blurGroup', val => { blurPreset = val; });

function applySelectedVideo(video) {
  currentVideo = video;
  showError('');
  document.getElementById('vidName').textContent = video.name;
  if (video.is_image) {
    document.getElementById('vidMeta').textContent =
      `Foto · ${video.width}×${video.height} · ${video.size_mb}`;
    document.getElementById('btnExport').textContent = 'Salva foto oscurata...';
  } else {
    document.getElementById('vidMeta').textContent =
      `Video · ${video.width}×${video.height} · ${video.duration_str} · ${video.fps} fps · ${video.size_mb}`;
    document.getElementById('btnExport').textContent = 'Salva video oscurato...';
  }
  document.getElementById('videoCard').classList.add('visible');
  document.getElementById('btnStartAnalysis').disabled = false;
}

async function pickVideoDialog() {
  showError('');
  const res = await window.pywebview.api.pick_video();
  if (res && res.ok) {
    applySelectedVideo(res.video);
  } else if (res && res.error) {
    showError(res.error);
  }
}

document.getElementById('dropzone').onclick = pickVideoDialog;
document.getElementById('btnChangeVid').onclick = pickVideoDialog;

window.onNativeFileDropped = async () => {
  document.getElementById('dropzone').classList.remove('dragover');
  const res = await window.pywebview.api.consume_dropped_video();
  if (res && res.ok) {
    applySelectedVideo(res.video);
  } else if (res && res.error) {
    showError(res.error);
  }
};

document.addEventListener('dragenter', () => document.getElementById('dropzone').classList.add('dragover'));
document.addEventListener('dragleave', (e) => {
  if (!e.relatedTarget) document.getElementById('dropzone').classList.remove('dragover');
});

document.getElementById('btnStartAnalysis').onclick = async () => {
  showError('');
  const res = await window.pywebview.api.start_analysis(sceneMode, 16);
  if (!res || !res.ok) {
    showError((res && res.error) || 'Impossibile avviare l\\'analisi.');
    return;
  }
  document.getElementById('progTitle').textContent = 'Analisi dei volti in corso...';
  document.getElementById('progBar').style.width = '0%';
  document.getElementById('progFrames').textContent = '0%';
  document.getElementById('progEta').textContent = '';
  showScreen('screenProgress', 2);
  startPolling();
};

document.getElementById('btnCancelTask').onclick = async () => {
  await window.pywebview.api.cancel_task();
};

function startPolling() {
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    const st = await window.pywebview.api.get_status();
    if (!st) return;

    if (st.phase === 'analyzing' || st.phase === 'rendering') {
      document.getElementById('progSub').textContent = st.message || '';
      document.getElementById('progBar').style.width = `${st.percent}%`;
      document.getElementById('progFrames').textContent =
        `${st.percent}% (${st.done} / ${st.total} fotogrammi)`;
      document.getElementById('progEta').textContent = st.eta_str || '';
    } else if (st.phase === 'ready_to_select') {
      clearInterval(pollTimer);
      pollTimer = null;
      const data = await window.pywebview.api.get_analysis_results();
      persons = (data && data.persons) || [];
      blurState.clear();
      persons.forEach(p => blurState.set(p.id, Boolean(p.initial_blur)));
      document.getElementById('ageSlider').value = '16';
      document.getElementById('ageVal').textContent = '16';
      renderFacesGrid();
      showScreen('screenSelect', 3);
    } else if (st.phase === 'done') {
      clearInterval(pollTimer);
      pollTimer = null;
      lastOutputPath = st.output_path || '';
      const isImg = currentVideo && currentVideo.is_image;
      document.getElementById('doneTitle').textContent = isImg ? 'Foto pronta!' : 'Video pronto!';
      document.getElementById('doneSub').textContent = isImg
        ? 'I volti selezionati sono stati oscurati in alta qualità.'
        : 'I volti selezionati sono stati oscurati mantenendo l\\'audio originale.';
      document.getElementById('btnPlay').textContent = isImg ? 'Apri foto' : 'Riproduci video';
      document.getElementById('donePath').textContent = lastOutputPath;
      showScreen('screenDone', 4);
    } else if (st.phase === 'cancelled') {
      clearInterval(pollTimer);
      pollTimer = null;
      showScreen('screenSetup', 1);
    } else if (st.phase === 'error') {
      clearInterval(pollTimer);
      pollTimer = null;
      showError(st.error || 'Si è verificato un errore durante l\\'elaborazione.');
      showScreen('screenSetup', 1);
    }
  }, 250);
}

function renderFacesGrid() {
  const container = document.getElementById('facesContainer');
  let blurCount = 0;
  blurState.forEach(v => { if (v) blurCount++; });
  document.getElementById('selCounter').textContent =
    `${blurCount} da oscurare su ${persons.length} persone rilevate`;

  if (persons.length === 0) {
    container.innerHTML = `
      <div class="empty-faces">
        <h3 style="color:var(--text); margin:0 0 8px;">Nessun volto rilevato nel video</h3>
        <p style="margin:0;">Se i bambini sono lontani o corrono velocemente, torna indietro e scegli <strong>Movimento rapido / Lontani</strong>.</p>
      </div>
    `;
    return;
  }

  const grid = document.createElement('div');
  grid.className = 'grid';

  persons.forEach(item => {
    const isBlur = blurState.get(item.id);
    const card = document.createElement('div');
    card.className = 'card ' + (isBlur ? 'is-blur' : 'is-keep');
    card.onclick = () => {
      blurState.set(item.id, !blurState.get(item.id));
      renderFacesGrid();
    };

    const tClass = item.thumbs.length === 1 ? 'thumbs single' :
                   (item.thumbs.length === 2 ? 'thumbs double' : 'thumbs');
    const imgs = item.thumbs.map(src => `<img src="${src}" alt="ID ${item.id}" />`).join('');

    const presenceTxt = (currentVideo && currentVideo.is_image)
      ? 'Rilevato nella foto'
      : `Presente in ${item.frames} fotogrammi`;

    card.innerHTML = `
      <div class="card-head">
        <span class="pid">Persona #${item.id}</span>
        <span class="badge">${isBlur ? 'Oscurato' : 'Visibile'}</span>
      </div>
      <div class="${tClass}">${imgs}</div>
      <div class="meta">
        Fascia stimata: <strong>${item.top_bucket} anni</strong> (${item.top_prob}%)<br/>
        ${presenceTxt}
      </div>
    `;
    grid.appendChild(card);
  });

  container.innerHTML = '';
  container.appendChild(grid);
}

document.getElementById('ageSlider').addEventListener('input', (e) => {
  const maxAge = Number(e.target.value);
  document.getElementById('ageVal').textContent = String(maxAge);
  persons.forEach(p => blurState.set(p.id, p.est_age_num <= maxAge));
  renderFacesGrid();
});

document.getElementById('btnSelAll').onclick = () => {
  persons.forEach(p => blurState.set(p.id, true));
  renderFacesGrid();
};

document.getElementById('btnSelNone').onclick = () => {
  persons.forEach(p => blurState.set(p.id, false));
  renderFacesGrid();
};

document.getElementById('btnSelAuto').onclick = () => {
  persons.forEach(p => blurState.set(p.id, Boolean(p.initial_blur)));
  document.getElementById('ageSlider').value = '16';
  document.getElementById('ageVal').textContent = '16';
  renderFacesGrid();
};

document.getElementById('btnBackSetup').onclick = () => {
  showError('');
  showScreen('screenSetup', 1);
};

document.getElementById('btnExport').onclick = async () => {
  showError('');
  const ids = [];
  blurState.forEach((v, k) => { if (v) ids.push(k); });
  const res = await window.pywebview.api.pick_output_and_render(ids, blurPreset, sceneMode);
  if (!res || res.cancelled) return;
  if (!res.started) {
    showError(res.error || 'Impossibile avviare l\\'esportazione.');
    return;
  }
  document.getElementById('progTitle').textContent =
    (currentVideo && currentVideo.is_image) ? 'Salvataggio della foto oscurata...' : 'Creazione del video oscurato...';
  document.getElementById('progBar').style.width = '0%';
  document.getElementById('progFrames').textContent = '0%';
  document.getElementById('progEta').textContent = '';
  showScreen('screenProgress', 4);
  startPolling();
};

document.getElementById('btnReveal').onclick = () => {
  if (lastOutputPath) window.pywebview.api.reveal_in_folder(lastOutputPath);
};

document.getElementById('btnPlay').onclick = () => {
  if (lastOutputPath) window.pywebview.api.open_video(lastOutputPath);
};

document.getElementById('btnAnother').onclick = async () => {
  await window.pywebview.api.reset();
  currentVideo = null;
  document.getElementById('videoCard').classList.remove('visible');
  document.getElementById('btnStartAnalysis').disabled = true;
  showError('');
  showScreen('screenSetup', 1);
};
</script>
</body>
</html>
"""


def _attach_dnd(window: webview.Window, api: BimbiSafeAPI) -> None:
    def on_drop(e: Dict[str, Any]) -> None:
        files = e.get("dataTransfer", {}).get("files", [])
        if not files:
            return
        full_path = files[0].get("pywebviewFullPath")
        if full_path:
            api.set_dropped_path(full_path)
            try:
                window.evaluate_js("window.onNativeFileDropped && window.onNativeFileDropped()")
            except Exception:
                pass

    try:
        window.dom.document.events.dragover += DOMEventHandler(lambda _e: None, True, True)
        window.dom.document.events.drop += DOMEventHandler(on_drop, True, True)
    except Exception:
        pass


def main() -> None:
    api = BimbiSafeAPI()
    window = webview.create_window(
        title="BimbiSafe — Protezione Privacy Volti Bambini",
        html=APP_HTML,
        js_api=api,
        width=1080,
        height=760,
        min_size=(840, 600),
        background_color="#0d1017",
    )
    api.bind_window(window)
    window.events.loaded += lambda: _attach_dnd(window, api)
    webview.start(debug=False)


if __name__ == "__main__":
    main()
