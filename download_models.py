#!/usr/bin/env python3
"""Verifica la presenza dei modelli ONNX locali e li scarica automaticamente se mancanti."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
FAIRFACE_URL = (
    "https://huggingface.co/onnx-community/fairface_age_image_detection-ONNX/"
    "resolve/main/onnx/model_quantized.onnx"
)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Scaricamento: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "BimbiSafe-Builder/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)


def ensure_models(base_dir: Path) -> None:
    buffalo_dir = base_dir / "models" / "buffalo_l"
    det_path = buffalo_dir / "det_10g.onnx"
    rec_path = buffalo_dir / "w600k_r50.onnx"
    age_path = base_dir / "models" / "fairface_age" / "model_quantized.onnx"

    if not (det_path.exists() and rec_path.exists()):
        buffalo_dir.mkdir(parents=True, exist_ok=True)
        zip_path = base_dir / "models" / "buffalo_l.zip"
        _download(BUFFALO_URL, zip_path)
        print("Estrazione modelli volti (det_10g.onnx, w600k_r50.onnx)...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in ("det_10g.onnx", "w600k_r50.onnx"):
                zf.extract(member, path=buffalo_dir)
        zip_path.unlink(missing_ok=True)
    else:
        print("Modelli volti (SCRFD + ArcFace) già presenti.")

    if not age_path.exists():
        _download(FAIRFACE_URL, age_path)
    else:
        print("Modello età (FairFace ViT) già presente.")

    print("Tutti i modelli AI locali sono pronti.")


if __name__ == "__main__":
    ensure_models(Path(__file__).resolve().parent)
