"""Interfaccia web 100% locale (127.0.0.1) per confermare quali volti oscurare."""

from __future__ import annotations

import base64
import html
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np


def _encode_thumb_b64(crop: np.ndarray, max_side: int = 160) -> str:
    h, w = crop.shape[:2]
    scale = min(1.0, float(max_side) / max(h, w, 1))
    if scale < 1.0:
        crop = cv2.resize(crop, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _select_diverse_crops(samples: List[Any], count: int = 3) -> List[np.ndarray]:
    """Seleziona fino a `count` ritagli nitidi da momenti diversi del video."""
    if not samples:
        return []
    chosen = [samples[0]]
    if len(samples) == 1 or count <= 1:
        return [chosen[0].crop]

    frames = [s.frame_idx for s in samples]
    span = max(frames) - min(frames)
    min_gap = max(3, span // (count + 1))

    for s in samples[1:]:
        if len(chosen) >= count:
            break
        if all(abs(s.frame_idx - c.frame_idx) >= min_gap for c in chosen):
            chosen.append(s)

    # Se non bastano con min_gap, riempi con i prossimi più nitidi
    if len(chosen) < count:
        chosen_ids = {id(c) for c in chosen}
        for s in samples[1:]:
            if len(chosen) >= count:
                break
            if id(s) not in chosen_ids:
                chosen.append(s)
                chosen_ids.add(id(s))

    return [c.crop for c in chosen]


def _build_html(video_name: str, items_json: str, initial_max_age: float) -> str:
    safe_name = html.escape(video_name)
    return f"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Seleziona volti da oscurare — {safe_name}</title>
<style>
  :root {{
    --bg: #0f1117;
    --card: #181c26;
    --border: #2a3142;
    --text: #eef1f7;
    --muted: #94a0b8;
    --blur: #ff6b35;
    --blur-bg: rgba(255, 107, 53, 0.14);
    --keep: #22c55e;
    --keep-bg: rgba(34, 197, 94, 0.12);
    --accent: #3b82f6;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    padding-bottom: 48px;
  }}
  header {{
    position: sticky;
    top: 0;
    z-index: 20;
    background: rgba(15, 17, 23, 0.94);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    padding: 14px 20px;
  }}
  .header-inner {{
    max-width: 1200px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    gap: 12px 18px;
    align-items: center;
    justify-content: space-between;
  }}
  .title-block h1 {{
    margin: 0;
    font-size: 18px;
    font-weight: 650;
  }}
  .title-block .sub {{
    font-size: 13px;
    color: var(--muted);
    margin-top: 2px;
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }}
  .slider-box {{
    display: flex;
    align-items: center;
    gap: 8px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 6px 12px;
    font-size: 13px;
  }}
  .slider-box input[type="range"] {{
    width: 110px;
    accent-color: var(--blur);
  }}
  button {{
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--text);
    border-radius: 10px;
    padding: 8px 13px;
    font-size: 13px;
    font-weight: 550;
    cursor: pointer;
    transition: transform 0.08s ease, background 0.15s ease, border-color 0.15s ease;
  }}
  button:hover {{
    background: #222838;
    border-color: #3d4760;
  }}
  button:active {{
    transform: scale(0.98);
  }}
  button.primary {{
    background: var(--blur);
    border-color: var(--blur);
    color: #fff;
    font-weight: 650;
    padding: 9px 18px;
  }}
  button.primary:hover {{
    background: #ff5719;
    border-color: #ff5719;
  }}
  main {{
    max-width: 1200px;
    margin: 20px auto;
    padding: 0 20px;
  }}
  .tip {{
    font-size: 13px;
    color: var(--muted);
    margin-bottom: 16px;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
    gap: 14px;
  }}
  .card {{
    background: var(--card);
    border: 2px solid var(--border);
    border-radius: 14px;
    padding: 12px;
    cursor: pointer;
    user-select: none;
    transition: border-color 0.15s ease, background 0.15s ease, transform 0.08s ease;
  }}
  .card:hover {{
    transform: translateY(-1px);
  }}
  .card.is-blur {{
    border-color: var(--blur);
    background: linear-gradient(180deg, var(--blur-bg) 0%, var(--card) 55%);
  }}
  .card.is-keep {{
    border-color: #273244;
  }}
  .thumbs {{
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 6px;
    margin-bottom: 10px;
  }}
  .thumbs.single {{
    grid-template-columns: 1fr;
  }}
  .thumbs.double {{
    grid-template-columns: 1fr 1fr;
  }}
  .thumbs img {{
    width: 100%;
    aspect-ratio: 1 / 1;
    object-fit: cover;
    border-radius: 8px;
    background: #0b0d12;
    display: block;
  }}
  .card-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 6px;
  }}
  .pid {{
    font-weight: 700;
    font-size: 15px;
  }}
  .badge {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.04em;
    padding: 3px 8px;
    border-radius: 999px;
    text-transform: uppercase;
  }}
  .card.is-blur .badge {{
    background: var(--blur);
    color: #fff;
  }}
  .card.is-keep .badge {{
    background: var(--keep-bg);
    color: var(--keep);
    border: 1px solid rgba(34, 197, 94, 0.35);
  }}
  .meta {{
    font-size: 12.5px;
    color: var(--muted);
    line-height: 1.45;
  }}
  .done-screen {{
    max-width: 560px;
    margin: 90px auto;
    text-align: center;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 32px 24px;
  }}
  .done-screen h2 {{
    margin: 0 0 10px;
    color: var(--keep);
  }}
  .done-screen p {{
    margin: 0;
    color: var(--muted);
    line-height: 1.5;
  }}
</style>
</head>
<body>
<header id="header">
  <div class="header-inner">
    <div class="title-block">
      <h1>Seleziona volti da oscurare</h1>
      <div class="sub">{safe_name} · <strong id="counter"></strong></div>
    </div>
    <div class="controls">
      <label class="slider-box" title="Sposta per selezionare automaticamente chi ha età stimata minore o uguale">
        <span>Età &le; <strong id="ageVal">{initial_max_age:.0f}</strong></span>
        <input id="ageSlider" type="range" min="5" max="35" step="1" value="{initial_max_age:.0f}" />
      </label>
      <button type="button" id="btnAll">Seleziona tutti</button>
      <button type="button" id="btnAuto">Auto (FairFace)</button>
      <button type="button" id="btnNone">Deseleziona tutti</button>
      <button type="button" class="primary" id="btnConfirm">Conferma e genera video</button>
    </div>
  </div>
</header>

<main id="main">
  <div class="tip">
    Clicca su una persona per attivare o disattivare l'oscuramento.
    Suggerimento: se nel video ci sono tanti bambini e pochi adulti, usa <strong>Seleziona tutti</strong> e poi clicca sugli adulti per escluderli.
  </div>
  <div class="grid" id="grid"></div>
</main>

<script>
const ITEMS = {items_json};
const state = new Map();
ITEMS.forEach(item => state.set(item.id, Boolean(item.initial_blur)));

const grid = document.getElementById('grid');
const counter = document.getElementById('counter');
const ageSlider = document.getElementById('ageSlider');
const ageVal = document.getElementById('ageVal');

function updateCounter() {{
  let blurCount = 0;
  state.forEach(v => {{ if (v) blurCount++; }});
  counter.textContent = `${{blurCount}} da oscurare su ${{ITEMS.length}} rilevati`;
}}

function render() {{
  grid.innerHTML = '';
  ITEMS.forEach(item => {{
    const isBlur = state.get(item.id);
    const card = document.createElement('div');
    card.className = 'card ' + (isBlur ? 'is-blur' : 'is-keep');
    card.onclick = () => {{
      state.set(item.id, !state.get(item.id));
      render();
    }};

    const thumbClass = item.thumbs.length === 1 ? 'thumbs single' : (item.thumbs.length === 2 ? 'thumbs double' : 'thumbs');
    const imgsHtml = item.thumbs.map(src => `<img src="${{src}}" alt="ID ${{item.id}}" />`).join('');

    card.innerHTML = `
      <div class="card-top">
        <span class="pid">ID ${{item.id}}</span>
        <span class="badge">${{isBlur ? 'Oscurato' : 'Mantenuto'}}</span>
      </div>
      <div class="${{thumbClass}}">${{imgsHtml}}</div>
      <div class="meta">
        Fascia: <strong>${{item.top_bucket}}</strong> (${{item.top_prob}}%) · Età: <strong>${{item.est_age}}</strong><br/>
        Visibile in ${{item.frames}} frame
      </div>
    `;
    grid.appendChild(card);
  }});
  updateCounter();
}}

ageSlider.addEventListener('input', () => {{
  const maxAge = Number(ageSlider.value);
  ageVal.textContent = String(maxAge);
  ITEMS.forEach(item => {{
    state.set(item.id, item.est_age_num <= maxAge);
  }});
  render();
}});

document.getElementById('btnAll').onclick = () => {{
  ITEMS.forEach(item => state.set(item.id, true));
  render();
}};

document.getElementById('btnNone').onclick = () => {{
  ITEMS.forEach(item => state.set(item.id, false));
  render();
}};

document.getElementById('btnAuto').onclick = () => {{
  ITEMS.forEach(item => state.set(item.id, Boolean(item.initial_blur)));
  ageSlider.value = String({initial_max_age:.0f});
  ageVal.textContent = String({initial_max_age:.0f});
  render();
}};

document.getElementById('btnConfirm').onclick = async () => {{
  const btn = document.getElementById('btnConfirm');
  btn.disabled = true;
  btn.textContent = 'Invio...';
  const blurIds = [];
  state.forEach((v, k) => {{ if (v) blurIds.push(k); }});
  try {{
    await fetch('/confirm', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ blur_ids: blurIds }})
    }});
    document.getElementById('header').style.display = 'none';
    document.getElementById('main').innerHTML = `
      <div class="done-screen">
        <h2>Selezione confermata (${{blurIds.length}} volti da oscurare)</h2>
        <p>Puoi chiudere questa scheda. Lo script sta ora generando il video finale nel terminale.</p>
      </div>
    `;
  }} catch (err) {{
    btn.disabled = false;
    btn.textContent = 'Conferma e genera video';
    alert('Errore durante la conferma: ' + err);
  }}
}};

render();
</script>
</body>
</html>
"""


def run_interactive_selection(
    clusters: List[Any],
    video_name: str,
    initial_max_age: float = 16.0,
    open_browser: bool = True,
) -> Optional[Set[int]]:
    """
    Avvia una pagina web locale (127.0.0.1) con le miniature di tutte le persone rilevate
    e attende la conferma dell'utente. Restituisce l'insieme degli ID da oscurare.
    """
    if not clusters:
        return set()

    items: List[Dict[str, Any]] = []
    for cl in clusters:
        samples = cl.top_crop_samples(limit=15)
        crops = _select_diverse_crops(samples, count=3)
        thumbs = [_encode_thumb_b64(c) for c in crops]
        items.append(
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

    page_html = _build_html(video_name, json.dumps(items), initial_max_age).encode("utf-8")
    result_holder: Dict[str, Optional[Set[int]]] = {"blur_ids": None}
    done_event = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Silenzia log HTTP sul terminale

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_html)))
                self.end_headers()
                self.wfile.write(page_html)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            if self.path == "/confirm":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                result_holder["blur_ids"] = {int(x) for x in data.get("blur_ids", [])}
                resp = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                done_event.set()
            else:
                self.send_response(404)
                self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    print(f"\nApri la selezione locale nel browser: {url}")
    print("Seleziona i volti da oscurare e clicca 'Conferma e genera video' (Ctrl+C per annullare)...\n")
    if open_browser:
        webbrowser.open(url)

    try:
        while not done_event.is_set():
            done_event.wait(timeout=0.25)
    except KeyboardInterrupt:
        print("\nOperazione annullata dall'utente.")
        server.shutdown()
        server.server_close()
        return None

    server.shutdown()
    server.server_close()
    return result_holder["blur_ids"]
