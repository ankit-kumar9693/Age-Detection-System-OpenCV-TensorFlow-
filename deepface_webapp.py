import argparse
import asyncio
import base64
import os
import sys
import time
from dataclasses import dataclass
from string import Template
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse

import deepface_age as impl


# Reduce noisy TF logs if TensorFlow is used by DeepFace.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


@dataclass(frozen=True)
class Settings:
    detector_backend: str
    enforce_detection: bool
    age_offset: float
    warp_enabled: bool
    warp_pivot: float
    warp_steepness: float
    warp_low: float
    warp_high: float


def _decode_jpeg_b64(data_b64: str) -> Optional[np.ndarray]:
    try:
        raw = base64.b64decode(data_b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def _analyze_frame(deepface, frame_bgr: np.ndarray, settings: Settings) -> List[Dict[str, Any]]:
    raw = deepface.analyze(
        img_path=frame_bgr,
        actions=["age"],
        detector_backend=settings.detector_backend,
        enforce_detection=settings.enforce_detection,
    )
    results = impl._normalize_results(raw)
    faces = impl._extract_face_ages(results, frame_bgr.shape)

    out: List[Dict[str, Any]] = []
    for f in faces:
        age_adj = max(0.0, float(f.age) + float(settings.age_offset))
        age_final = (
            impl.warp_age_sigmoid(
                age_adj,
                pivot=float(settings.warp_pivot),
                steepness=float(settings.warp_steepness),
                low_strength=float(settings.warp_low),
                high_strength=float(settings.warp_high),
            )
            if settings.warp_enabled
            else age_adj
        )
        x1, y1, x2, y2 = f.box
        out.append({"box": [int(x1), int(y1), int(x2), int(y2)], "age": float(age_final)})

    return out


def _process_frame_sync(deepface, settings: Settings, jpeg_b64: str) -> Dict[str, Any]:
    frame = _decode_jpeg_b64(jpeg_b64)
    if frame is None:
        return {"type": "error", "message": "decode_failed"}

    try:
        faces = _analyze_frame(deepface, frame, settings)
        return {
            "type": "result",
            "faces": faces,
            "frame_w": int(frame.shape[1]),
            "frame_h": int(frame.shape[0]),
            "ts": time.time(),
        }
    except Exception as e:
        return {"type": "error", "message": str(e)[:250]}


def create_app(deepface, settings: Settings) -> FastAPI:
    app = FastAPI()

    index_html = Template(
        r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>DeepFace Age Web</title>
  <style>
    :root { color-scheme: dark; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; background: #0b0f17; color: #e6edf3; }
    .wrap { display: flex; gap: 16px; padding: 16px; height: 100vh; box-sizing: border-box; }
    .left { flex: 1; min-width: 300px; display: flex; flex-direction: column; gap: 10px; }
    .right { width: 360px; max-width: 40vw; background: #101826; border: 1px solid #22304a; border-radius: 12px; padding: 12px; overflow: auto; }
    .stage { position: relative; width: 100%; max-width: 960px; }
    video { width: 100%; border-radius: 12px; background: #000; display:block; }
    canvas { position: absolute; left: 0; top: 0; width: 100%; height: 100%; }
    .row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    button { background: #1f6feb; color: white; border: 0; border-radius: 10px; padding: 8px 12px; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .pill { font-size: 12px; padding: 6px 10px; border-radius: 999px; border: 1px solid #22304a; background: #0f172a; }
    .muted { color: #93a4b8; font-size: 12px; }
    .det { display: flex; justify-content: space-between; gap: 10px; padding: 8px 0; border-bottom: 1px solid #22304a; }
    .det:last-child { border-bottom: 0; }
    .k { color: #93a4b8; font-size: 12px; }
    .v { font-weight: 600; }
    code { color: #c9d1d9; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="left">
      <div class="row">
        <button id="btnStart">Start camera</button>
        <button id="btnStop" disabled>Stop</button>
        <span id="status" class="pill">Disconnected</span>
        <span class="pill">offset: $OFFSET</span>
        <span class="pill">warp: $WARP</span>
      </div>
      <div class="muted">Defaults: <code>--warp --warp-pivot $PIVOT --warp-steepness $STEEP --warp-low $LOW --warp-high $HIGH</code></div>
      <div class="stage">
        <video id="video" autoplay playsinline muted></video>
        <canvas id="overlay"></canvas>
      </div>
      <div class="muted">Tip: If CPU is high, reduce send resolution in code (sendWidth).</div>
    </div>
    <div class="right">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <div style="font-weight:700">Detections</div>
        <div class="muted" id="rps"></div>
      </div>
      <div id="list"></div>
    </div>
  </div>

<script>
(() => {
  const video = document.getElementById('video');
  const overlay = document.getElementById('overlay');
  const ctx = overlay.getContext('2d');
  const btnStart = document.getElementById('btnStart');
  const btnStop = document.getElementById('btnStop');
  const statusEl = document.getElementById('status');
  const listEl = document.getElementById('list');
  const rpsEl = document.getElementById('rps');

  let ws = null;
  let stream = null;
  let running = false;
  let lastSent = 0;
  let lastResultAt = 0;
  let results = [];

  // Capture settings
  const intervalMs = 700;
  const sendWidth = 480;
  const jpegQuality = 0.7;

  function setStatus(text) {
    statusEl.textContent = text;
  }

  function renderList(faces) {
    const items = faces.slice(0, 30);
    listEl.innerHTML = '';
    if (!items.length) {
      listEl.innerHTML = '<div class="muted" style="padding:8px 0">No faces.</div>';
      return;
    }
    for (const f of items) {
      const div = document.createElement('div');
      div.className = 'det';

      const left = document.createElement('div');
      left.innerHTML = `<div class="k">box</div><div class="v">${f.box.join(', ')}</div>`;

      const right = document.createElement('div');
      right.style.textAlign = 'right';
      right.innerHTML = `<div class="k">age</div><div class="v">${Math.round(f.age)}</div>`;

      div.appendChild(left);
      div.appendChild(right);
      listEl.appendChild(div);
    }
  }

  function drawLoop() {
    const vw = video.videoWidth || 0;
    const vh = video.videoHeight || 0;
    if (vw > 0 && vh > 0) {
      const rect = video.getBoundingClientRect();
      overlay.width = Math.floor(rect.width);
      overlay.height = Math.floor(rect.height);
      ctx.clearRect(0, 0, overlay.width, overlay.height);

      for (const f of results) {
        const [x1, y1, x2, y2] = f.box;
        const fw = f.frame_w || 1;
        const fh = f.frame_h || 1;
        const sx = overlay.width / fw;
        const sy = overlay.height / fh;

        const rx1 = x1 * sx;
        const ry1 = y1 * sy;
        const rw = (x2 - x1) * sx;
        const rh = (y2 - y1) * sy;

        ctx.strokeStyle = '#00ff84';
        ctx.lineWidth = 2;
        ctx.strokeRect(rx1, ry1, rw, rh);

        const label = `This person age is: ${Math.round(f.age)}`;
        ctx.font = '16px system-ui, -apple-system, Segoe UI, Roboto, Arial';
        const tw = ctx.measureText(label).width;
        const pad = 6;
        const tx = rx1;
        const ty = Math.max(0, ry1 - 22);

        ctx.fillStyle = '#00ff84';
        ctx.fillRect(tx, ty, tw + pad * 2, 22);
        ctx.fillStyle = '#03120b';
        ctx.fillText(label, tx + pad, ty + 16);
      }

      if (lastResultAt > 0) {
        const dt = performance.now() - lastResultAt;
        if (dt > 0) rpsEl.textContent = `${(1000 / dt).toFixed(1)} rps`;
      }
    }

    requestAnimationFrame(drawLoop);
  }

  async function start() {
    if (running) return;
    running = true;
    btnStart.disabled = true;
    btnStop.disabled = false;

    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      video.srcObject = stream;
    } catch (e) {
      setStatus('Camera denied');
      btnStart.disabled = false;
      btnStop.disabled = true;
      running = false;
      return;
    }

    const proto = (location.protocol === 'https:') ? 'wss' : 'ws';
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onopen = () => setStatus('Connected');
    ws.onclose = () => setStatus('Disconnected');
    ws.onerror = () => setStatus('Error');

    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'result') {
          lastResultAt = performance.now();
          results = (msg.faces || []).map(f => ({ ...f, frame_w: msg.frame_w, frame_h: msg.frame_h }));
          renderList(results);
        }
      } catch (e) {}
    };

    requestAnimationFrame(drawLoop);

    const tmp = document.createElement('canvas');
    const tctx = tmp.getContext('2d');

    const tick = async () => {
      if (!running) return;
      const now = performance.now();
      if (ws && ws.readyState === WebSocket.OPEN && now - lastSent >= intervalMs) {
        const vw = video.videoWidth || 0;
        const vh = video.videoHeight || 0;
        if (vw > 0 && vh > 0) {
          const scale = sendWidth / vw;
          const sw = Math.round(vw * scale);
          const sh = Math.round(vh * scale);
          tmp.width = sw;
          tmp.height = sh;
          tctx.drawImage(video, 0, 0, sw, sh);
          const dataUrl = tmp.toDataURL('image/jpeg', jpegQuality);
          const b64 = dataUrl.split(',')[1];
          ws.send(JSON.stringify({ type: 'frame', jpeg_b64: b64 }));
          lastSent = now;
        }
      }
      setTimeout(tick, 20);
    };

    tick();
  }

  function stop() {
    running = false;
    btnStart.disabled = false;
    btnStop.disabled = true;
    results = [];
    renderList([]);

    if (ws) {
      try { ws.close(); } catch (e) {}
      ws = null;
    }
    if (stream) {
      for (const t of stream.getTracks()) t.stop();
      stream = null;
    }
    setStatus('Disconnected');
  }

  btnStart.onclick = start;
  btnStop.onclick = stop;
})();
</script>
</body>
</html>"""
    ).safe_substitute(
        OFFSET=f"{settings.age_offset:+.2f}",
        WARP=("on" if settings.warp_enabled else "off"),
        PIVOT=str(settings.warp_pivot),
        STEEP=str(settings.warp_steepness),
        LOW=str(settings.warp_low),
        HIGH=str(settings.warp_high),
    )

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return index_html

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        busy = False
        try:
            while True:
                msg = await ws.receive_json()
                if msg.get("type") != "frame":
                    continue
                if busy:
                    continue
                jpeg_b64 = msg.get("jpeg_b64")
                if not isinstance(jpeg_b64, str) or not jpeg_b64:
                    continue

                busy = True
                result = await asyncio.to_thread(_process_frame_sync, deepface, settings, jpeg_b64)
                await ws.send_json(result)
                busy = False
        except Exception:
            return

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="FastAPI webapp for DeepFace age overlay")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--detector", default="opencv", help="DeepFace detector backend (default: opencv)")
    parser.add_argument("--enforce-detection", action="store_true", help="Fail if no face is detected")

    parser.add_argument("--calibrate-dir", default="ng", help="Calibration folder (default: ng). Set '' to disable")
    parser.add_argument("--calibrate-age", type=float, default=55.0, help="Calibration known age (default: 55)")
    parser.add_argument("--calibrate-max-images", type=int, default=20, help="Calibration max images (default: 20)")
    parser.add_argument("--age-offset", type=float, default=0.0, help="Manual additive offset (default: 0)")

    # Defaults: use your best CV warp params
    parser.add_argument("--no-warp", action="store_true", help="Disable sigmoid warp")
    parser.add_argument("--warp-pivot", type=float, default=55.0)
    parser.add_argument("--warp-steepness", type=float, default=0.22)
    parser.add_argument("--warp-low", type=float, default=0.55)
    parser.add_argument("--warp-high", type=float, default=0.05)

    args = parser.parse_args()

    DeepFace, deepface_err = impl._import_deepface()
    if DeepFace is None:
        print(
            "DeepFace is not installed (or failed to import).\n"
            "Install dependencies with:\n\n"
            "  pip install fastapi uvicorn deepface opencv-python\n\n"
            + f"Import error: {deepface_err}",
            file=sys.stderr,
        )
        return 2

    total_offset = float(args.age_offset)
    cal_dir = (args.calibrate_dir or "").strip()
    if cal_dir:
        auto_offset, used = impl.calibrate_age_offset(
            deepface=DeepFace,
            calibrate_dir=cal_dir,
            known_age=float(args.calibrate_age),
            max_images=int(args.calibrate_max_images),
            detector_backend=args.detector,
        )
        if used > 0:
            total_offset += float(auto_offset)
            print(
                f"Calibration applied using {used} image(s): auto_offset={auto_offset:+.2f} | total_offset={total_offset:+.2f}"
            )

    settings = Settings(
        detector_backend=str(args.detector),
        enforce_detection=bool(args.enforce_detection),
        age_offset=float(total_offset),
        warp_enabled=not bool(args.no_warp),
        warp_pivot=float(args.warp_pivot),
        warp_steepness=float(args.warp_steepness),
        warp_low=float(args.warp_low),
        warp_high=float(args.warp_high),
    )

    app = create_app(DeepFace, settings)

    try:
        import uvicorn
    except Exception as e:
        print(
            "uvicorn is required to run the server. Install with:\n\n"
            "  pip install uvicorn\n\n"
            + f"Import error: {e}",
            file=sys.stderr,
        )
        return 3

    print(f"Open: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=int(args.port), log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
