"""Pure-Python QR phone-camera bridge for desktop Newcoins counter.

Lets a smartphone connect over local Wi-Fi by scanning a QR code and act as a
wireless camera while all CV / YOLO11-seg AI processing runs on the computer.

Provides two endpoints on the LAN IP:
  - HTTPS (port 17842): live rear-camera video streaming to the computer.
  - HTTP  (port 17843): instant native-camera photo upload without TLS warnings.
"""
from __future__ import annotations

import base64
import os
import secrets
import socket
import ssl
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2 as cv
import numpy as np

HTTPS_PORT = 17842
HTTP_PORT = 17843


def detect_lan_ip() -> str:
    """Detect the primary LAN IPv4 address without sending external traffic."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return "127.0.0.1"


def make_qr_data_url(text: str, module_px: int = 8) -> str:
    """Encode text into a crisp PNG data URL using OpenCV's built-in QRCodeEncoder."""
    enc = cv.QRCodeEncoder_create()
    mat = enc.encode(text)
    padded = cv.copyMakeBorder(mat, 3, 3, 3, 3, cv.BORDER_CONSTANT, value=255)
    size = padded.shape[0] * module_px
    img = cv.resize(padded, (size, size), interpolation=cv.INTER_NEAREST)
    ok, buf = cv.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


PHONE_CAM_HTML = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>Ньюкоины · Камера телефона</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:#0f172a;color:#f1f5f9;min-height:100vh;display:flex;flex-direction:column}
  header{padding:14px 18px;background:#1e293b;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #334155}
  header strong{font-size:17px}
  .pill{font-size:12px;font-weight:700;padding:4px 10px;border-radius:999px;background:#334155;color:#cbd5e1}
  .pill.ok{background:#065f46;color:#6ee7b7}
  .pill.err{background:#7f1d1d;color:#fecaca}
  main{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:16px;gap:14px}
  video,img.preview{width:100%;max-width:540px;max-height:58vh;border-radius:14px;background:#020617;object-fit:contain;border:1px solid #334155}
  .controls{width:100%;max-width:540px;display:flex;flex-direction:column;gap:10px}
  button,.btn{width:100%;padding:15px 18px;border:none;border-radius:12px;font-size:16px;font-weight:700;cursor:pointer;text-align:center;display:block}
  .primary{background:#fb673c;color:#1b1513}
  .secondary{background:#1e293b;color:#f1f5f9;border:1px solid #475569}
  .hint{margin:0;font-size:13px;color:#94a3b8;text-align:center;line-height:1.45}
  .hidden{display:none!important}
</style>
</head>
<body>
<header>
  <strong>Ньюкоины · Камера</strong>
  <span id="status" class="pill">Готово</span>
</header>
<main>
  <video id="v" class="hidden" playsinline autoplay muted></video>
  <img id="preview" class="preview hidden" alt="Последний снимок">
  <canvas id="c" class="hidden"></canvas>

  <div class="controls">
    <button id="btnLive" class="primary hidden">▶ Включить живую камеру</button>
    <button id="btnSnap" class="secondary hidden">📸 Отправить кадр сейчас</button>
    <label id="lblPhoto" class="btn primary">
      📷 Снять фото и отправить на комп
      <input id="fileIn" type="file" accept="image/*" capture="environment" hidden>
    </label>
    <p id="hint" class="hint">Кадры передаются напрямую на ваш компьютер по локальному Wi-Fi. Весь подсчёт и ИИ работают на компьютере.</p>
  </div>
</main>
<script>
const params = new URLSearchParams(location.search);
const token = params.get('t') || '';
const v = document.getElementById('v');
const c = document.getElementById('c');
const preview = document.getElementById('preview');
const statusEl = document.getElementById('status');
const btnLive = document.getElementById('btnLive');
const btnSnap = document.getElementById('btnSnap');
const lblPhoto = document.getElementById('lblPhoto');
const fileIn = document.getElementById('fileIn');
const hint = document.getElementById('hint');

let stream = null, timer = null, busy = false, sentCount = 0;

function setStatus(text, cls='') {
  statusEl.textContent = text;
  statusEl.className = 'pill ' + cls;
}

async function uploadBlob(blob) {
  if (!blob || busy) return;
  busy = true;
  try {
    const r = await fetch('/upload?t=' + encodeURIComponent(token), {
      method: 'POST',
      headers: {'Content-Type': 'image/jpeg'},
      body: blob
    });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    sentCount++;
    setStatus('Отправлено: ' + sentCount, 'ok');
  } catch (e) {
    setStatus('Ошибка связи', 'err');
  } finally {
    busy = false;
  }
}

async function sendVideoFrame() {
  if (!stream || !v.videoWidth || busy) return;
  const maxW = 1280;
  const scale = Math.min(1, maxW / v.videoWidth);
  c.width = Math.round(v.videoWidth * scale);
  c.height = Math.round(v.videoHeight * scale);
  c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
  const blob = await new Promise(res => c.toBlob(res, 'image/jpeg', 0.84));
  await uploadBlob(blob);
}

async function startLive() {
  if (stream) {
    clearInterval(timer); timer = null;
    stream.getTracks().forEach(t => t.stop());
    stream = null;
    v.classList.add('hidden');
    btnSnap.classList.add('hidden');
    btnLive.textContent = '▶ Включить живую камеру';
    setStatus('Пауза');
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false
    });
    v.srcObject = stream;
    await v.play();
    preview.classList.add('hidden');
    v.classList.remove('hidden');
    btnSnap.classList.remove('hidden');
    btnLive.textContent = '⏸ Остановить поток';
    setStatus('Стрим на комп', 'ok');
    await sendVideoFrame();
    timer = setInterval(sendVideoFrame, 380);
  } catch (e) {
    setStatus('Нет доступа к камере', 'err');
    hint.textContent = 'Не удалось открыть живую камеру (' + e.message + '). Используйте кнопку «Снять фото» ниже.';
  }
}

btnLive.onclick = startLive;
btnSnap.onclick = sendVideoFrame;

fileIn.onchange = async (e) => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  setStatus('Сжатие…');
  const bmp = await createImageBitmap(file);
  const maxSide = 1600;
  const scale = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
  c.width = Math.round(bmp.width * scale);
  c.height = Math.round(bmp.height * scale);
  c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
  const blob = await new Promise(res => c.toBlob(res, 'image/jpeg', 0.88));
  preview.src = URL.createObjectURL(blob);
  preview.classList.remove('hidden');
  await uploadBlob(blob);
  e.target.value = '';
};

// Если открыто по HTTPS — сразу показываем живую камеру
if (window.isSecureContext && navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
  btnLive.classList.remove('hidden');
  lblPhoto.className = 'btn secondary';
  startLive();
} else {
  hint.textContent = 'Режим быстрого фото (без сертификата): нажмите кнопку выше, снимите монеты — фото сразу появится на компьютере.';
}
</script>
</body>
</html>
"""


class RemoteCamBridge:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.token = secrets.token_urlsafe(12)
        self.ip = ""
        self.https_port = HTTPS_PORT
        self.http_port = HTTP_PORT
        self.https_server: ThreadingHTTPServer | None = None
        self.http_server: ThreadingHTTPServer | None = None
        self.started = False
        self.last_frame: bytes | None = None
        self.seq = 0
        self.last_ts = 0.0
        self._qr_https = ""
        self._qr_http = ""

    def _make_handler(self):
        bridge = self

        class CamHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _check_token(self) -> bool:
                qs = parse_qs(urlparse(self.path).query)
                t = (qs.get("t") or [""])[0]
                return secrets.compare_digest(t, bridge.token)

            def do_GET(self):
                parsed = urlparse(self.path)
                if parsed.path in ("/", "/cam"):
                    if not self._check_token():
                        self.send_error(403, "Invalid token")
                        return
                    data = PHONE_CAM_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_error(404)

            def do_POST(self):
                parsed = urlparse(self.path)
                if parsed.path != "/upload" or not self._check_token():
                    self.send_error(403)
                    return
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self.send_error(400)
                    return
                if not 100 < n <= 12_000_000:
                    self.send_error(413)
                    return
                body = self.rfile.read(n)
                with bridge._lock:
                    bridge.last_frame = body
                    bridge.seq += 1
                    bridge.last_ts = time.time()
                resp = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        return CamHandler

    def start(self) -> dict:
        with self._lock:
            if not self.started:
                self.ip = detect_lan_ip()
                handler = self._make_handler()

                # 1. HTTP server (instant native camera without TLS warnings)
                try:
                    self.http_server = ThreadingHTTPServer(("0.0.0.0", self.http_port), handler)
                    threading.Thread(target=self.http_server.serve_forever, daemon=True).start()
                except OSError:
                    self.http_server = None

                # 2. HTTPS server (live video stream via local_cert.py)
                try:
                    from local_cert import prepare

                    cert_dir = Path(tempfile.gettempdir()) / "newcoins_cam_tls" / self.ip
                    prepare(self.ip, cert_dir)
                    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                    ctx.load_cert_chain(str(cert_dir / "server.pem"), str(cert_dir / "server.key"))
                    srv = ThreadingHTTPServer(("0.0.0.0", self.https_port), handler)
                    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
                    self.https_server = srv
                    threading.Thread(target=srv.serve_forever, daemon=True).start()
                except Exception:
                    self.https_server = None

                https_url = f"https://{self.ip}:{self.https_port}/cam?t={self.token}" if self.https_server else ""
                http_url = f"http://{self.ip}:{self.http_port}/cam?t={self.token}" if self.http_server else ""
                self._qr_https = make_qr_data_url(https_url) if https_url else ""
                self._qr_http = make_qr_data_url(http_url) if http_url else ""
                self.started = True

            return {
                "ok": bool(self.https_server or self.http_server),
                "ip": self.ip,
                "https_url": f"https://{self.ip}:{self.https_port}/cam?t={self.token}" if self.https_server else "",
                "http_url": f"http://{self.ip}:{self.http_port}/cam?t={self.token}" if self.http_server else "",
                "qr_https": self._qr_https,
                "qr_http": self._qr_http,
                "seq": self.seq,
                "connected": self.seq > 0 and (time.time() - self.last_ts < 15.0),
            }

    def get_frame(self) -> tuple[bytes | None, int]:
        with self._lock:
            return self.last_frame, self.seq

    def stop(self) -> None:
        for srv in (self.https_server, self.http_server):
            if srv is not None:
                try:
                    srv.shutdown()
                    srv.server_close()
                except Exception:
                    pass
        self.https_server = None
        self.http_server = None
        self.started = False


BRIDGE = RemoteCamBridge()
