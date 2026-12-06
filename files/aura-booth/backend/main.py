"""
Aura Booth - Backend (FastAPI)
- /ws/esp32  : ESP32'den gelen GSR verisi
- /ws/ui     : Arayüze anlık durum yayını + kontrol mesajları (sim, kalibrasyon)
- /video     : MJPEG canlı önizleme
- /capture   : Yüksek çözünürlüklü kare + aura efekti -> /captures
Çalıştırma:  python backend/main.py
"""
import asyncio
import json
import math
import os
import platform
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
CAP_DIR = ROOT / "captures"
FRONT_DIR = ROOT / "frontend"
CAP_DIR.mkdir(exist_ok=True)

# ---------------- Ayarlar ----------------
CALIB_SECONDS = 3.0      # baz değer kalibrasyon süresi
INVERT = False           # Devrene göre stres arttıkça ADC değeri DÜŞÜYORSA True yap
MIRROR = False           # Ayna (selfie) görünümü kapalı: normal görüntü
CAP_W, CAP_H = 1920, 1080
OUT_W, OUT_H = 1080, 1440   # 3:4 dikey çıktı
CROP_FOLLOW_PERSON = False  # True: kırpmayı kişiye göre ortala; False: kare merkezi (arayüzdeki 3:4 kılavuzla uyumlu)
STREAM_URL = "rtsp://127.0.0.1:8554/live/pocket3"
HOST, PORT = "0.0.0.0", 8000


# ---------------- 0-4095 7-Renkli Aura Spektrumu ----------------
SPEC_X = np.array([0.0, 1/7, 2/7, 3/7, 4/7, 5/7, 6/7, 1.0], dtype=np.float32)
SPEC_RGB = np.array([
    [255, 45, 55],    # 0/7 Kırmızı
    [255, 130, 30],   # 1/7 Turuncu
    [255, 220, 40],   # 2/7 Sarı
    [45, 215, 110],   # 3/7 Yeşil
    [30, 175, 255],   # 4/7 Turkuaz / Mavi
    [60, 65, 235],    # 5/7 İndigo / Derin Mavi
    [185, 55, 245],   # 6/7 Mor / Magenta
    [255, 45, 55],    # 7/7 Döngüsel kapanış (Kırmızı)
], dtype=np.float32) / 255.0


def spectrum_color(t: float) -> np.ndarray:
    """7 renkli spektrumda pürüzsüz RGB (0-1) enterpolasyonu."""
    u = float(t) % 1.0
    return np.array([np.interp(u, SPEC_X, SPEC_RGB[:, c]) for c in range(3)], dtype=np.float32)


def ramp_colors(n: float, micro: float = 0.0, roc: float = 0.0) -> np.ndarray:
    """Birincil, ikincil ve üçüncül 5 renkli spektrum katmanları (RGB 0-1)."""
    g = (float(n) + 0.04 * float(micro) + 0.03 * float(roc)) % 1.0
    return np.array([
        spectrum_color(g),                        # 0: birincil (merkez üst gövde/baş)
        spectrum_color(g + 0.14 + 0.06 * micro),  # 1: ikincil (sol bulut)
        spectrum_color(g - 0.16 + 0.06 * roc),    # 2: üçüncül (sağ bulut)
        spectrum_color(g + 0.28),                 # 3: dış köşe 1
        spectrum_color(g - 0.28),                 # 4: dış köşe 2
    ], dtype=np.float32)


def aura_colors(n: float):
    r = ramp_colors(n)
    return [r[0], r[1], r[2]]


def to_hex(c) -> str:
    r, g, b = (int(round(float(x) * 255)) for x in c)
    return f"#{r:02x}{g:02x}{b:02x}"


# ---------------- GSR durumu (hızlı ~100-250ms tepki + 2.5sn yerel pencere) ----------------
GSR_WINDOW_LEN = 62    # ~2.5 sn kayan pencere (25 Hz)
GSR_MIN_SPAN = 14.0    # minimum yerel aralık (ADC birimi)


class GSR:
    def __init__(self):
        self.lock = threading.Lock()
        self.sim = False
        self.sim_value = 0.5
        self.raw = 0
        self.filtered = 0.0
        self.prev_sig = None
        self.last_rx = 0.0
        self.person_baseline = None
        self.ema_base = None
        self.hue_offset = 0.0
        self.person_count = 0
        self.sig_window = deque(maxlen=GSR_WINDOW_LEN)
        self.micro = 0.0
        self.roc = 0.0
        self.calibrating = False
        self.calib_start = 0.0
        self.calib_buf = []
        self.norm = 0.5
        self.hist = deque(maxlen=20)
        self.params = {
            "sensitivity": 3.5,
            "hue_shift": 0.0,
            "intensity": 1.0,
            "spread": 1.0,
            "haze": 0.15,
            "grain": 0.30,
        }

    @property
    def connected(self):
        return (time.time() - self.last_rx) < 2.0

    def start_calibration(self):
        with self.lock:
            self.person_baseline = None
            self.ema_base = None
            self.prev_sig = None
            self.hue_offset = 0.0
            self.norm = 0.5
            self.hist.clear()
            self.sig_window.clear()
            self.micro = 0.0
            self.roc = 0.0
            self.calibrating = True
            self.calib_start = time.time()
            self.calib_buf = []
            print("[GSR] Yeni kişi kalibrasyonu başlatıldı")

    def _compute_target(self, sig: float) -> float:
        sens = float(self.params.get("sensitivity", 3.5))
        w_min = min(self.sig_window) if self.sig_window else sig
        w_max = max(self.sig_window) if self.sig_window else sig
        w_span = max(w_max - w_min, GSR_MIN_SPAN)
        win_pos = 0.5 if (w_max - w_min) < 1e-3 else (sig - w_min) / w_span
        anchor = self.ema_base if self.ema_base is not None else (self.person_baseline if self.person_baseline is not None else sig)
        d = ((sig - anchor) / max(w_span * 0.35, 16.0)) * sens
        if INVERT:
            d = -d
        base_pos = 0.5 + 0.5 * float(np.tanh(d))
        return float(np.clip(0.45 * win_pos + 0.55 * base_pos, 0.0, 1.0))

    def feed(self, raw, filt):
        with self.lock:
            now = time.time()
            self.raw, self.filtered, self.last_rx = raw, filt, now
            # Hızlı tepki için %80 raw + %20 filtered ağırlığı
            sig = 0.80 * float(raw) + 0.20 * float(filt)
            self.sig_window.append(sig)
            if self.ema_base is None:
                self.ema_base = sig
            else:
                self.ema_base += 0.03 * (sig - self.ema_base)

            gain = min(3.5, 0.8 + 0.30 * float(self.params.get("sensitivity", 3.5)))
            m_raw = float(np.tanh(((raw - filt) / 4.5) * gain))
            self.micro += 0.55 * (m_raw - self.micro)

            if self.prev_sig is not None:
                r_raw = float(np.tanh(((sig - self.prev_sig) / 4.0) * gain))
                self.roc += 0.50 * (r_raw - self.roc)
            self.prev_sig = sig

            if self.person_baseline is None and not self.calibrating:
                self.calibrating, self.calib_start, self.calib_buf = True, now, []
            if self.calibrating:
                self.calib_buf.append(sig)
                if now - self.calib_start >= CALIB_SECONDS and len(self.calib_buf) >= 10:
                    arr = np.array(self.calib_buf, dtype=np.float64)
                    self.person_baseline = float(np.median(arr))
                    self.ema_base = self.person_baseline
                    std = float(arr.std())
                    slope = float(arr[-1] - arr[0])
                    self.person_count += 1
                    self.hue_offset = float(
                        (self.person_baseline * 0.037 + std * 0.19 + abs(slope) * 0.43 + self.person_count * 0.29) % 1.0
                    )
                    self.calibrating = False
                    print(f"[GSR] Kalibrasyon tamamlandı: baseline={self.person_baseline:.1f}, hue_offset={self.hue_offset:.3f}")

            # Gelen her pakette anında hızlı renk tepkisi (~100-200ms)
            if not self.sim:
                target = self._compute_target(sig)
                self.norm = float(np.clip(self.norm + 0.58 * (target - self.norm), 0.0, 1.0))

    def tick(self):
        """25 Hz: simülasyon veya canlı yumuşatma."""
        with self.lock:
            if self.calibrating and not self.connected and (time.time() - self.calib_start) > CALIB_SECONDS + 1.5:
                self.calibrating = False
            if self.sim:
                target = self.sim_value
                self.norm = float(np.clip(self.norm + 0.55 * (target - self.norm), 0.0, 1.0))
            elif self.connected and self.sig_window:
                target = self._compute_target(self.sig_window[-1])
                self.norm = float(np.clip(self.norm + 0.55 * (target - self.norm), 0.0, 1.0))
            self.hist.append(self.norm)

    def snapshot(self):
        with self.lock:
            prog = 0.0
            if self.calibrating:
                prog = min(1.0, (time.time() - self.calib_start) / CALIB_SECONDS)
            color_pos = (self.norm + self.hue_offset + self.params["hue_shift"]) % 1.0
            micro_val = 0.0 if self.sim else self.micro
            roc_val = 0.0 if self.sim else self.roc
            cols = [to_hex(c) for c in aura_colors(color_pos)]
            return {
                "sim": self.sim, "connected": self.connected,
                "calibrating": self.calibrating, "calib_progress": prog,
                "calibrated": self.person_baseline is not None,
                "baseline": self.person_baseline, "hue_offset": round(self.hue_offset, 3),
                "micro": round(micro_val, 3), "roc": round(roc_val, 3), "raw": self.raw,
                "filtered": round(self.filtered, 2), "norm": round(self.norm, 4),
                "colors": cols, "ramp": [to_hex(c) for c in ramp_colors(color_pos, micro=micro_val, roc=roc_val)],
                "params": dict(self.params),
            }


gsr = GSR()


# ---------------- Kamera ----------------
def cv_backend():
    s = platform.system()
    return cv2.CAP_DSHOW if s == "Windows" else cv2.CAP_AVFOUNDATION if s == "Darwin" else cv2.CAP_ANY


class Camera:
    def __init__(self):
        self.cap = None
        self.index = None
        self.frame = None
        self.lock = threading.Lock()
        self.running = False
        self.thread = None

    def open(self, idx: int) -> bool:
        self.close()
        if idx == -1:
            self.cap, self.index, self.frame, self.running = None, -1, None, True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            return True
        cap = cv2.VideoCapture(idx, cv_backend())
        if not cap.isOpened():
            return False
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_H)
        self.cap, self.index, self.frame, self.running = cap, idx, None, True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return True

    def _loop(self):
        while self.running:
            if self.index == -1 and (self.cap is None or not self.cap.isOpened()):
                c = cv2.VideoCapture(STREAM_URL, cv2.CAP_FFMPEG)
                if c.isOpened():
                    c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    self.cap = c
                else:
                    c.release()
                    time.sleep(1.5)
                    continue
            cap = self.cap
            ok, f = cap.read()
            if not ok:
                if self.index == -1:
                    cap.release()
                    self.cap = None
                    time.sleep(1.0)
                else:
                    time.sleep(0.05)
                continue
            if MIRROR:
                f = cv2.flip(f, 1)
            with self.lock:
                self.frame = f

    def get(self):
        with self.lock:
            return self.frame

    def close(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()
        self.cap, self.index, self.frame, self.thread = None, None, None, None


cam = Camera()
_cam_cache = None


def probe_cameras(max_idx=6):
    global _cam_cache
    found = []
    for i in range(max_idx):
        if cam.cap is not None and cam.index == i:
            found.append(i)
            continue
        c = cv2.VideoCapture(i, cv_backend())
        if c.isOpened() and c.read()[0]:
            found.append(i)
        c.release()
    _cam_cache = found
    return found


# ---------------- Polaroid Aura Efekti (Maskesiz / Arka Plan Korumalı GSR Gradyan) ----------------
def crop_portrait(img: np.ndarray):
    """Kareyi dikey 3:4 orana kırpar (kişi/arka plan ayrıştırması olmadan)."""
    h, w = img.shape[:2]
    cw = int(round(h * 3 / 4))
    if cw < w:
        x0 = (w - cw) // 2
        return img[:, x0:x0 + cw]
    ch = int(round(w * 4 / 3))
    if ch < h:
        y0 = (h - ch) // 2
        return img[y0:y0 + ch, :]
    return img


# ---------------- Yüz Takibi (Face-Tracked Clean Core & Aura) ----------------
class FaceTracker:
    def __init__(self):
        self.lock = threading.Lock()
        self.cx = 0.50
        self.cy = 0.42
        self.rx = 0.24
        self.ry = 0.28
        self.last_t = time.monotonic()
        self.last_seen = 0.0
        xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.det = cv2.CascadeClassifier(xml)

    def update(self, img_bgr: np.ndarray):
        now = time.monotonic()
        with self.lock:
            dt = max(0.001, min(0.25, now - self.last_t))
            self.last_t = now
        h, w = img_bgr.shape[:2]
        sw = 240
        sh = max(1, int(h * sw / w))
        gray = cv2.cvtColor(cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        faces = self.det.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(28, 28))

        with self.lock:
            if len(faces) > 0:
                x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                tx = (x + 0.5 * fw) / sw
                ty = (y + 0.5 * fh) / sh
                trx = max(0.16, min(0.38, (fw / sw) * 0.95))
                try_ = max(0.18, min(0.42, (fh / sh) * 1.05))
                self.last_seen = now
                alpha = 1.0 - math.exp(-dt * 9.0)
            elif (now - self.last_seen) > 1.5:
                tx, ty, trx, try_ = 0.50, 0.42, 0.24, 0.28
                alpha = 1.0 - math.exp(-dt * 2.5)
            else:
                return (self.cx, self.cy, self.rx, self.ry)

            self.cx += alpha * (tx - self.cx)
            self.cy += alpha * (ty - self.cy)
            self.rx += alpha * (trx - self.rx)
            self.ry += alpha * (try_ - self.ry)
            return (self.cx, self.cy, self.rx, self.ry)


face_tracker = FaceTracker()


def _gauss_2d(xn, yn, cx, cy, rx, ry):
    return np.exp(-(((xn - cx) / max(rx, 1e-4)) ** 2 + ((yn - cy) / max(ry, 1e-4)) ** 2))


def _boost_sat(bgr: np.ndarray, sat_mul: float = 1.25) -> np.ndarray:
    """Renk bulutlarının doygunluğunu artırır (çamurlaşmayı önler)."""
    lum = (bgr[..., 0] * 0.114 + bgr[..., 1] * 0.587 + bgr[..., 2] * 0.299)[..., None]
    return np.clip(lum + (bgr - lum) * sat_mul, 0.0, 1.0)


def _multi_layer_field(h: int, w: int, gsr_eff: float, spread_mul: float, micro: float, roc: float, phase: float, haze: float, face_box=(0.50, 0.42, 0.24, 0.28)) -> np.ndarray:
    """Yüzü takip eden baskın birincil GSR aurası + 2 ikincil tamamlayıcı ışık bulutu (BGR 0-1)."""
    sh, sw = max(1, h // 4), max(1, w // 4)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    yn, xn = yy / sh, xx / sw
    fcx, fcy, _, _ = face_box

    c_primary = spectrum_color(gsr_eff)[::-1]
    c_sec1 = spectrum_color(gsr_eff + 0.17 + 0.06 * micro)[::-1]
    c_sec2 = spectrum_color(gsr_eff - 0.17 + 0.06 * roc)[::-1]
    if haze > 0.05:
        c_primary = c_primary * (1.0 - 0.15 * haze) + np.array([0.88, 0.92, 1.0], dtype=np.float32) * (0.15 * haze)

    breath = 1.0 + 0.06 * float(np.sin(phase * 1.4)) + 0.09 * abs(micro)
    sp = spread_mul * breath
    dx = 0.035 * float(np.sin(phase * 0.9)) + 0.045 * micro
    dy = 0.035 * float(np.cos(phase * 1.1)) + 0.045 * roc

    clouds = [
        (_gauss_2d(xn, yn, fcx + dx * 0.4, fcy + 0.02 + dy * 0.3, 0.78 * sp, 0.72 * sp), c_primary, 1.00),
        (_gauss_2d(xn, yn, max(0.05, fcx - 0.36) + dx, fcy + 0.06 - dy, 0.44 * sp, 0.50 * sp), c_sec1, 0.44),
        (_gauss_2d(xn, yn, min(0.95, fcx + 0.36) - dx, fcy + 0.08 + dy, 0.44 * sp, 0.50 * sp), c_sec2, 0.38),
    ]

    light = np.zeros((sh, sw, 3), dtype=np.float32)
    for g_map, col, amp in clouds:
        layer = np.clip(g_map[..., None] * col * amp, 0.0, 1.0)
        light = 1.0 - (1.0 - light) * (1.0 - layer)

    light = _boost_sat(light, 1.25)
    return cv2.resize(light, (w, h), interpolation=cv2.INTER_CUBIC)


def render_aura(img, norm, params, hue_offset=0.0, micro=0.0, roc=0.0, phase=0.0, face_box=None):
    """Maskesiz, yüzü takip eden temiz çekirdek + ışıklı çok-renkli GSR aura efekti."""
    h, w = img.shape[:2]
    rng = np.random.default_rng()
    if face_box is None:
        face_box = face_tracker.update(img)
    fcx, fcy, frx, fry = face_box

    hue_shift = float(params.get("hue_shift", 0.0))
    intensity = float(np.clip(params.get("intensity", 1.0) * (1.0 + 0.12 * abs(micro)), 0.0, 1.5))
    spread_mul = float(np.clip(params.get("spread", 1.0) * (1.0 + 0.06 * abs(roc)), 0.4, 2.0))
    haze = float(np.clip(params.get("haze", 0.15), 0.0, 1.0))
    grain = float(np.clip(params.get("grain", 0.30), 0.0, 1.0))

    gsr_eff = (float(norm) + float(hue_offset) + hue_shift) % 1.0
    light_bgr = _multi_layer_field(h, w, gsr_eff, spread_mul, micro, roc, phase, haze, face_box=face_box)

    base = img.astype(np.float32) / 255.0
    if haze > 0.02:
        bloom = cv2.GaussianBlur(base, (0, 0), max(0.8, 0.010 * w * haze))
        base = base * (1.0 - 0.18 * haze) + bloom * (0.18 * haze)

    # Yüz çekirdeğini temiz ve net tut, çevreye doğru yumuşakça aura ışığını artır
    yy, xx = np.mgrid[0:h // 4, 0:w // 4].astype(np.float32)
    yn, xn = yy / max(1, h // 4), xx / max(1, w // 4)
    d_face = ((xn - fcx) / (frx * 1.25 * spread_mul)) ** 2 + ((yn - fcy) / (fry * 1.35 * spread_mul)) ** 2
    rim_glow = cv2.resize((0.08 + 0.92 * (1.0 - np.exp(-d_face))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)[..., None]

    k = float(np.clip(intensity, 0.0, 1.5))
    sl = (1.0 - 2.0 * light_bgr) * (base ** 2) + 2.0 * light_bgr * base
    sl_w = rim_glow * float(np.clip(0.58 * k, 0.0, 0.88))
    out = base * (1.0 - sl_w) + sl * sl_w

    sc_amt = float(np.clip(0.78 * k, 0.0, 0.95))
    out = 1.0 - (1.0 - out) * (1.0 - light_bgr * rim_glow * sc_amt)
    add_amt = float(np.clip((0.16 + 0.12 * haze) * k, 0.0, 0.34))
    out = np.clip(out + light_bgr * rim_glow * add_amt, 0.0, 1.0)

    if grain > 0.01:
        g_l = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.75) * 1.3
        g_c = cv2.GaussianBlur(rng.normal(0, 1, (h, w, 3)).astype(np.float32), (0, 0), 0.75) * 1.3
        lum2 = out[..., 0] * 0.114 + out[..., 1] * 0.587 + out[..., 2] * 0.299
        out += (g_l * (0.055 * grain) * (1.15 - 0.70 * lum2))[..., None] + g_c * (0.012 * grain)

    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


def process_capture(frame, norm, params, hue_offset=0.0, micro=0.0, roc=0.0, phase=0.0, out_w=OUT_W, out_h=OUT_H):
    frame_c = crop_portrait(frame)
    interp = cv2.INTER_CUBIC if frame_c.shape[0] < out_h else cv2.INTER_AREA
    frame_r = cv2.resize(frame_c, (out_w, out_h), interpolation=interp)
    face_box = face_tracker.update(frame_r)
    return render_aura(frame_r, norm, params, hue_offset=hue_offset, micro=micro, roc=roc, phase=phase, face_box=face_box)


# ---------------- Uygulama ----------------
ui_clients: set = set()


async def broadcaster():
    while True:
        gsr.tick()
        msg = json.dumps(gsr.snapshot())
        for ws in list(ui_clients):
            try:
                await ws.send_text(msg)
            except Exception:
                ui_clients.discard(ws)
        await asyncio.sleep(0.04)


async def camera_watcher():
    """Aktif görüntü yoksa 3 sn'de bir kameraları tarar ve ilk çalışanı otomatik açar."""
    while True:
        await asyncio.sleep(3.0)
        if cam.get() is None and (cam.index is None or cam.index == -1):
            found = await asyncio.to_thread(probe_cameras)
            if found:
                print(f"[bilgi] Kamera bulundu ({found[0]}), otomatik bağlanılıyor...")
                await asyncio.to_thread(cam.open, found[0])


@asynccontextmanager
async def lifespan(app):
    found = await asyncio.to_thread(probe_cameras)
    if found:
        await asyncio.to_thread(cam.open, found[0])
        print(f"[bilgi] Kamera {found[0]} otomatik açıldı (bulunanlar: {found}).")
    else:
        print("[bilgi] Yerel kamera bulunamadı; otomatik tarama + Wi-Fi RTMP akışı bekleniyor.")
        await asyncio.to_thread(cam.open, -1)
    t_bcast = asyncio.create_task(broadcaster())
    t_watch = asyncio.create_task(camera_watcher())
    yield
    t_bcast.cancel()
    t_watch.cancel()
    cam.close()


app = FastAPI(title="Aura Booth", lifespan=lifespan)


@app.websocket("/ws/esp32")
async def esp_ws(ws: WebSocket):
    await ws.accept()
    print("[ESP32] bağlandı")
    try:
        while True:
            txt = await ws.receive_text()
            try:
                d = json.loads(txt)
                gsr.feed(int(d.get("raw", 0)), float(d.get("filtered", d.get("raw", 0))))
            except (ValueError, TypeError):
                continue
    except WebSocketDisconnect:
        print("[ESP32] bağlantı koptu")


@app.websocket("/ws/ui")
async def ui_ws(ws: WebSocket):
    await ws.accept()
    ui_clients.add(ws)
    try:
        while True:
            d = json.loads(await ws.receive_text())
            t = d.get("type")
            if t == "sim":
                gsr.sim_value = float(np.clip(d.get("value", 0.5), 0, 1))
            elif t == "mode":
                gsr.sim = bool(d.get("sim"))
            elif t in ("calibrate", "new_person"):
                gsr.start_calibration()
            elif t == "params":
                with gsr.lock:
                    for k, lo, hi in (
                        ("sensitivity", 1.0, 12.0),
                        ("hue_shift", -0.5, 0.5),
                        ("intensity", 0.0, 1.5),
                        ("spread", 0.5, 1.8),
                        ("haze", 0.0, 1.0),
                        ("grain", 0.0, 1.0),
                    ):
                        if k in d:
                            gsr.params[k] = float(np.clip(d[k], lo, hi))
    except (WebSocketDisconnect, ValueError):
        pass
    finally:
        ui_clients.discard(ws)


@app.get("/video")
async def video():
    async def gen():
        while True:
            f = cam.get()
            if f is None:
                await asyncio.sleep(0.1)
                continue
            with gsr.lock:
                norm = gsr.norm
                params = dict(gsr.params)
                hue_offset = gsr.hue_offset
                micro = 0.0 if gsr.sim else gsr.micro
                roc = 0.0 if gsr.sim else gsr.roc
            rendered = await asyncio.to_thread(
                process_capture, f, norm, params, hue_offset, micro, roc, time.time(), 540, 720
            )
            ok, buf = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            await asyncio.sleep(0.02)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/api/cameras")
def cameras(refresh: bool = False):
    found = probe_cameras() if (refresh or not _cam_cache) else _cam_cache
    items = [{"index": i, "label": f"Kamera {i}"} for i in found]
    items.append({"index": -1, "label": "Wi-Fi RTMP (Osmo Pocket 3)"})
    return {"cameras": items, "current": cam.index}


class CamSel(BaseModel):
    index: int


@app.post("/api/camera")
def select_camera(sel: CamSel):
    if not cam.open(sel.index):
        raise HTTPException(400, "Kamera açılamadı")
    return {"current": cam.index}


@app.post("/api/reset")
def reset_person():
    gsr.start_calibration()
    return {"ok": True}


@app.api_route("/capture", methods=["GET", "POST"])
def capture():
    frame = cam.get()
    if frame is None:
        raise HTTPException(503, "Kameradan görüntü alınamıyor")
    # Çekim anındaki tam aura durumunu dondur (canlı akış devam eder)
    t_snap = time.time()
    frame = frame.copy()
    with gsr.lock:
        norm = gsr.norm
        params = dict(gsr.params)
        hue_offset = gsr.hue_offset
        micro = 0.0 if gsr.sim else gsr.micro
        roc = 0.0 if gsr.sim else gsr.roc
    out = process_capture(frame, norm, params, hue_offset=hue_offset, micro=micro, roc=roc, phase=t_snap)
    name = f"aura_{datetime.now():%Y%m%d_%H%M%S}.jpg"
    cv2.imwrite(str(CAP_DIR / name), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {"name": name, "url": f"/captures/{name}", "norm": round(norm, 3)}


@app.get("/api/captures")
def list_captures(limit: int = 24):
    files = sorted(CAP_DIR.glob("aura_*.jpg"), reverse=True)[:limit]
    return {"files": [f"/captures/{f.name}" for f in files]}


app.mount("/captures", StaticFiles(directory=CAP_DIR), name="captures")
app.mount("/", StaticFiles(directory=FRONT_DIR, html=True), name="frontend")

if __name__ == "__main__":
    print(f"Arayüz: http://localhost:{PORT}   |   ESP32 hedefi: ws://<BU_BİLGİSAYARIN_IP'Sİ>:{PORT}/ws/esp32")
    uvicorn.run(app, host=HOST, port=PORT)
