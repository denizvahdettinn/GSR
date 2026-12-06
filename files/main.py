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
import platform
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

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
CALIB_SECONDS = 5.0      # baz değer kalibrasyon süresi
INVERT = False           # Devrene göre stres arttıkça ADC değeri DÜŞÜYORSA True yap
MIRROR = True            # Ayna (selfie) görünümü
CAP_W, CAP_H = 1920, 1080
OUT_W, OUT_H = 1080, 1440   # 3:4 dikey çıktı
CROP_FOLLOW_PERSON = False  # True: kırpmayı kişiye göre ortala; False: kare merkezi (arayüzdeki 3:4 kılavuzla uyumlu)
HOST, PORT = "0.0.0.0", 8000


# ---------------- Renk paleti ----------------
PAL_X = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
PAL = np.array([
    [75, 60, 230],    # 0.0 sakin: indigo/mor
    [50, 130, 255],   # 0.2 mavi
    [40, 210, 150],   # 0.4 turkuaz-yeşil
    [255, 220, 60],   # 0.6 sarı
    [255, 130, 40],   # 0.8 turuncu
    [255, 50, 100],   # 1.0 yoğun: kırmızı/magenta
], dtype=np.float32) / 255.0


def palette(t: float) -> np.ndarray:
    t = float(np.clip(t, 0, 1))
    return np.array([np.interp(t, PAL_X, PAL[:, c]) for c in range(3)], dtype=np.float32)


def aura_colors(n: float):
    """İç, orta, dış halo renkleri (RGB 0-1)."""
    return [palette(n), palette(n + 0.14), palette(n - 0.16)]


def ramp_colors(n: float):
    """Baştan (yakın) dışa (uzak) 5 renk. Sakin: mavi/mor, orta: sarı-yeşil-mavi, yoğun: turuncu/kırmızı."""
    k = 0.5 + 0.5 * (1 - float(n))
    cols = np.array([palette(n + o * k) for o in (0.12, 0.0, -0.15, -0.30, -0.45)], dtype=np.float32)
    cols[-1] = cols[-1] * 0.75 + np.array([0.78, 0.72, 1.0], np.float32) * 0.25  # uzakta leylak sis
    return cols


def to_hex(c) -> str:
    r, g, b = (int(round(float(x) * 255)) for x in c)
    return f"#{r:02x}{g:02x}{b:02x}"


def spread_of(n: float) -> float:
    return 0.6 + 0.8 * float(n)


# ---------------- GSR durumu ----------------
class GSR:
    def __init__(self):
        self.lock = threading.Lock()
        self.sim = False
        self.sim_value = 0.5
        self.raw = 0
        self.filtered = 0.0
        self.last_rx = 0.0
        self.baseline = None
        self.scale = 1.0
        self.calibrating = False
        self.calib_start = 0.0
        self.calib_buf = []
        self.norm = 0.5
        self.hist = deque(maxlen=40)  # ~2 sn (20 Hz)

    @property
    def connected(self):
        return (time.time() - self.last_rx) < 2.0

    def start_calibration(self):
        with self.lock:
            self.calibrating = True
            self.calib_start = time.time()
            self.calib_buf = []

    def feed(self, raw, filt):
        with self.lock:
            now = time.time()
            self.raw, self.filtered, self.last_rx = raw, filt, now
            if self.baseline is None and not self.calibrating:
                self.calibrating, self.calib_start, self.calib_buf = True, now, []
            if self.calibrating:
                self.calib_buf.append(filt)
                if now - self.calib_start >= CALIB_SECONDS and len(self.calib_buf) >= 10:
                    arr = np.array(self.calib_buf, dtype=np.float64)
                    self.baseline = float(np.median(arr))
                    self.scale = max(0.12 * self.baseline, 4.0 * float(arr.std()), 30.0)
                    self.calibrating = False

    def tick(self):
        """20 Hz: hedef değeri hesapla ve yumuşat."""
        with self.lock:
            if self.sim:
                target = self.sim_value
            elif self.baseline is not None and self.connected:
                d = (self.filtered - self.baseline) / self.scale
                if INVERT:
                    d = -d
                target = 0.5 + 0.5 * float(np.tanh(d))   # 0.5 = baz değer
            else:
                target = self.norm
            self.norm += 0.12 * (target - self.norm)
            self.hist.append(self.norm)

    def avg_norm(self):
        with self.lock:
            return float(np.mean(self.hist)) if self.hist else self.norm

    def snapshot(self):
        with self.lock:
            prog = 0.0
            if self.calibrating:
                prog = min(1.0, (time.time() - self.calib_start) / CALIB_SECONDS)
            cols = [to_hex(c) for c in aura_colors(self.norm)]
            return {
                "sim": self.sim, "connected": self.connected,
                "calibrating": self.calibrating, "calib_progress": prog,
                "calibrated": self.baseline is not None,
                "baseline": self.baseline, "raw": self.raw,
                "filtered": round(self.filtered, 2), "norm": round(self.norm, 4),
                "colors": cols, "spread": spread_of(self.norm),
                "ramp": [to_hex(c) for c in ramp_colors(self.norm)],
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
        cap = self.cap
        while self.running:
            ok, f = cap.read()
            if not ok:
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


# ---------------- Aura efekti ----------------
_seg, _seg_tried, _seg_lock = None, False, threading.Lock()


def get_segmenter():
    global _seg, _seg_tried
    if not _seg_tried:
        _seg_tried = True
        try:
            import mediapipe as mp
            _seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)
        except Exception as e:  # noqa
            print(f"[uyarı] MediaPipe yüklenemedi, merkez odaklı maske kullanılacak: {e}")
    return _seg


def fallback_mask(h, w):
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, (w // 2, int(h * 0.40)), (int(h * 0.17), int(h * 0.22)), 0, 0, 360, 1, -1)
    cv2.ellipse(m, (w // 2, h), (int(w * 0.27), int(h * 0.30)), 0, 0, 360, 1, -1)
    return cv2.GaussianBlur(m, (0, 0), h * 0.01)


def person_masks(img):
    """(tam kişi maskesi, baş-omuz ağırlıklı halo kaynağı, segmentasyon kullanıldı mı)"""
    h, w = img.shape[:2]
    seg = get_segmenter()
    if seg is not None:
        sw = 640
        small = cv2.resize(img, (sw, int(h * sw / w)), interpolation=cv2.INTER_AREA)
        with _seg_lock:
            res = seg.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        if res.segmentation_mask is not None:
            m = np.clip((res.segmentation_mask - 0.35) / 0.3, 0, 1).astype(np.float32)
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            ys, xs = np.where(m > 0.5)
            if len(ys) > 500:
                cut = ys.min() + int(0.9 * (xs.max() - xs.min()))   # baş + omuz hattı
                y = np.arange(h, dtype=np.float32)
                wgt = 0.25 + 0.75 * np.clip(1 - (y - cut) / (0.25 * h), 0, 1)
                return m, m * wgt[:, None], True
    fm = fallback_mask(h, w)
    return fm, fm, False


def crop_portrait(img, *masks):
    """Kareyi dikey 3:4'e kırp (varsayılan: kare merkezi; CROP_FOLLOW_PERSON=True ise kişiyi ortala)."""
    h, w = img.shape[:2]
    ys, xs = np.where(masks[0] > 0.5)
    has = len(ys) > 500
    cw = int(h * 3 / 4)
    if cw < w:
        cx = int(xs.mean()) if (has and CROP_FOLLOW_PERSON) else w // 2
        x0 = int(np.clip(cx - cw // 2, 0, w - cw))
        sl = (slice(None), slice(x0, x0 + cw))
    else:
        ch = int(w * 4 / 3)
        y0 = int(np.clip((ys.min() - 0.2 * ch) if has else (h - ch) / 2, 0, max(h - ch, 0)))
        sl = (slice(y0, y0 + ch), slice(None))
    return tuple(a[sl] for a in (img,) + masks)


def aura_field(ms, norm, rng):
    """0-1 arası 'baştan uzaklık' alanı: 1 = kişinin hemen çevresi, 0 = karenin uzak kenarları."""
    sh, sw = ms.shape
    sp = spread_of(norm)
    k = int(0.04 * sw) | 1
    core = cv2.dilate(ms, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    d1 = cv2.GaussianBlur(core, (0, 0), sigmaX=0.10 * sw * sp, sigmaY=0.12 * sh * sp)
    d2 = cv2.GaussianBlur(core, (0, 0), sigmaX=0.28 * sw * sp, sigmaY=0.30 * sh * sp)
    D = 0.6 * d1 + 0.4 * d2
    D = (D / max(D.max(), 1e-6)) ** 0.85
    nz = cv2.GaussianBlur(rng.random((sh, sw)).astype(np.float32), (0, 0), 0.12 * sw)
    nz = (nz - nz.mean()) / max(nz.std(), 1e-6)
    return np.clip(D + 0.05 * nz, 0, 1).astype(np.float32)


def add_blooms(out, person, rng):
    """Üst köşelerde ve göğüste yumuşak beyaz-leylak ışık sızıntıları (Polaroid aura kamerası etkisi)."""
    h, w = person.shape
    ys, xs = np.where(person > 0.5)
    if len(ys) > 500:
        top, cx, wid = ys.min(), xs.mean(), xs.max() - xs.min()
    else:
        top, cx, wid = 0.25 * h, w / 2, 0.5 * w
    blobs = [(rng.uniform(.1, .9) * w, rng.uniform(0, .15) * h, rng.uniform(.10, .18) * w, rng.uniform(.25, .45))
             for _ in range(int(rng.integers(2, 4)))]
    blobs.append((cx + rng.uniform(-.1, .1) * w, min(top + 0.75 * wid, 0.9 * h), 0.09 * w, rng.uniform(.45, .75)))
    sw, sh = w // 4, h // 4
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    layer = np.zeros((sh, sw), np.float32)
    for x, y, s, a in blobs:
        layer += a * np.exp(-(((xx * 4 - x) ** 2 + (yy * 4 - y) ** 2) / (2 * s * s)))
    layer = cv2.resize(np.clip(layer, 0, 1), (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    col = np.array([1.0, 0.88, 0.92], np.float32)  # BGR: açık leylak-beyaz
    return 1 - (1 - out) * (1 - np.clip(layer, 0, 1) * col)


def render_aura(img, person, src, norm):
    """Tüm kareyi kaplayan, baştan dışa doğru yumuşak kemer bantlı aura (Polaroid aura kamerası stili)."""
    h, w = img.shape[:2]
    rng = np.random.default_rng()

    # 1) Baştan uzaklığa göre renk alanı (gradient map) -> kişinin silüetini izleyen kemer bantlar
    ms = cv2.resize(src, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    D = np.clip(cv2.resize(aura_field(ms, norm, rng), (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)
    cols = ramp_colors(norm)[::-1]                       # uzak -> yakın
    xp = np.array([0, .24, .48, .72, 1.0])
    field = np.stack([np.interp(D, xp, cols[:, c]) for c in range(3)], -1).astype(np.float32)[..., ::-1]  # BGR

    # 2) Kişiyi soldur, kontrastı düşür, aura rengine göm
    base = img.astype(np.float32) / 255
    lum = base[..., 0] * .114 + base[..., 1] * .587 + base[..., 2] * .299
    base = base * 0.65 + lum[..., None] * 0.35
    base = 0.08 + 0.78 * base
    pm = (np.clip(cv2.GaussianBlur(person, (0, 0), 0.012 * w), 0, 1) ** 1.2)[..., None]
    sl = (1 - 2 * field) * base ** 2 + 2 * field * base            # soft-light
    tint = 0.55 * sl + 0.45 * np.clip(base * field * 1.9, 0, 1)    # multiply-benzeri renk yedirme
    subj = np.clip(base * 0.25 + tint * 0.75 + field * 0.10, 0, 1)
    bl = cv2.GaussianBlur(lum, (0, 0), 0.05 * w)
    bg = field * (0.82 + 0.3 * bl[..., None])                      # arka plan: renk + hafif ışık dokusu
    out = subj * pm + bg * (1 - pm)
    out = out * 0.9 + field * 0.1

    # 3) Işık sızıntıları, analog yumuşaklık, film tonu, gren
    out = add_blooms(out, person, rng)
    out = cv2.GaussianBlur(out, (0, 0), 0.9)
    out = out * 0.93 + 0.04
    yy, xx = np.ogrid[:h, :w]
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    out *= (1 - 0.12 * np.clip(r2 - 0.4, 0, 1))[..., None]
    g = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.8) * 1.6
    cg = cv2.GaussianBlur(rng.normal(0, 1, (h, w, 3)).astype(np.float32), (0, 0), 0.8) * 1.6
    lum2 = out[..., 0] * .114 + out[..., 1] * .587 + out[..., 2] * .299
    out += (g * 0.06 * (1.2 - 0.8 * lum2))[..., None] + cg * 0.012
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def process_capture(frame, norm):
    person, src, used = person_masks(frame)
    frame, person, src = crop_portrait(frame, person, src)
    interp = cv2.INTER_CUBIC if frame.shape[0] < OUT_H else cv2.INTER_AREA
    frame = cv2.resize(frame, (OUT_W, OUT_H), interpolation=interp)
    person = cv2.resize(person, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
    src = cv2.resize(src, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
    return render_aura(frame, person, src, norm), used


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
        await asyncio.sleep(0.05)


@asynccontextmanager
async def lifespan(app):
    ok = await asyncio.to_thread(cam.open, 0)
    if not ok:
        print("[uyarı] Kamera 0 açılamadı; arayüzden başka kamera seçin / izinleri kontrol edin.")
    task = asyncio.create_task(broadcaster())
    yield
    task.cancel()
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
            elif t == "calibrate":
                gsr.start_calibration()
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
            h, w = f.shape[:2]
            if w > 960:
                f = cv2.resize(f, (960, int(h * 960 / w)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            await asyncio.sleep(1 / 25)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/api/cameras")
def cameras(refresh: bool = False):
    found = probe_cameras() if (refresh or _cam_cache is None) else _cam_cache
    return {"cameras": [{"index": i, "label": f"Kamera {i}"} for i in found], "current": cam.index}


class CamSel(BaseModel):
    index: int


@app.post("/api/camera")
def select_camera(sel: CamSel):
    if not cam.open(sel.index):
        raise HTTPException(400, "Kamera açılamadı")
    return {"current": cam.index}


@app.api_route("/capture", methods=["GET", "POST"])
def capture():
    frame = cam.get()
    if frame is None:
        raise HTTPException(503, "Kameradan görüntü alınamıyor")
    frame = frame.copy()
    norm = gsr.avg_norm()
    out, used_seg = process_capture(frame, norm)
    name = f"aura_{datetime.now():%Y%m%d_%H%M%S}.jpg"
    cv2.imwrite(str(CAP_DIR / name), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {"name": name, "url": f"/captures/{name}", "norm": round(norm, 3), "segmentation": used_seg}


@app.get("/api/captures")
def list_captures(limit: int = 24):
    files = sorted(CAP_DIR.glob("aura_*.jpg"), reverse=True)[:limit]
    return {"files": [f"/captures/{f.name}" for f in files]}


app.mount("/captures", StaticFiles(directory=CAP_DIR), name="captures")
app.mount("/", StaticFiles(directory=FRONT_DIR, html=True), name="frontend")

if __name__ == "__main__":
    print(f"Arayüz: http://localhost:{PORT}   |   ESP32 hedefi: ws://<BU_BİLGİSAYARIN_IP'Sİ>:{PORT}/ws/esp32")
    uvicorn.run(app, host=HOST, port=PORT)
