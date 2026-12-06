"""Polaroid Aura Kamerası (AuraCam) efekti — OpenCV + NumPy."""
from pathlib import Path
import cv2
import numpy as np

OUT_W, OUT_H = 1080, 1440  # 3:4 dikey çıktı

# GSR aralıklarına göre 5 duraklı (yakın -> uzak) RGB renk paletleri
_ANCHOR_X = np.array([0.0, 0.5, 1.0], dtype=np.float32)
_ANCHOR_RAMPS = np.array([
    # GSR = 0.0 (sakin: baskın mavi/indigo/mor, üstte leylak)
    [
        [65, 140, 255],   # baş çevresi: parlak mavi
        [40, 88, 240],    # kobalt mavi
        [58, 48, 200],    # indigo
        [102, 58, 195],   # mor
        [182, 148, 238],  # dış/üst: leylak
    ],
    # GSR = 0.5 (orta: sarı/turuncu -> yeşil -> mavi -> mor kemerler)
    [
        [255, 192, 48],   # baş çevresi: sıcak sarı-turuncu
        [88, 212, 108],   # yeşil
        [38, 162, 232],   # mavi
        [78, 76, 208],    # indigo-mor
        [182, 138, 232],  # dış/üst: leylak-mor
    ],
    # GSR = 1.0 (yoğun: baskın turuncu/kırmızı, kenarlarda sarı/mor)
    [
        [255, 58, 38],    # baş çevresi: yoğun kırmızı-turuncu
        [255, 102, 34],   # parlak turuncu-kırmızı
        [252, 168, 45],   # sıcak turuncu-sarı
        [218, 65, 118],   # kırmızı-magenta
        [138, 72, 188],   # dış/üst: mor
    ],
], dtype=np.float32) / 255.0


def ramp_colors(gsr: float) -> np.ndarray:
    """0-1 arası GSR değerine göre baştan dışa 5 duraklı RGB palet (5x3, 0-1)."""
    g = float(np.clip(gsr, 0.0, 1.0))
    ramp = np.empty((5, 3), dtype=np.float32)
    for stop in range(5):
        for ch in range(3):
            ramp[stop, ch] = np.interp(g, _ANCHOR_X, _ANCHOR_RAMPS[:, stop, ch])
    return ramp


def _crop_portrait(img: np.ndarray, mask: np.ndarray):
    """Kareyi ve maskeyi dikey 3:4 orana ortalayarak kırpar."""
    h, w = img.shape[:2]
    ys, xs = np.where(mask > 0.5)
    has_person = len(ys) > 100
    cw = int(round(h * 3 / 4))
    if cw < w:
        cx = int(xs.mean()) if has_person else w // 2
        x0 = int(np.clip(cx - cw // 2, 0, w - cw))
        return img[:, x0:x0 + cw], mask[:, x0:x0 + cw]
    ch = int(round(w * 4 / 3))
    if ch < h:
        y0 = int(np.clip((ys.min() - 0.22 * ch) if has_person else (h - ch) // 2, 0, h - ch))
        return img[y0:y0 + ch, :], mask[y0:y0 + ch, :]
    return img, mask


def _weight_head_shoulders(mask: np.ndarray) -> np.ndarray:
    """Baş ve omuz bölgesini ağırlıklandırarak kemer biçimli yayılım kaynağı üretir."""
    h, w = mask.shape
    ys, xs = np.where(mask > 0.5)
    if len(ys) < 100:
        return mask
    cut = ys.min() + int(0.88 * (xs.max() - xs.min()))
    y = np.arange(h, dtype=np.float32)
    wgt = 0.22 + 0.78 * np.clip(1.0 - (y - cut) / max(0.28 * h, 1.0), 0.0, 1.0)
    return mask * wgt[:, None]


def _head_distance_field(src_low: np.ndarray, gsr: float, rng: np.random.Generator) -> np.ndarray:
    """Düşük çözünürlükte baştan dışa 0-1 arası geniş kubbe/kemer uzaklık haritası."""
    sh, sw = src_low.shape
    spread = 0.82 + 0.68 * float(np.clip(gsr, 0.0, 1.0))
    k = int(0.08 * sw) | 1
    core = cv2.dilate(src_low, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    b1 = cv2.GaussianBlur(core, (0, 0), sigmaX=0.14 * sw * spread, sigmaY=0.12 * sh * spread)
    b2 = cv2.GaussianBlur(core, (0, 0), sigmaX=0.30 * sw * spread, sigmaY=0.25 * sh * spread)
    b3 = cv2.GaussianBlur(core, (0, 0), sigmaX=0.50 * sw * spread, sigmaY=0.42 * sh * spread)
    field_d = 0.35 * b1 + 0.38 * b2 + 0.27 * b3
    field_d = (field_d / max(float(field_d.max()), 1e-6)) ** 0.68
    nz = cv2.GaussianBlur(rng.random((sh, sw), dtype=np.float32), (0, 0), 0.13 * sw)
    nz = (nz - nz.mean()) / max(float(nz.std()), 1e-6)
    return np.clip(field_d + 0.035 * nz, 0.0, 1.0).astype(np.float32)


def _add_blooms(out: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Üst köşelerde ve göğüs bölgesinde beyaz-leylak ışık sızıntıları."""
    h, w = mask.shape
    ys, xs = np.where(mask > 0.5)
    if len(ys) > 100:
        top, cx, wid = float(ys.min()), float(xs.mean()), float(xs.max() - xs.min())
    else:
        top, cx, wid = 0.28 * h, 0.5 * w, 0.45 * w

    blobs = [
        (0.14 * w + rng.uniform(-0.04, 0.04) * w, 0.07 * h, 0.16 * w, 0.34),
        (0.86 * w + rng.uniform(-0.04, 0.04) * w, 0.08 * h, 0.15 * w, 0.30),
        (cx + rng.uniform(-0.04, 0.04) * w, min(top + 0.76 * wid, 0.88 * h), 0.11 * w, 0.52),
    ]
    sh, sw = h // 4, w // 4
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    layer = np.zeros((sh, sw), dtype=np.float32)
    for bx, by, bs, ba in blobs:
        layer += ba * np.exp(-(((xx * 4.0 - bx) ** 2 + (yy * 4.0 - by) ** 2) / (2.0 * bs * bs)))
    layer = cv2.resize(np.clip(layer, 0.0, 1.0), (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    lilac_white_bgr = np.array([0.98, 0.88, 0.95], dtype=np.float32)
    return 1.0 - (1.0 - out) * (1.0 - layer * lilac_white_bgr)


def render_polaroid_aura(
    frame_bgr: np.ndarray,
    person_mask: np.ndarray,
    gsr: float,
    seed: int | None = 42,
) -> np.ndarray:
    """BGR kamera karesi, 0-1 kişi maskesi ve 0-1 GSR değerinden 1080x1440 Polaroid aura çıktısı üretir."""
    gsr = float(np.clip(gsr, 0.0, 1.0))
    mask = np.clip(person_mask.astype(np.float32), 0.0, 1.0)
    if mask.shape[:2] != frame_bgr.shape[:2]:
        mask = cv2.resize(mask, (frame_bgr.shape[1], frame_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)

    frame_c, mask_c = _crop_portrait(frame_bgr, mask)
    interp = cv2.INTER_CUBIC if frame_c.shape[0] < OUT_H else cv2.INTER_AREA
    img = cv2.resize(frame_c, (OUT_W, OUT_H), interpolation=interp)
    pm_raw = cv2.resize(mask_c, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
    src = _weight_head_shoulders(pm_raw)

    rng = np.random.default_rng(seed)

    # 1) Düşük çözünürlükte kemer uzaklık haritası -> 5 duraklı renk alanı
    src_low = cv2.resize(src, (OUT_W // 4, OUT_H // 4), interpolation=cv2.INTER_AREA)
    dist = cv2.resize(_head_distance_field(src_low, gsr, rng), (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
    dist = np.clip(dist, 0.0, 1.0)

    cols_rgb = ramp_colors(gsr)[::-1]  # 0 (dış) -> 1 (baş çevresi)
    xp = np.array([0.0, 0.24, 0.48, 0.74, 1.0], dtype=np.float32)
    field_bgr = np.stack([np.interp(dist, xp, cols_rgb[:, c]) for c in range(3)], axis=-1)[..., ::-1].astype(np.float32)

    # 2) Kişiyi soldur, doğal ten rengini bastır, Soft-Light + multiply-benzeri karışımla auraya göm
    base = img.astype(np.float32) / 255.0
    lum = (base[..., 0] * 0.114 + base[..., 1] * 0.587 + base[..., 2] * 0.299)[..., None]
    base_faded = base * 0.42 + lum * 0.58
    base_faded = 0.14 + 0.68 * base_faded  # düşük kontrast, kalkık siyahlar

    sl = (1.0 - 2.0 * field_bgr) * (base_faded ** 2) + 2.0 * field_bgr * base_faded
    mul = np.clip(base_faded * field_bgr * 1.85, 0.0, 1.0)
    subj = np.clip(0.54 * sl + 0.46 * mul, 0.0, 1.0)
    subj = np.clip(0.12 * base_faded + 0.88 * subj, 0.0, 1.0)

    # 3) Arka planı tamamen renk alanıyla değiştir, saç/omuz kenarını yumuşakça erit
    pm = np.clip(cv2.GaussianBlur(pm_raw, (0, 0), 0.032 * OUT_W), 0.0, 1.0)[..., None]
    bg = field_bgr * 0.94 + 0.03
    out = subj * pm + bg * (1.0 - pm)
    out = out * 0.88 + field_bgr * 0.12
    out = 1.0 - (1.0 - out) * (1.0 - field_bgr * 0.14)

    # 4) Beyaz-leylak ışık sızıntıları + analog yumuşaklık + kalkık siyah + vinyet + film greni
    out = _add_blooms(out, pm_raw, rng)
    out = cv2.GaussianBlur(out, (0, 0), 1.0)
    out = out * 0.90 + 0.055

    yy, xx = np.ogrid[:OUT_H, :OUT_W]
    r2 = ((xx - OUT_W / 2.0) / (OUT_W / 2.0)) ** 2 + ((yy - OUT_H / 2.0) / (OUT_H / 2.0)) ** 2
    out *= (1.0 - 0.14 * np.clip(r2 - 0.45, 0.0, 1.2))[..., None]

    g_l = cv2.GaussianBlur(rng.normal(0, 1, (OUT_H, OUT_W)).astype(np.float32), (0, 0), 0.85) * 1.5
    g_c = cv2.GaussianBlur(rng.normal(0, 1, (OUT_H, OUT_W, 3)).astype(np.float32), (0, 0), 0.85) * 1.5
    lum2 = out[..., 0] * 0.114 + out[..., 1] * 0.587 + out[..., 2] * 0.299
    out += (g_l * 0.055 * (1.2 - 0.75 * lum2))[..., None] + g_c * 0.012

    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


def save_polaroid_aura(frame_bgr: np.ndarray, person_mask: np.ndarray, gsr: float, out_path: str | Path) -> Path:
    """Render sonucunu 3:4 JPEG olarak kaydeder."""
    out = render_polaroid_aura(frame_bgr, person_mask, gsr)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return p


def make_synthetic_portrait(w: int = 1280, h: int = 1080):
    """Test için gerçekçi oda arka planlı sentetik portre ve kişi maskesi üretir."""
    rng = np.random.default_rng(7)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Gerçekçi oda arka planı (duvar, raf/çizgiler) — efekt bunu tamamen örtmeli
    img[:, :] = (65, 72, 82)
    cv2.rectangle(img, (0, 0), (w // 3, h), (95, 105, 118), -1)
    cv2.rectangle(img, (int(w * 0.72), int(h * 0.15)), (int(w * 0.92), int(h * 0.55)), (45, 55, 145), -1)

    mask = np.zeros((h, w), dtype=np.float32)
    cx = w // 2
    # Omuz / gövde
    cv2.ellipse(img, (cx, int(h * 0.92)), (int(w * 0.20), int(h * 0.30)), 0, 0, 360, (55, 58, 65), -1)
    cv2.ellipse(mask, (cx, int(h * 0.92)), (int(w * 0.20), int(h * 0.30)), 0, 0, 360, 1.0, -1)
    # Boyun
    cv2.rectangle(img, (cx - int(w * 0.045), int(h * 0.52)), (cx + int(w * 0.045), int(h * 0.68)), (148, 175, 215), -1)
    cv2.rectangle(mask, (cx - int(w * 0.045), int(h * 0.52)), (cx + int(w * 0.045), int(h * 0.68)), 1.0, -1)
    # Kafa + saç
    cv2.ellipse(img, (cx, int(h * 0.38)), (int(w * 0.105), int(h * 0.165)), 0, 0, 360, (38, 32, 30), -1)
    cv2.ellipse(mask, (cx, int(h * 0.38)), (int(w * 0.105), int(h * 0.165)), 0, 0, 360, 1.0, -1)
    # Yüz
    cv2.ellipse(img, (cx, int(h * 0.41)), (int(w * 0.088), int(h * 0.138)), 0, 0, 360, (152, 180, 222), -1)
    # Yüz detayları (gözler, kaşlar, burun gölgesi, dudaklar)
    for dx in (-int(w * 0.032), int(w * 0.032)):
        cv2.ellipse(img, (cx + dx, int(h * 0.39)), (14, 7), 0, 0, 360, (42, 36, 35), -1)
        cv2.line(img, (cx + dx - 18, int(h * 0.36)), (cx + dx + 18, int(h * 0.36)), (35, 30, 28), 4)
    cv2.line(img, (cx, int(h * 0.40)), (cx, int(h * 0.45)), (120, 145, 185), 4)
    cv2.ellipse(img, (cx, int(h * 0.49)), (26, 9), 0, 0, 360, (110, 118, 175), -1)

    img = np.clip(img.astype(np.int16) + rng.integers(-4, 5, img.shape), 0, 255).astype(np.uint8)
    mask = cv2.GaussianBlur(mask, (0, 0), 4.0)
    return img, mask


if __name__ == "__main__":
    out_dir = Path("/Users/kaptan/.gemini/antigravity/brain/aaf27ea4-8946-425b-9e1a-cd39af3885b7/scratch")
    out_dir.mkdir(parents=True, exist_ok=True)
    portrait, person = make_synthetic_portrait()
    panels = []
    for val in (0.1, 0.5, 0.9):
        res = render_polaroid_aura(portrait, person, val)
        cv2.imwrite(str(out_dir / f"polaroid_gsr_{val}.jpg"), res, [cv2.IMWRITE_JPEG_QUALITY, 95])
        panels.append(cv2.resize(res, (360, 480), interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(out_dir / "compare_01_05_09.jpg"), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("Saved test outputs to", out_dir)
