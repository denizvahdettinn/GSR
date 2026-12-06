# Aura Booth – Wi-Fi GSR Tabanlı Dijital Aura Fotoğraf Kabini

```
aura-booth/
├── firmware/esp32_gsr.ino     # ESP32 (Arduino) firmware
├── backend/main.py            # FastAPI: WebSocket, kalibrasyon, kamera, aura işleme
├── frontend/index.html        # Tam ekran arayüz (backend tarafından servis edilir)
├── captures/                  # Çekilen fotoğraflar buraya kaydedilir
├── requirements.txt
└── README.md
```

## 1. Bilgisayar tarafı kurulum (macOS / Windows)

Python 3.10–3.12 önerilir (MediaPipe için).

**macOS**
```bash
cd aura-booth
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python backend/main.py
```

**Windows (PowerShell)**
```powershell
cd aura-booth
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python backend\main.py
```

Tarayıcıda **http://localhost:8000** adresini açın.

- macOS: İlk çalıştırmada Terminal/IDE için *Sistem Ayarları → Gizlilik ve Güvenlik → Kamera* iznini verin.
- Windows: Kamera erişimi için *Ayarlar → Gizlilik → Kamera* açık olmalı.

## 2. Donanımsız test (Simülasyon Modu)

Sol paneldeki **Simülasyon modu** kutusunu işaretleyin (veya `S` tuşu). Slider ya da `↑` / `↓` tuşlarıyla
0.0–1.0 arası değeri değiştirin; aura rengi ve yayılımı anında değişir. `Boşluk` veya **Fotoğraf Çek** ile
3 saniyelik geri sayımdan sonra çekim yapılır.

## 3. ESP32 kurulumu

1. Arduino IDE'ye ESP32 kart paketini kurun; Library Manager'dan **WebSockets (Markus Sattler)** kütüphanesini ekleyin.
2. Bağlantı: GSR sensörü sinyal → **GPIO 34**, VCC → **3.3V**, GND → **GND**.
3. Bilgisayarın yerel IP'sini öğrenin (macOS: `ipconfig getifaddr en0`, Windows: `ipconfig`).
4. `firmware/esp32_gsr.ino` içinde `WIFI_SSID`, `WIFI_PASS`, `WS_HOST` değerlerini düzenleyip karta yükleyin.
5. Backend çalışırken ESP32 `ws://<IP>:8000/ws/esp32` adresine bağlanır. Arayüzde durum **ESP32 bağlı** olur ve
   ilk 5 saniye otomatik **kalibrasyon** yapılır (parmak sensörde sabit dursun). Tekrar için **Kalibre Et**.
6. Windows güvenlik duvarı 8000 numaralı porta izin vermelidir (ilk çalıştırmada çıkan uyarıda "İzin ver").

## 4. Nasıl çalışır

- **Normalizasyon:** Baz değer = ilk 5 sn medyanı. Sapma `tanh` ile `0–1` aralığına sıkıştırılır; **0.5 = baz değer**,
  0'a yakın = sakin (mor/mavi), 1'e yakın = heyecan/stres (turuncu/kırmızı). Devreniz ters yönde çalışıyorsa
  (`stres arttıkça ADC düşüyor`) `backend/main.py` içinde `INVERT = True` yapın.
- **Çekim:** `/capture` kameradan yüksek çözünürlüklü kare alır (varsayılan 1920×1080), MediaPipe ile kişi maskesini
  çıkarır (yoksa merkez odaklı maske) ve kareyi **dikey 3:4**'e kırpar (çıktı 1080×1440). Ardından Polaroid aura
  kamerası tarzında **tüm kareyi kaplayan** bir renk alanı üretir: kişiye olan uzaklık haritası 5 renkli bir
  gradyanla boyanır, böylece baş ve omuz çevresinde kemer biçimli yumuşak bantlar oluşur. Kişi soldurulup düşük
  kontrastla aura rengine gömülür; üst köşe ve göğüse beyaz-leylak ışık sızıntıları, hafif bulanıklık ve film grenı eklenir.
  Renkler GSR'nin son ~2 sn ortalamasına göre belirlenir (sakin: mavi/mor → orta: sarı-yeşil-mavi → yoğun: turuncu/kırmızı).
- Arayüzdeki kesik çizgili 3:4 kılavuz, fotoğrafta görünecek alanı gösterir; kişiyi bu çerçevenin ortasına yerleştirin.
  Kırpmayı kişiye göre otomatik ortalamak için `main.py` içinde `CROP_FOLLOW_PERSON = True` yapın.
- Canlı önizlemedeki aura yaklaşık bir katmandır (maske yok); kayıtlı fotoğraf gerçek maskeyi kullanır.

## 5. Sık sorunlar

| Sorun | Çözüm |
|---|---|
| Kamera listesi boş | Kamera iznini kontrol edin; başka uygulama kamerayı kullanıyor olabilir. |
| Görüntü düşük çözünürlük | Kamera 1080p desteklemiyor olabilir; `CAP_W/CAP_H` değerlerini düşürün. |
| ESP32 bağlanmıyor | Aynı ağda mı? `WS_HOST` doğru mu? Güvenlik duvarı portu engelliyor mu? |
| MediaPipe kurulmuyor | Python 3.10–3.12 kullanın veya `requirements.txt`'ten satırı silin (fallback maske çalışır). |
| Çok hassas / hiç tepki yok | Kalibre Et'e basın; `scale` hesabı `GSR.feed` içindedir (`0.12 * baseline`). |
