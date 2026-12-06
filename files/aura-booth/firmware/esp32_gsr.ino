/*
 * Aura Booth - ESP32 GSR firmware
 * GPIO 34 (ADC1) -> 25 Hz örnekleme -> 10 örnekli hareketli ortalama -> WebSocket (JSON)
 *
 * Gerekli kütüphane (Library Manager): "WebSockets" by Markus Sattler (links2004)
 * Kart: ESP32 Dev Module
 */
#include <WiFi.h>
#include <WebSocketsClient.h>

// ---------- AYARLAR ----------
const char* WIFI_SSID = "Rawipht_2.4G_EXT";
const char* WIFI_PASS = "0833023551";
const char* WS_HOST   = "192.168.1.120";   // Backend'i çalıştıran bilgisayarın yerel IP'si
const uint16_t WS_PORT = 8000;
const char* WS_PATH   = "/ws/esp32";

const int GSR_PIN = 34;                   // ADC1 pini (Wi-Fi ile birlikte çalışır)
const uint32_t SAMPLE_INTERVAL_MS = 40;   // 25 Hz
const int WINDOW = 10;                    // hareketli ortalama penceresi
// -----------------------------

WebSocketsClient ws;
bool wsConnected = false;

int buf[WINDOW];
int bufIdx = 0, bufCount = 0;
long bufSum = 0;
uint32_t nextTick = 0;
uint32_t lastWifiTry = 0;

void onWsEvent(WStype_t type, uint8_t* payload, size_t length) {
  switch (type) {
    case WStype_CONNECTED:    wsConnected = true;  Serial.println("[WS] bağlandı"); break;
    case WStype_DISCONNECTED: wsConnected = false; Serial.println("[WS] koptu, yeniden denenecek"); break;
    default: break;
  }
}

void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("[WiFi] bağlanıyor");
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) { delay(300); Serial.print("."); }
  Serial.println(WiFi.status() == WL_CONNECTED ? " OK: " + WiFi.localIP().toString() : " başarısız");
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  analogSetPinAttenuation(GSR_PIN, ADC_11db);
  connectWifi();

  ws.begin(WS_HOST, WS_PORT, WS_PATH);
  ws.onEvent(onWsEvent);
  ws.setReconnectInterval(2000);          // otomatik yeniden bağlanma
  ws.enableHeartbeat(15000, 3000, 2);     // ölü bağlantıyı tespit et
  nextTick = millis();
}

void loop() {
  ws.loop();

  // Wi-Fi koparsa yeniden dene
  if (WiFi.status() != WL_CONNECTED && millis() - lastWifiTry > 5000) {
    lastWifiTry = millis();
    Serial.println("[WiFi] yeniden bağlanılıyor...");
    WiFi.disconnect();
    WiFi.begin(WIFI_SSID, WIFI_PASS);
  }

  uint32_t now = millis();
  if ((int32_t)(now - nextTick) < 0) return;
  nextTick += SAMPLE_INTERVAL_MS;         // sürüklenmesiz 25 Hz

  int raw = analogRead(GSR_PIN);

  // Hareketli ortalama
  if (bufCount == WINDOW) bufSum -= buf[bufIdx]; else bufCount++;
  buf[bufIdx] = raw;
  bufSum += raw;
  bufIdx = (bufIdx + 1) % WINDOW;
  float filtered = (float)bufSum / bufCount;

  if (wsConnected) {
    char msg[96];
    snprintf(msg, sizeof(msg), "{\"raw\":%d,\"filtered\":%.2f,\"timestamp\":%lu}", raw, filtered, (unsigned long)now);
    ws.sendTXT(msg);
  }
}
