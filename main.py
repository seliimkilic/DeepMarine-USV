import cv2
import numpy as np
import random
import os
import time
from flask import Flask, Response, jsonify
# EKSİK OLAN VE HATAYA SEBEP OLAN IMPORT SATIRI:
from ultralytics import YOLO

app = Flask(__name__)

# Yapay Zeka Modelini Yüklüyoruz
print("YOLOv8 modeli yükleniyor...")
model = YOLO("yolov8n.pt") 

CAMERA_HEIGHT = 5.0  # Gemi kamera yüksekliği (metre)
ship_lat, ship_lon = 40.9120, 29.1300

# Telemetri ve sistem durumunu simüle etmek için global değişkenler
telemetry_data = {
    "lat": ship_lat,
    "lon": ship_lon,
    "yaw": 180.0,
    "speed": 12.4,
    "battery": 94,
    "ping": 42,
    "status": "OTONOM SEYIR",
    "targets_found": 0
}

def update_simulated_sensors():
    global ship_lat, ship_lon, telemetry_data
    # Rastgele küçük hareketler ve sensör dalgalanmaları
    telemetry_data["yaw"] = round(180.0 + random.uniform(-1.5, 1.5), 2)
    ship_lat += 0.00001
    ship_lon += 0.00001
    telemetry_data["lat"] = round(ship_lat, 5)
    telemetry_data["lon"] = round(ship_lon, 5)
    telemetry_data["speed"] = round(12.0 + random.uniform(-0.4, 0.4), 1)
    telemetry_data["battery"] = max(15, telemetry_data["battery"] - (0.01 if random.random() > 0.8 else 0))
    telemetry_data["ping"] = int(35 + random.uniform(-5, 15))

def detect_horizon(frame):
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, minLineLength=80, maxLineGap=10)
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if abs(y2 - y1) < 15:  
                    return int((y1 + y2) / 2)
    except Exception:
        pass
    return int(frame.shape[0] * 0.45)

def generate_frames():
    global telemetry_data
    possible_sources = ["deniz_test.mp4", "deniz_test.mp4.mp4"]
    video_source = None
    
    for src in possible_sources:
        if os.path.exists(src):
            video_source = src
            break
            
    if video_source:
        print(f"[DEEPMARINE] Video dosyasi algilandi: {video_source}")
        cap = cv2.VideoCapture(video_source)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0
        frame_delay = 1.0 / fps
        is_webcam = False
    else:
        print("[DEEPMARINE] Video bulunamadi! Otomatik olarak WEBCAM moduna geciliyor...")
        cap = cv2.VideoCapture(0)
        frame_delay = 0.03
        is_webcam = True

    consecutive_failures = 0

    while True:
        start_time = time.time()
        ret, frame = cap.read()
        
        if not ret:
            if not is_webcam:
                consecutive_failures += 1
                if consecutive_failures > 5:
                    print("[DEEPMARINE] Video bitti, basa sariliyor...")
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    consecutive_failures = 0
                continue
            else:
                time.sleep(0.1)
                continue
            
        consecutive_failures = 0
        frame_height, frame_width = frame.shape[:2]
        
        # Sensör verilerini simüle et/güncelle
        update_simulated_sensors()
        yaw = telemetry_data["yaw"]
        
        # 1. Ufuk Çizgisi Tespiti
        horizon_y = detect_horizon(frame)
        
        if not is_webcam:
            cv2.line(frame, (0, horizon_y), (frame_width, horizon_y), (255, 0, 0), 2)
            cv2.putText(frame, "UFUK CIZGISI (HORIZON)", (15, horizon_y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # 2. Yapay Zeka Tespiti
        results = model(frame, conf=0.25, verbose=False)
        
        active_targets = 0
        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                
                allowed_labels = ["boat", "ship", "person", "scissors", "cup", "bottle"] if is_webcam else ["boat", "ship", "person", "surfboard"]
                
                if label in allowed_labels:
                    active_targets += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    bottom_center_y = y2
                    
                    pixel_diff = abs(bottom_center_y - horizon_y)
                    pixel_distance_to_horizon = max(8, pixel_diff)
                    
                    distance = (CAMERA_HEIGHT * frame_height) / pixel_distance_to_horizon
                    
                    target_lat = ship_lat + (distance * 0.000009 * np.cos(np.radians(yaw)))
                    target_lon = ship_lon + (distance * 0.000009 * np.sin(np.radians(yaw)))
                    
                    # UI Çizimleri (HUD temalı yeşil kutular)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.circle(frame, (int((x1+x2)/2), bottom_center_y), 5, (0, 0, 255), -1)
                    
                    display_label = "GEMI" if label in ["boat", "ship", "surfboard"] else "INSAN"
                    
                    info_text = f"HEDEF: {display_label} | Mesafe: {distance:.1f}m"
                    gps_text = f"Koor: {target_lat:.5f}, {target_lon:.5f}"
                    cv2.putText(frame, info_text, (x1, y1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    cv2.putText(frame, gps_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        telemetry_data["targets_found"] = active_targets

        # Sol üst ana otonom telemetri
        if is_webcam:
            cv2.putText(frame, "MOD: YEDEK WEBCAM (VIDEO YOK)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        else:
            cv2.putText(frame, f"ANA IDA GPS: {telemetry_data['lat']:.5f}, {telemetry_data['lon']:.5f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        elapsed_time = time.time() - start_time
        sleep_time = max(0.001, frame_delay - elapsed_time)
        time.sleep(sleep_time)
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/telemetry')
def get_telemetry():
    return jsonify(telemetry_data)

# HTML şablonunu doğrudan bir değişken olarak tanımlayarak girinti sorunlarını kökten çözüyoruz:
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <title>DeepMarine - USV Yer Kontrol Istasyonu</title>
    <style>
        body {
            background-color: #0d0f12;
            color: #e2e8f0;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 10px;
            overflow-x: hidden;
        }
        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 2px solid #1e293b;
            padding-bottom: 10px;
            margin-bottom: 15px;
        }
        .header h1 {
            margin: 0;
            font-size: 22px;
            color: #38bdf8;
            letter-spacing: 1px;
            text-transform: uppercase;
        }
        .system-status {
            background-color: rgba(56, 189, 248, 0.1);
            border: 1px solid #38bdf8;
            padding: 5px 15px;
            border-radius: 4px;
            font-weight: bold;
            color: #38bdf8;
            font-size: 12px;
        }
        .main-container {
            display: flex;
            gap: 15px;
        }
        .video-section {
            flex: 3;
            background-color: #1e293b;
            padding: 10px;
            border-radius: 8px;
            border: 1px solid #334155;
            text-align: center;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }
        .video-section img {
            width: 100%;
            max-width: 800px;
            border-radius: 4px;
            border: 1px solid #0f172a;
        }
        .sidebar {
            flex: 1;
            display: flex;
            flex-direction: column;
            gap: 15px;
        }
        .panel {
            background-color: #1e293b;
            border: 1px solid #334155;
            border-radius: 8px;
            padding: 15px;
        }
        .panel-title {
            font-size: 14px;
            font-weight: bold;
            color: #94a3b8;
            border-bottom: 1px solid #334155;
            padding-bottom: 5px;
            margin-bottom: 12px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .telemetry-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
        }
        .telemetry-item {
            background-color: #0f172a;
            padding: 8px 12px;
            border-radius: 6px;
            border-left: 3px solid #38bdf8;
        }
        .telemetry-label {
            font-size: 10px;
            color: #64748b;
            text-transform: uppercase;
        }
        .telemetry-value {
            font-size: 15px;
            font-weight: bold;
            color: #f1f5f9;
            margin-top: 2px;
        }
        .log-console {
            background-color: #020617;
            border: 1px solid #1e293b;
            border-radius: 6px;
            font-family: 'Courier New', Courier, monospace;
            font-size: 11px;
            padding: 10px;
            height: 150px;
            overflow-y: auto;
            color: #4ade80;
        }
        .log-line {
            margin-bottom: 4px;
        }
        .footer {
            text-align: center;
            color: #475569;
            font-size: 11px;
            margin-top: 15px;
            padding-top: 10px;
            border-top: 1px solid #1e293b;
        }
    </style>
</head>
<body>

    <div class="header">
        <div>
            <h1>DeepMarine-USV // Yer Kontrol Istasyonu</h1>
            <span style="font-size: 11px; color: #64748b;">Gözetleme, Ufuk Stabilizasyonu ve Yapay Zeka Mesafe Analiz Yazılımı</span>
        </div>
        <div class="system-status" id="sys-status">SISTEM: AKTIF</div>
    </div>

    <div class="main-container">
        <div class="video-section">
            <img src="/video_feed" alt="Canli Yayin">
        </div>

        <div class="sidebar">
            <div class="panel">
                <div class="panel-title">TELEMETRI VERILERI</div>
                <div class="telemetry-grid">
                    <div class="telemetry-item">
                        <div class="telemetry-label">IDA ENLEM (LAT)</div>
                        <div class="telemetry-value" id="val-lat">0.00000</div>
                    </div>
                    <div class="telemetry-item">
                        <div class="telemetry-label">IDA BOYLAM (LON)</div>
                        <div class="telemetry-value" id="val-lon">0.00000</div>
                    </div>
                    <div class="telemetry-item" style="border-left-color: #f59e0b;">
                        <div class="telemetry-label">YÖNELIM (YAW)</div>
                        <div class="telemetry-value" id="val-yaw">0.0°</div>
                    </div>
                    <div class="telemetry-item" style="border-left-color: #10b981;">
                        <div class="telemetry-label">SÜRAT (SPEED)</div>
                        <div class="telemetry-value" id="val-speed">0.0 kts</div>
                    </div>
                    <div class="telemetry-item" style="border-left-color: #ec4899;">
                        <div class="telemetry-label">BATARYA</div>
                        <div class="telemetry-value" id="val-battery">100%</div>
                    </div>
                    <div class="telemetry-item" style="border-left-color: #a855f7;">
                        <div class="telemetry-label">GECIKME (PING)</div>
                        <div class="telemetry-value" id="val-ping">0 ms</div>
                    </div>
                </div>
            </div>

            <div class="panel">
                <div class="panel-title">HEDEF ANALIZI</div>
                <div style="display: flex; justify-content: space-between; align-items: center; background: #0f172a; padding: 10px; border-radius: 6px;">
                    <span style="font-size: 12px; color: #94a3b8;">Saptanan Aktif Hedef:</span>
                    <span id="val-targets" style="font-size: 18px; font-weight: bold; color: #4ade80;">0</span>
                </div>
            </div>

            <div class="panel">
                <div class="panel-title">SISTEM GÜNLÜKLERI (LOGS)</div>
                <div class="log-console" id="log-container">
                    <div class="log-line">[SYS] Otonom mod başlatıldı.</div>
                </div>
            </div>
        </div>
    </div>

    <div class="footer">
        DeepMarine PoC Core Module v1.2 // Kamuya Açık Eğitim ve AR-GE Portfolyosu
    </div>

    <script>
        function fetchTelemetry() {
            fetch('/api/telemetry')
                .then(response => response.json())
                .then(data => {
                    document.getElementById('val-lat').innerText = data.lat.toFixed(5);
                    document.getElementById('val-lon').innerText = data.lon.toFixed(5);
                    document.getElementById('val-yaw').innerText = data.yaw + '°';
                    document.getElementById('val-speed').innerText = data.speed + ' kts';
                    document.getElementById('val-battery').innerText = data.battery + '%';
                    document.getElementById('val-ping').innerText = data.ping + ' ms';
                    
                    const targetsVal = document.getElementById('val-targets');
                    targetsVal.innerText = data.targets_found;
                    if (data.targets_found > 0) {
                        targetsVal.style.color = '#ef4444';
                    } else {
                        targetsVal.style.color = '#4ade80';
                    }
                })
                .catch(error => console.error('Telemetri okunamadi:', error));
        }

        const logs = [
            "[SYS] Ufuk çizgisi kalibrasyonu güncellendi.",
            "[NAV] IMU verileri stabil.",
            "[AI] Nesne sınıfları analiz ediliyor...",
            "[SYS] Kamera akış hızı dengelendi.",
            "[NAV] Rota sapma toleransı limitler dahilinde."
        ];

        function addRandomLog() {
            const container = document.getElementById('log-container');
            const randomLog = logs[Math.floor(Math.random() * logs.length)];
            const timeStr = new Date().toLocaleTimeString();
            
            const newLine = document.createElement('div');
            newLine.className = 'log-line';
            newLine.innerText = `[${timeStr}] ${randomLog}`;
            
            container.appendChild(newLine);
            container.scrollTop = container.scrollHeight;

            if (container.children.length > 20) {
                container.removeChild(container.firstChild);
            }
        }

        setInterval(fetchTelemetry, 1000);
        setInterval(addRandomLog, 4000);
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return HTML_TEMPLATE

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)