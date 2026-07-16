# DeepMarine USV: Otonom Seyrüsefer ve Yapay Zeka Tabanlı Hedef Mesafe Analiz Paneli (PoC)

DeepMarine USV, İnsansız Deniz Araçları (İDA) için geliştirilmiş, gerçek zamanlı termal/optik video akışları üzerinden ufuk çizgisi tespiti ve tek kameralı (monocular) yapay zeka tabanlı mesafe tahmini gerçekleştiren bir **Yer Kontrol İstasyonu (GCS)** prototipidir.

Sistem, YOLOv8 nesne tespit algoritmasını dinamik ufuk çizgisi (horizon) stabilizasyonu ve geometrik izdüşüm formülleriyle birleştirerek hedeflerin (gemi, bot, insan vb.) İDA'ya olan mesafelerini ve anlık tahmini GPS koordinatlarını hesaplar.

---

## 🚀 Temel Özellikler

* **Gerçek Zamanlı Nesne Tespiti:** YOLOv8 modeli ile termal/optik deniz görüntülerinde hedef tespiti ve sınıflandırması.
* **Dinamik Ufuk Stabilizasyonu (Horizon Detection):** Canny Edge ve Hough Lines dönüşümleri kullanılarak her karede anlık ufuk çizgisi konum tespiti.
* **Tek Kameralı Mesafe Tahmini (Monocular Distance Estimation):** Kamera lens açısı, odak uzaklığı ve nesnenin ufuk çizgisine olan piksel uzaklığı kullanılarak anlık mesafe hesaplama.
* **Sensör Füzyon & GPS Simülasyonu:** İDA'nın Yönelim (Yaw), Enlem (Lat) ve Boylam (Lon) verileri kullanılarak saptanan hedeflerin coğrafi koordinatlarının anlık trigonometrik hesabı.
* **Askeri HUD Arayüzü (Yer Kontrol İstasyonu):** Flask mimarisi üzerine kurulu, dinamik telemetri verileri içeren modern, koyu tema kontrol paneli.

---

## 📐 Mesafe Hesaplama Matematiği

Tek kameralı sistemlerde derinlik bilgisini elde etmek için kameranın deniz yüzeyinden yüksekliği ($H$) ve nesnenin alt sınır noktasının tespit edilen ufuk çizgisine olan dikey piksel mesafesi ($\Delta y$) kullanılır:

$$\text{Mesafe (d)} = \frac{H \times \text{Görüntü Yüksekliği (Piksel)}}{\Delta y}$$

* **Yatay Sapma Kalibrasyonu:** Kamera açısının (Yaw) değişmesi durumunda hedef koordinatları şu trigonometrik formülle güncellenir:
  $$\text{Hedef}_{\text{Lat}} = \text{İDA}_{\text{Lat}} + (d \times \cos(\theta) \times K)$$
  $$\text{Hedef}_{\text{Lon}} = \text{İDA}_{\text{Lon}} + (d \times \sin(\theta) \times K)$$
  *(Burada $K$ değeri metre cinsinden koordinat dönüşüm sabitidir.)*

---

## 🛠️ Kurulum ve Çalıştırma

### Gereksinimler
Proje **Python 3.10+** (veya üzeri) sürümleriyle uyumludur.

1. **Depoyu Klonlayın:**
   ```bash
   git clone https://github.com/seliimkilic/DeepMarine.git
   cd DeepMarine

   ## 📹 Video ve Model Lisans Bilgileri

* **Yapay Zeka Modeli:** Projede kullanılan YOLOv8 modeli Ultralytics tarafından AGPL-3.0 lisansı ile dağıtılmaktadır.
* **Test Videosu:** Projenin otonom seyrüsefer ve hedef analiz kabiliyetlerini test etmek amacıyla kullanılan kızılötesi/termal deniz videoları, **[Hope-Wish Thermal Camera (Argustech Co., Ltd.)](https://www.youtube.com/@hope-wishthermalcamera331)** bünyesindeki kamuya açık tanıtım ve test görüntülerinden referans alınmıştır. Videonun tüm hakları ilgili kuruma aittir ve bu projede yalnızca ticari olmayan, eğitim ve akademik AR-GE amaçlı PoC doğrulaması için kullanılmıştır.