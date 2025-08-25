# 🚗 Vehicle Detection & Re-Identification System

Bu proje, **RT-DETR tabanlı nesne tespiti** ve **Re-ID (yeniden
tanıma)** algoritmalarını birleştirerek araçların ve insanların ekrandan
gerçek zamanlı olarak tespit edilmesini ve aynı nesnenin tekrar
tanınmasını sağlar. Sistem, CUDA destekli GPU üzerinde çalışacak şekilde
optimize edilmiştir.

------------------------------------------------------------------------

## ✨ Özellikler

-   **RT-DETR (PekingU/rtdetr_r50vd_coco_o365)** modeli ile yüksek
    doğruluklu nesne tespiti\
-   **ByteTrack** tabanlı takip algoritması\
-   **Optimize edilmiş Re-ID**:
    -   256 boyutlu hızlı özellik çıkarımı\
    -   Her 5 karede bir Re-ID işlemi\
    -   Araç başına maksimum 2 görüntü kaydetme\
    -   Otomatik ışık koşulu algılama (bright, dark, normal)\
-   **Asenkron görüntü kaydetme** (her araç için otomatik ekran
    görüntüsü)\
-   **Otomatik klasör & PKL dosyası oluşturma**\
-   Ortalama **4--5 FPS** performans hedefi

------------------------------------------------------------------------

## 📦 Gereksinimler

### Donanım

-   NVIDIA GPU + **CUDA desteği**\
-   Minimum 4 GB VRAM önerilir

### Yazılım

Python 3.9+ önerilir. Gerekli kütüphaneler:

``` bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install opencv-python
pip install supervision
pip install transformers
pip install mss
pip install scikit-learn
```

Ekstra:

``` bash
pip install streamlit   # Eğer Streamlit arayüzünü kullanacaksanız
```

------------------------------------------------------------------------

## 🚀 Çalıştırma

1.  Bu repo'yu klonla:

    ``` bash
    git clone https://github.com/kullanici_adi/vehicle-reid-system.git
    cd vehicle-reid-system
    ```

2.  CUDA'nın aktif olduğunu doğrula:

    ``` bash
    python -c "import torch; print(torch.cuda.is_available())"
    ```

3.  Sistemi başlat:

    ``` bash
    python Re_ID_rt-detr_video_v9.2.py
    ```

4.  Kullanım:

    -   `q` → Çıkış\
    -   `g` → Galeri durumunu yazdır\
    -   `r` → Sistemi sıfırla

------------------------------------------------------------------------

## 📂 Çıktılar

Program çalıştırıldığında otomatik olarak yeni klasör ve dosya adları
oluşturulur:\
- `vehicle_001/` → Ana klasör\
- `vehicle_images_001_tarih/` → Kaydedilen araç görüntüleri\
- `vehicle_reid_001_tarih.pkl` → Re-ID veritabanı

------------------------------------------------------------------------

## 📊 Optimizasyonlar

-   3x daha hızlı özellik çıkarımı\
-   Asenkron görüntü kaydetme\
-   Hafıza kullanımında optimizasyon\
-   Otomatik dosya ve klasör organizasyonu\
-   PKL + klasör dual kayıt sistemi

------------------------------------------------------------------------

## 📜 Lisans

Bu proje sadece araştırma ve eğitim amaçlıdır.
