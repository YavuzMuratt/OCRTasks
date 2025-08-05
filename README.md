# OCR Öğrenme Projesi

Bu proje, OCR (Optical Character Recognition) teknolojisini öğrenmek için tasarlanmış modüler bir Python projesidir. Her görev ayrı bir Python scripti olarak organize edilmiştir.

## 📋 Proje Yapısı

```
OCR/
├── Tasks.csv                    # Görev listesi
├── requirements.txt             # Gerekli kütüphaneler
├── README.md                   # Bu dosya
├── images/                     # Test görüntüleri
│   ├── kimlik1.jpg
│   ├── [Diğer görseller...]
├── results/                    # JSON sonuç dosyaları
├── 01_ocr_nedir.py            # OCR nedir? (✅ Tamamlandı)
├── 02_tesseract_kurulum.py    # Tesseract kurulumu (✅ Tamamlandı)
└── [Diğer görevler...]
```

## 🚀 Kurulum

### 1. Gerekli Kütüphaneleri Yükleyin

```bash
pip install -r requirements.txt
```

### 2. Tesseract OCR Kurulumu

#### Windows:
1. [Tesseract installer](https://github.com/UB-Mannheim/tesseract/wiki) indirin
2. Kurulum sırasında "Add to PATH" seçeneğini işaretleyin
3. Türkçe dil paketini de kurun

## 📚 Görevler ve Durumları

### ✅ Tamamlanan Görevler

1. **OCR Nedir?** (`01_ocr_nedir.py`)
   - OCR teknolojisinin tanımı ve kullanım alanları
   - Gerçek kimlik kartı görüntüleri ile örnek analiz
   - OCR'nin çalışma prensibi açıklaması

2. **Tesseract OCR Kurulumu ve Kullanımı** (`02_tesseract_kurulum.py`)
   - Basit OCR uygulaması
   - Kimlik kartlarından metin çıkarma
   - JSON formatında sonuç kaydetme

3. **OCR Öncesi Görüntü Temizleme** (`03_goruntu_temizleme.py`)
   - Eşikleme teknikleri (Otsu, Adaptive)
   - Gürültü azaltma (Gaussian, Median, Bilateral)
   - Morfolojik işlemler (Erode, Dilate)
   - Görselleştirme ve karşılaştırma

4. **OCR ile Belge Okuma Uygulaması** (`04_belge_okuma.py`)
   - Gelişmiş görüntü işleme pipeline'ı
   - Bölgesel metin tespiti
   - Çoklu OCR stratejisi
   - Fiş görüntülerinde performans iyileştirme

5. **OCR + Bounding Box Görselleştirme** (`05_bounding_box.py`)
   - `pytesseract.image_to_data` kullanımı
   - Her kelime için ayrı bounding box
   - Güven skorlarına göre renklendirme
   - Detaylı analiz raporu

6. **OCR Sonuçlarını Temizleme** (`07_ocr_temizleme.py`)
   - Regex ile karakter temizleme
   - Karakter karışıklığı düzeltme
   - Boşluk normalizasyonu
   - Karşılaştırmalı görselleştirme

7. **OCR Post-Processing ve Düzeltme** (`08_ocr_post_processing.py`)
   - Levenshtein Distance algoritması
   - Türkçe kelime sözlüğü
   - TC Kimlik No format kontrolü
   - Tarih format düzeltme
   - Akıllı kelime düzeltme

### 🔄 Bekleyen Görevler

8. **OCR ile Alan Bazlı Veri Çıkarımı** (`09_alan_bazli.py`)
9. **OCR + NLP ile Anlam Çıkarımı** (`10_nlp_anlam.py`)
10. **OCR ile Form Otomasyonu** (`11_form_otomasyonu.py`)
11. **OCR + Tablo Tanıma** (`12_tablo_tanima.py`)

## 🎯 Kullanım

Her görev için ayrı script çalıştırın:

```bash
# Tamamlanan görevleri test edin
python 01_ocr_nedir.py
python 02_tesseract_kurulum.py
python 03_goruntu_temizleme.py
python 04_belge_okuma.py
python 05_bounding_box.py
python 07_ocr_temizleme.py
python 08_ocr_post_processing.py
```