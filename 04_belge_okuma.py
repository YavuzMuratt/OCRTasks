#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OCR ile Belge Okuma Uygulaması - Gelişmiş Versiyon
===================================================

Bu script fiş görüntülerinde metin bölgelerini tespit eder,
gelişmiş görüntü işleme ile OCR performansını artırır.
"""

import cv2
import numpy as np
import pytesseract
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime

def fis_goruntulerini_yukle():
    """
    Fiş görüntülerini yükler
    """
    print("📄 Fiş Görüntüleri Yükleniyor...")
    fis1_path = "images/fis1.jpg"
    fis2_path = "images/fis2.jpg"
    goruntuler = {}
    for i, path in enumerate([fis1_path, fis2_path], 1):
        if not os.path.exists(path):
            print(f"❌ Hata: {path} dosyası bulunamadı!")
            continue
        try:
            goruntu = cv2.imread(path)
            goruntuler[f"fis{i}"] = {
                'goruntu': goruntu,
                'yol': path,
                'boyut': (goruntu.shape[1], goruntu.shape[0])
            }
            print(f"✅ Fiş {i} yüklendi: {goruntu.shape[1]}x{goruntu.shape[0]} piksel")
        except Exception as e:
            print(f"❌ Fiş {i} yükleme hatası: {e}")
    return goruntuler

def gelismis_goruntu_isleme(goruntu):
    """
    Fiş görüntüsü için gelişmiş işleme teknikleri
    """
    # 1. Griye çevir
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    
    # 2. Gürültü azaltma (termal çizgileri kaldır)
    denoised = cv2.fastNlMeansDenoising(gri, None, 10, 7, 21)
    
    # 3. Keskinleştirme
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    sharpened = cv2.filter2D(denoised, -1, kernel)
    
    # 4. Kontrast artırma
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(sharpened)
    
    # 5. Eşikleme (fiş için optimize)
    _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    return {
        'orijinal': gri,
        'denoised': denoised,
        'sharpened': sharpened,
        'enhanced': enhanced,
        'thresh': thresh
    }

def metin_bolgelerini_tespit_et(goruntu):
    """
    Gelişmiş metin bölgesi tespiti
    """
    # Gelişmiş işleme uygula
    processed = gelismis_goruntu_isleme(goruntu)
    
    # Morfolojik işlemler
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    morphed = cv2.morphologyEx(processed['thresh'], cv2.MORPH_CLOSE, kernel)
    
    # Kontur bul
    contours, _ = cv2.findContours(morphed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Fiş için optimize edilmiş filtreleme
    bounding_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        aspect_ratio = w / h if h > 0 else 0
        
        # Fiş metinleri için uygun kriterler
        if (w > 30 and h > 10 and  # Minimum boyut
            area > 300 and           # Minimum alan
            aspect_ratio > 0.5 and   # En-boy oranı
            aspect_ratio < 10):      # Çok uzun değil
            bounding_boxes.append((x, y, w, h))
    
    # Yüksekliklerine göre sırala
    bounding_boxes = sorted(bounding_boxes, key=lambda b: b[1])
    return bounding_boxes, processed

def bolgeleri_gorsellestir(goruntu, bounding_boxes, processed, baslik="Gelişmiş Metin Tespiti"):
    """
    İşleme aşamalarını ve bounding box'ları görselleştirir
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Orijinal
    axes[0, 0].imshow(cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Orijinal')
    axes[0, 0].axis('off')
    
    # Gürültü azaltılmış
    axes[0, 1].imshow(processed['denoised'], cmap='gray')
    axes[0, 1].set_title('Gürültü Azaltılmış')
    axes[0, 1].axis('off')
    
    # Keskinleştirilmiş
    axes[0, 2].imshow(processed['sharpened'], cmap='gray')
    axes[0, 2].set_title('Keskinleştirilmiş')
    axes[0, 2].axis('off')
    
    # Kontrast artırılmış
    axes[1, 0].imshow(processed['enhanced'], cmap='gray')
    axes[1, 0].set_title('Kontrast Artırılmış')
    axes[1, 0].axis('off')
    
    # Eşiklenmiş
    axes[1, 1].imshow(processed['thresh'], cmap='gray')
    axes[1, 1].set_title('Eşiklenmiş')
    axes[1, 1].axis('off')
    
    # Bounding box'lar
    img_copy = goruntu.copy()
    for (x, y, w, h) in bounding_boxes:
        cv2.rectangle(img_copy, (x, y), (x + w, y + h), (0, 255, 0), 2)
    axes[1, 2].imshow(cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB))
    axes[1, 2].set_title('Tespit Edilen Bölgeler')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.show()

def gelismis_ocr_yap(goruntu, bounding_boxes, processed):
    """
    Gelişmiş OCR uygulaması
    """
    bolge_sonuclari = []
    
    for i, (x, y, w, h) in enumerate(bounding_boxes, 1):
        # ROI'yi al
        roi = goruntu[y:y+h, x:x+w]
        roi_processed = processed['enhanced'][y:y+h, x:x+w]
        
        # Farklı OCR ayarları dene
        ocr_sonuclari = {}
        
        # 1. Basit OCR
        metin1 = pytesseract.image_to_string(roi_processed, lang='tur', config='--psm 6').strip()
        ocr_sonuclari['basit'] = metin1
        
        # 2. Gelişmiş OCR (fiş için optimize)
        custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZÇĞIİÖŞÜabcdefghijklmnopqrstuvwxyzçğıiöşü .,:()[]{}'
        metin2 = pytesseract.image_to_string(roi_processed, lang='tur', config=custom_config).strip()
        ocr_sonuclari['gelismis'] = metin2
        
        # 3. Sadece sayılar için
        metin3 = pytesseract.image_to_string(roi_processed, lang='tur', config='--psm 6 -c tessedit_char_whitelist=0123456789,.').strip()
        ocr_sonuclari['sayilar'] = metin3
        
        # En iyi sonucu seç (en uzun olanı)
        en_iyi_metin = max(ocr_sonuclari.values(), key=len) if any(ocr_sonuclari.values()) else ""
        
        bolge_sonuclari.append({
            'bolge_no': i,
            'konum': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)},
            'metin': en_iyi_metin,
            'tum_sonuclar': ocr_sonuclari
        })
    
    return bolge_sonuclari

def sonuclari_json_kaydet(sonuclar):
    """
    Sonuçları JSON formatında kaydeder
    """
    print("\n💾 Sonuçlar JSON Dosyasına Kaydediliyor...")
    results_dir = "results"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        print(f"✅ {results_dir} klasörü oluşturuldu")
    
    json_data = {
        "görev": "04_belge_okuma_gelismis",
        "açıklama": "Gelişmiş görüntü işleme ile fiş OCR",
        "tarih": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "uygulanan_teknikler": [
            "Gürültü Azaltma (fastNlMeansDenoising)",
            "Keskinleştirme",
            "CLAHE Kontrast Artırma",
            "Gelişmiş Eşikleme",
            "Optimize Edilmiş OCR Ayarları"
        ],
        "fişler": sonuclar
    }
    
    json_dosya_yolu = os.path.join(results_dir, "04_belge_okuma_gelismis_results.json")
    try:
        with open(json_dosya_yolu, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        print(f"✅ Sonuçlar başarıyla kaydedildi: {json_dosya_yolu}")
        print(f"📄 Dosya boyutu: {os.path.getsize(json_dosya_yolu)} bytes")
    except Exception as e:
        print(f"❌ JSON kaydetme hatası: {e}")

def main():
    print("🔍 GELİŞMİŞ OCR İLE FİŞ OKUMA UYGULAMASI")
    print("=" * 60)
    
    goruntuler = fis_goruntulerini_yukle()
    if not goruntuler:
        print("\n❌ Fiş görüntüleri yüklenemedi!")
        return
    
    sonuclar = {}
    
    for isim, data in goruntuler.items():
        print(f"\n{'='*60}")
        print(f"📄 {isim.upper()} GELİŞMİŞ İŞLEMLER")
        print(f"{'='*60}")
        
        goruntu = data['goruntu']
        
        # Gelişmiş metin bölgesi tespiti
        bounding_boxes, processed = metin_bolgelerini_tespit_et(goruntu)
        print(f"Tespit edilen metin bölgesi sayısı: {len(bounding_boxes)}")
        
        # Görselleştir
        bolgeleri_gorsellestir(goruntu, bounding_boxes, processed, baslik=f"{isim.upper()} - Gelişmiş İşleme")
        
        # Gelişmiş OCR uygula
        bolge_sonuclari = gelismis_ocr_yap(goruntu, bounding_boxes, processed)
        
        # Sonuçları yazdır
        print(f"\n📋 {isim.upper()} OCR SONUÇLARI:")
        print("-" * 50)
        for bolge in bolge_sonuclari:
            print(f"Bölge {bolge['bolge_no']} ({bolge['konum']}):")
            print(f"  Seçilen Metin: {bolge['metin']}")
            if bolge['tum_sonuclar']['basit'] != bolge['metin']:
                print(f"  Basit OCR: {bolge['tum_sonuclar']['basit']}")
            if bolge['tum_sonuclar']['sayilar'] != bolge['metin']:
                print(f"  Sayılar: {bolge['tum_sonuclar']['sayilar']}")
            print("-" * 30)
        
        sonuclar[isim] = {
            'dosya': data['yol'],
            'boyut': f"{data['boyut'][0]}x{data['boyut'][1]}",
            'bolge_sonuclari': bolge_sonuclari
        }
    
    # Sonuçları JSON'a kaydet
    sonuclari_json_kaydet(sonuclar)
    
    print("\n" + "=" * 60)
    print("✅ Gelişmiş fiş okuma uygulaması tamamlandı!")
    print("📊 Sonuçlar JSON dosyasına kaydedildi")
    print("Bir sonraki adım: OCR + Bounding Box Görselleştirme")
    print("=" * 60)

if __name__ == "__main__":
    main()