#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OCR Öncesi Görüntü Temizleme
==============================

Bu script OCR öncesi görüntü iyileştirme tekniklerini uygular:
- Eşikleme (Thresholding)
- Grileştirme (Grayscale)
- Gürültü azaltma (Noise Reduction)
- Gaussian Blur
- Erode-Dilate işlemleri
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime

def test_goruntulerini_yukle():
    """
    Test görüntülerini yükler
    """
    print("📄 Test Görüntüleri Yükleniyor...")
    
    test1_path = "images/test1.png"
    test2_path = "images/test2.png"
    test3_path = "images/test3.jpeg"
    
    goruntuler = {}
    
    for i, path in enumerate([test1_path, test2_path, test3_path], 1):
        if not os.path.exists(path):
            print(f"❌ Hata: {path} dosyası bulunamadı!")
            continue
        
        try:
            goruntu = cv2.imread(path)
            goruntuler[f"test{i}"] = {
                'goruntu': goruntu,
                'yol': path,
                'boyut': (goruntu.shape[1], goruntu.shape[0])
            }
            print(f"✅ Test {i} yüklendi: {goruntu.shape[1]}x{goruntu.shape[0]} piksel")
        except Exception as e:
            print(f"❌ Test {i} yükleme hatası: {e}")
    
    return goruntuler

def goruntuleri_goster(goruntuler):
    """
    Test görüntülerini gösterir
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for i, (isim, data) in enumerate(goruntuler.items()):
        goruntu_rgb = cv2.cvtColor(data['goruntu'], cv2.COLOR_BGR2RGB)
        axes[i].imshow(goruntu_rgb)
        axes[i].set_title(f'{isim.upper()} - Orijinal', fontsize=14, fontweight='bold')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

def grileştirme(goruntu, isim):
    """
    Görüntüyü gri tonlamaya çevirir
    """
    print(f"\n🔍 {isim} - Grileştirme")
    print("=" * 40)
    
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    
    # Görselleştirme
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    
    # Orijinal
    ax1.imshow(cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB))
    ax1.set_title('Orijinal', fontsize=12)
    ax1.axis('off')
    
    # Gri
    ax2.imshow(gri, cmap='gray')
    ax2.set_title('Gri Tonlama', fontsize=12)
    ax2.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return gri

def esikleme_teknikleri(goruntu, isim):
    """
    Farklı eşikleme tekniklerini uygular
    """
    print(f"\n🔍 {isim} - Eşikleme Teknikleri")
    print("=" * 40)
    
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    
    # Farklı eşikleme teknikleri
    _, binary = cv2.threshold(gri, 127, 255, cv2.THRESH_BINARY)
    _, binary_inv = cv2.threshold(gri, 127, 255, cv2.THRESH_BINARY_INV)
    _, otsu = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(gri, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    
    # Görselleştirme
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    axes[0, 0].imshow(gri, cmap='gray')
    axes[0, 0].set_title('Gri Tonlama', fontsize=12)
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(binary, cmap='gray')
    axes[0, 1].set_title('Binary (127)', fontsize=12)
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(binary_inv, cmap='gray')
    axes[0, 2].set_title('Binary Inverse', fontsize=12)
    axes[0, 2].axis('off')
    
    axes[1, 0].imshow(otsu, cmap='gray')
    axes[1, 0].set_title('Otsu', fontsize=12)
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(adaptive, cmap='gray')
    axes[1, 1].set_title('Adaptive Gaussian', fontsize=12)
    axes[1, 1].axis('off')
    
    axes[1, 2].axis('off')  # Boş alan
    
    plt.tight_layout()
    plt.show()
    
    return {
        'gri': gri,
        'binary': binary,
        'binary_inv': binary_inv,
        'otsu': otsu,
        'adaptive': adaptive
    }

def gurultu_azaltma(goruntu, isim):
    """
    Gürültü azaltma tekniklerini uygular
    """
    print(f"\n🔍 {isim} - Gürültü Azaltma")
    print("=" * 40)
    
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    
    # Farklı gürültü azaltma teknikleri
    blur = cv2.blur(gri, (5, 5))
    gaussian = cv2.GaussianBlur(gri, (5, 5), 0)
    median = cv2.medianBlur(gri, 5)
    bilateral = cv2.bilateralFilter(gri, 9, 75, 75)
    
    # Görselleştirme
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    axes[0, 0].imshow(gri, cmap='gray')
    axes[0, 0].set_title('Orijinal Gri', fontsize=12)
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(blur, cmap='gray')
    axes[0, 1].set_title('Blur', fontsize=12)
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(gaussian, cmap='gray')
    axes[0, 2].set_title('Gaussian Blur', fontsize=12)
    axes[0, 2].axis('off')
    
    axes[1, 0].imshow(median, cmap='gray')
    axes[1, 0].set_title('Median Blur', fontsize=12)
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(bilateral, cmap='gray')
    axes[1, 1].set_title('Bilateral Filter', fontsize=12)
    axes[1, 1].axis('off')
    
    axes[1, 2].axis('off')  # Boş alan
    
    plt.tight_layout()
    plt.show()
    
    return {
        'gri': gri,
        'blur': blur,
        'gaussian': gaussian,
        'median': median,
        'bilateral': bilateral
    }

def erode_dilate_islemleri(goruntu, isim):
    """
    Erode ve Dilate işlemlerini uygular
    """
    print(f"\n🔍 {isim} - Erode-Dilate İşlemleri")
    print("=" * 40)
    
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    
    # Kernel oluştur
    kernel = np.ones((3, 3), np.uint8)
    
    # Eşikleme uygula
    _, thresh = cv2.threshold(gri, 127, 255, cv2.THRESH_BINARY)
    
    # Erode ve Dilate işlemleri
    erode = cv2.erode(thresh, kernel, iterations=1)
    dilate = cv2.dilate(thresh, kernel, iterations=1)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    closing = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    # Görselleştirme
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    axes[0, 0].imshow(gri, cmap='gray')
    axes[0, 0].set_title('Orijinal Gri', fontsize=12)
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(thresh, cmap='gray')
    axes[0, 1].set_title('Threshold', fontsize=12)
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(erode, cmap='gray')
    axes[0, 2].set_title('Erode', fontsize=12)
    axes[0, 2].axis('off')
    
    axes[1, 0].imshow(dilate, cmap='gray')
    axes[1, 0].set_title('Dilate', fontsize=12)
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(opening, cmap='gray')
    axes[1, 1].set_title('Opening', fontsize=12)
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(closing, cmap='gray')
    axes[1, 2].set_title('Closing', fontsize=12)
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return {
        'gri': gri,
        'thresh': thresh,
        'erode': erode,
        'dilate': dilate,
        'opening': opening,
        'closing': closing
    }

def gelismis_temizleme(goruntu, isim):
    """
    Gelişmiş temizleme kombinasyonu uygular
    """
    print(f"\n🔍 {isim} - Gelişmiş Temizleme Kombinasyonu")
    print("=" * 40)
    
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    
    # 1. Gürültü azaltma
    gaussian = cv2.GaussianBlur(gri, (3, 3), 0)
    
    # 2. Eşikleme
    _, otsu = cv2.threshold(gaussian, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 3. Morfolojik işlemler
    kernel = np.ones((2, 2), np.uint8)
    opening = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel)
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
    
    # Görselleştirme
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].imshow(gri, cmap='gray')
    axes[0, 0].set_title('Orijinal Gri', fontsize=12)
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(gaussian, cmap='gray')
    axes[0, 1].set_title('Gaussian Blur', fontsize=12)
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(otsu, cmap='gray')
    axes[1, 0].set_title('Otsu Threshold', fontsize=12)
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(closing, cmap='gray')
    axes[1, 1].set_title('Final Temizlenmiş', fontsize=12)
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return {
        'orijinal': gri,
        'gaussian': gaussian,
        'otsu': otsu,
        'final': closing
    }

def sonuclari_json_kaydet(sonuclar):
    """
    Temizleme sonuçlarını JSON formatında kaydeder
    """
    print("\n💾 Sonuçlar JSON Dosyasına Kaydediliyor...")
    
    # Results klasörünü oluştur
    results_dir = "results"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        print(f"✅ {results_dir} klasörü oluşturuldu")
    
    # JSON verisi oluştur
    json_data = {
        "görev": "03_goruntu_temizleme",
        "açıklama": "OCR Öncesi Görüntü Temizleme Teknikleri",
        "tarih": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "uygulanan_teknikler": [
            "Grileştirme (Grayscale)",
            "Eşikleme (Thresholding)",
            "Gürültü Azaltma (Noise Reduction)",
            "Gaussian Blur",
            "Erode-Dilate İşlemleri",
            "Morfolojik İşlemler"
        ],
        "test_goruntuleri": {}
    }
    
    for isim, data in sonuclar.items():
        json_data["test_goruntuleri"][isim] = {
            "dosya_yolu": data['yol'],
            "boyut": f"{data['boyut'][0]}x{data['boyut'][1]}",
            "uygulanan_islemler": list(data['islemler'].keys()),
            "notlar": "Görselleştirmeler script çalıştırılırken gösterilir"
        }
    
    # JSON dosyasını kaydet
    json_dosya_yolu = os.path.join(results_dir, "03_goruntu_temizleme_results.json")
    
    try:
        with open(json_dosya_yolu, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        
        print(f"✅ Sonuçlar başarıyla kaydedildi: {json_dosya_yolu}")
        print(f"📄 Dosya boyutu: {os.path.getsize(json_dosya_yolu)} bytes")
        
    except Exception as e:
        print(f"❌ JSON kaydetme hatası: {e}")

def main():
    """
    Ana fonksiyon - Görüntü temizleme uygulamasını çalıştırır
    """
    print("🔍 OCR ÖNCESİ GÖRÜNTÜ TEMİZLEME UYGULAMASI")
    print("=" * 60)
    
    # Test görüntülerini yükle
    goruntuler = test_goruntulerini_yukle()
    
    if not goruntuler:
        print("\n❌ Test görüntüleri yüklenemedi!")
        return
    
    # Görüntüleri göster
    goruntuleri_goster(goruntuler)
    
    # Her görüntü için temizleme işlemleri
    sonuclar = {}
    
    for isim, data in goruntuler.items():
        print(f"\n{'='*60}")
        print(f"📄 {isim.upper()} GÖRÜNTÜ İŞLEMLERİ")
        print(f"{'='*60}")
        
        goruntu = data['goruntu']
        
        # 1. Grileştirme
        grileştirme(goruntu, isim)
        
        # 2. Eşikleme teknikleri
        esikleme_sonuclari = esikleme_teknikleri(goruntu, isim)
        
        # 3. Gürültü azaltma
        gurultu_sonuclari = gurultu_azaltma(goruntu, isim)
        
        # 4. Erode-Dilate işlemleri
        morfolojik_sonuclari = erode_dilate_islemleri(goruntu, isim)
        
        # 5. Gelişmiş temizleme
        gelismis_sonuclari = gelismis_temizleme(goruntu, isim)
        
        # Sonuçları kaydet
        sonuclar[isim] = {
            'yol': data['yol'],
            'boyut': data['boyut'],
            'islemler': {
                'grileştirme': 'Uygulandı',
                'esikleme': 'Uygulandı',
                'gurultu_azaltma': 'Uygulandı',
                'erode_dilate': 'Uygulandı',
                'gelismis_temizleme': 'Uygulandı'
            }
        }
    
    # Sonuçları JSON'a kaydet
    sonuclari_json_kaydet(sonuclar)
    
    print("\n" + "=" * 60)
    print("✅ Görüntü temizleme uygulaması tamamlandı!")
    print("📊 Sonuçlar JSON dosyasına kaydedildi")
    print("Bir sonraki adım: OCR ile Belge Okuma Uygulaması")
    print("=" * 60)

if __name__ == "__main__":
    main() 