#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tesseract OCR Kurulumu ve Kullanımı
====================================

Bu script Tesseract OCR kütüphanesiyle basit OCR uygulaması yapar.
Gerçek kimlik görüntülerinden metin çıkartır.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import pytesseract
import subprocess
import sys
import json
from datetime import datetime

def tesseract_kurulum_kontrol():
    """
    Tesseract OCR'ın kurulu olup olmadığını kontrol eder
    """
    print("🔍 Tesseract OCR Kurulum Kontrolü")
    print("=" * 40)
    
    try:
        # Tesseract versiyonunu kontrol et
        version = pytesseract.get_tesseract_version()
        print(f"✅ Tesseract OCR kurulu - Versiyon: {version}")
        return True
    except Exception as e:
        print(f"❌ Tesseract OCR kurulu değil: {e}")
        print("\n📥 Kurulum Talimatları:")
        print("Windows:")
        print("1. https://github.com/UB-Mannheim/tesseract/wiki adresinden indirin")
        print("2. Kurulum sırasında 'Add to PATH' seçeneğini işaretleyin")
        print("3. Türkçe dil paketini de kurun")
        print("\nLinux:")
        print("sudo apt-get install tesseract-ocr tesseract-ocr-tur")
        print("\nmacOS:")
        print("brew install tesseract tesseract-lang")
        return False

def dil_paketleri_kontrol():
    """
    Mevcut dil paketlerini kontrol eder
    """
    print("\n🌍 Dil Paketleri Kontrolü")
    print("=" * 30)
    
    try:
        # Mevcut dilleri listele
        langs = pytesseract.get_languages()
        print("✅ Mevcut dil paketleri:")
        for lang in langs:
            print(f"  • {lang}")
        
        # Türkçe kontrolü
        if 'tur' in langs:
            print("✅ Türkçe dil paketi mevcut")
        else:
            print("⚠️ Türkçe dil paketi eksik")
            print("Türkçe dil paketini kurmanız önerilir.")
        
        return True
    except Exception as e:
        print(f"❌ Dil paketleri kontrol edilemedi: {e}")
        return False

def kimlik_goruntulerini_yukle():
    """
    Kimlik görüntülerini yükler
    """
    print("\n📄 Kimlik Görüntüleri Yükleniyor...")
    
    kimlik1_path = "images/kimlik1.jpg"
    kimlik2_path = "images/kimlik2.jpeg"
    
    if not os.path.exists(kimlik1_path):
        print(f"❌ Hata: {kimlik1_path} dosyası bulunamadı!")
        return None, None
    
    if not os.path.exists(kimlik2_path):
        print(f"❌ Hata: {kimlik2_path} dosyası bulunamadı!")
        return None, None
    
    try:
        kimlik1 = cv2.imread(kimlik1_path)
        kimlik2 = cv2.imread(kimlik2_path)
        
        print(f"✅ Kimlik 1 yüklendi: {kimlik1.shape[1]}x{kimlik1.shape[0]} piksel")
        print(f"✅ Kimlik 2 yüklendi: {kimlik2.shape[1]}x{kimlik2.shape[0]} piksel")
        
        return kimlik1, kimlik2
    except Exception as e:
        print(f"❌ Görüntü yükleme hatası: {e}")
        return None, None

def goruntuleri_goster(kimlik1, kimlik2):
    """
    Kimlik görüntülerini gösterir
    """
    kimlik1_rgb = cv2.cvtColor(kimlik1, cv2.COLOR_BGR2RGB)
    kimlik2_rgb = cv2.cvtColor(kimlik2, cv2.COLOR_BGR2RGB)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 8))
    
    ax1.imshow(kimlik1_rgb)
    ax1.set_title('Kimlik 1 - OCR Uygulanacak', fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    ax2.imshow(kimlik2_rgb)
    ax2.set_title('Kimlik 2 - OCR Uygulanacak', fontsize=14, fontweight='bold')
    ax2.axis('off')
    
    plt.tight_layout()
    plt.show()

def basit_ocr_okuma(görüntü, görüntü_adı):
    """
    Görüntüyü basit OCR ile okur
    """
    print(f"\n🔍 {görüntü_adı} - Basit OCR Okuma")
    print("=" * 50)
    
    try:
        # Görüntüyü gri tonlamaya çevir
        gri = cv2.cvtColor(görüntü, cv2.COLOR_BGR2GRAY)
        
        # Basit OCR uygula
        metin = pytesseract.image_to_string(gri, lang='tur')
        
        print("📄 OCR Sonucu:")
        print("-" * 30)
        print(metin)
        print("-" * 30)
        
        return metin
        
    except Exception as e:
        print(f"❌ OCR hatası: {e}")
        return None

def ocr_veri_cikarimi(görüntü, görüntü_adı):
    """
    OCR sonucundan yapılandırılmış veri çıkarır
    """
    print(f"\n📋 {görüntü_adı} - Yapılandırılmış Veri Çıkarma")
    print("=" * 50)
    
    try:
        gri = cv2.cvtColor(görüntü, cv2.COLOR_BGR2GRAY)
        metin = pytesseract.image_to_string(gri, lang='tur')
        
        # Metni satırlara böl
        satırlar = metin.split('\n')
        
        print("🔍 Tespit Edilen Satırlar:")
        print("-" * 30)
        
        # Önemli alanları ara
        önemli_alanlar = {
            'T.C. Kimlik No': [],
            'Ad Soyad': [],
            'Baba Adı': [],
            'Anne Adı': [],
            'Doğum Yeri': [],
            'Doğum Tarihi': [],
            'Seri No': []
        }
        
        for i, satır in enumerate(satırlar):
            satır = satır.strip()
            if satır:
                print(f"Satır {i+1}: {satır}")
                
                # T.C. Kimlik numarası ara (11 haneli)
                if len(satır.replace(' ', '')) == 11 and satır.replace(' ', '').isdigit():
                    önemli_alanlar['T.C. Kimlik No'].append(satır)
                
                # Seri numarası ara (A ile başlayan)
                if satır.startswith('A') and len(satır) >= 8:
                    önemli_alanlar['Seri No'].append(satır)
                
                # Ad soyad ara (büyük harflerle)
                if satır.isupper() and len(satır) > 3 and not satır.isdigit():
                    önemli_alanlar['Ad Soyad'].append(satır)
        
        print("\n🎯 Tespit Edilen Önemli Bilgiler:")
        print("-" * 30)
        for alan, değerler in önemli_alanlar.items():
            if değerler:
                print(f"{alan}: {', '.join(değerler)}")
        
        return önemli_alanlar
        
    except Exception as e:
        print(f"❌ Veri çıkarma hatası: {e}")
        return {}

def ocr_sonuclari_karsilastir(kimlik1, kimlik2):
    """
    İki kimlik görüntüsünün OCR sonuçlarını karşılaştırır
    """
    print("\n📊 OCR Sonuçları Karşılaştırması")
    print("=" * 50)
    
    print("🔍 Kimlik 1 OCR Sonucu:")
    print("-" * 30)
    sonuc1 = basit_ocr_okuma(kimlik1, "Kimlik 1")
    
    print("\n🔍 Kimlik 2 OCR Sonucu:")
    print("-" * 30)
    sonuc2 = basit_ocr_okuma(kimlik2, "Kimlik 2")
    
    if sonuc1 and sonuc2:
        print("\n📈 Karşılaştırma:")
        print(f"Kimlik 1 karakter sayısı: {len(sonuc1)}")
        print(f"Kimlik 2 karakter sayısı: {len(sonuc2)}")
        
        # Ortak kelimeleri bul
        kelimeler1 = set(sonuc1.lower().split())
        kelimeler2 = set(sonuc2.lower().split())
        ortak_kelimeler = kelimeler1.intersection(kelimeler2)
        
        print(f"Ortak kelime sayısı: {len(ortak_kelimeler)}")
        
        return {
            'kimlik1_karakter_sayisi': len(sonuc1),
            'kimlik2_karakter_sayisi': len(sonuc2),
            'ortak_kelime_sayisi': len(ortak_kelimeler),
            'ortak_kelimeler': list(ortak_kelimeler)
        }
    
    return {}

def sonuclari_json_kaydet(kimlik1_sonuclari, kimlik2_sonuclari, karsilastirma_sonuclari):
    """
    OCR sonuçlarını JSON formatında kaydeder
    """
    print("\n💾 Sonuçlar JSON Dosyasına Kaydediliyor...")
    
    # Results klasörünü oluştur
    results_dir = "results"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        print(f"✅ {results_dir} klasörü oluşturuldu")
    
    # JSON verisi oluştur
    json_data = {
        "görev": "02_tesseract_kurulum",
        "açıklama": "Tesseract OCR Kurulumu ve Kullanımı - Basit OCR",
        "tarih": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tesseract_versiyon": str(pytesseract.get_tesseract_version()),
        "dil_paketleri": pytesseract.get_languages(),
        "kimlik1": {
            "dosya": "images/kimlik1.jpg",
            "boyut": f"{kimlik1_sonuclari['görüntü_boyutu'][0]}x{kimlik1_sonuclari['görüntü_boyutu'][1]}",
            "basit_ocr": kimlik1_sonuclari['basit_ocr'],
            "tespit_edilen_alanlar": kimlik1_sonuclari['tespit_edilen_alanlar'],
            "karakter_sayisi": len(kimlik1_sonuclari['basit_ocr']) if kimlik1_sonuclari['basit_ocr'] else 0
        },
        "kimlik2": {
            "dosya": "images/kimlik2.jpeg",
            "boyut": f"{kimlik2_sonuclari['görüntü_boyutu'][0]}x{kimlik2_sonuclari['görüntü_boyutu'][1]}",
            "basit_ocr": kimlik2_sonuclari['basit_ocr'],
            "tespit_edilen_alanlar": kimlik2_sonuclari['tespit_edilen_alanlar'],
            "karakter_sayisi": len(kimlik2_sonuclari['basit_ocr']) if kimlik2_sonuclari['basit_ocr'] else 0
        },
        "karsilastirma": karsilastirma_sonuclari,
        "notlar": {
            "basit_ocr": "Gri tonlama ile basit OCR okuma",
            "tespit_edilen_alanlar": "Kimlik kartındaki önemli alanların otomatik tespiti",
            "sonraki_gorev": "Gelişmiş OCR (gürültü azaltma, eşikleme) bir sonraki görevde yapılacak"
        }
    }
    
    # JSON dosyasını kaydet
    json_dosya_yolu = os.path.join(results_dir, "02_tesseract_kurulum_results.json")
    
    try:
        with open(json_dosya_yolu, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        
        print(f"✅ Sonuçlar başarıyla kaydedildi: {json_dosya_yolu}")
        print(f"📄 Dosya boyutu: {os.path.getsize(json_dosya_yolu)} bytes")
        
    except Exception as e:
        print(f"❌ JSON kaydetme hatası: {e}")

def main():
    """
    Ana fonksiyon - Tesseract OCR uygulamasını çalıştırır
    """
    print("🔍 TESSERACT OCR KİMLİK OKUMA UYGULAMASI")
    print("=" * 50)
    
    # Tesseract kurulum kontrolü
    if not tesseract_kurulum_kontrol():
        print("\n❌ Tesseract OCR kurulu değil. Lütfen önce kurulum yapın.")
        return
    
    # Dil paketleri kontrolü
    dil_paketleri_kontrol()
    
    # Kimlik görüntülerini yükle
    kimlik1, kimlik2 = kimlik_goruntulerini_yukle()
    
    if kimlik1 is None or kimlik2 is None:
        print("\n❌ Kimlik görüntüleri yüklenemedi!")
        return
    
    # Görüntüleri göster
    goruntuleri_goster(kimlik1, kimlik2)
    
    # Kimlik 1 OCR sonuçları
    print("\n" + "="*60)
    print("📄 KİMLİK 1 OCR İŞLEMLERİ")
    print("="*60)
    
    kimlik1_basit = basit_ocr_okuma(kimlik1, "Kimlik 1")
    kimlik1_alanlar = ocr_veri_cikarimi(kimlik1, "Kimlik 1")
    
    # Kimlik 2 OCR sonuçları
    print("\n" + "="*60)
    print("📄 KİMLİK 2 OCR İŞLEMLERİ")
    print("="*60)
    
    kimlik2_basit = basit_ocr_okuma(kimlik2, "Kimlik 2")
    kimlik2_alanlar = ocr_veri_cikarimi(kimlik2, "Kimlik 2")
    
    # Sonuçları karşılaştır
    karsilastirma_sonuclari = ocr_sonuclari_karsilastir(kimlik1, kimlik2)
    
    # Sonuçları JSON'a kaydet
    kimlik1_sonuclari = {
        'görüntü_boyutu': (kimlik1.shape[1], kimlik1.shape[0]),
        'basit_ocr': kimlik1_basit,
        'tespit_edilen_alanlar': kimlik1_alanlar
    }
    
    kimlik2_sonuclari = {
        'görüntü_boyutu': (kimlik2.shape[1], kimlik2.shape[0]),
        'basit_ocr': kimlik2_basit,
        'tespit_edilen_alanlar': kimlik2_alanlar
    }
    
    sonuclari_json_kaydet(kimlik1_sonuclari, kimlik2_sonuclari, karsilastirma_sonuclari)
    
    print("\n" + "=" * 60)
    print("✅ Tesseract OCR uygulaması tamamlandı!")
    print("📊 Sonuçlar JSON dosyasına kaydedildi")
    print("Bir sonraki adım: OCR Öncesi Görüntü Temizleme")
    print("=" * 60)

if __name__ == "__main__":
    main() 