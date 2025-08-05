#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OCR Sonuçlarını Temizleme
==========================

Bu script OCR çıktısındaki hatalı karakterleri regex ve string işleme
ile temizler, filtrelenir ve karşılaştırmalı görselleştirme sunar.
"""

import cv2
import numpy as np
import pytesseract
import matplotlib.pyplot as plt
import pandas as pd
import os
import json
import re
from datetime import datetime

def belge_goruntulerini_yukle():
    """
    Tüm belge görüntülerini yükler
    """
    print("📄 Belge Görüntüleri Yükleniyor...")
    
    belge_dosyalari = [
        "images/fis1.jpg",
        "images/fis2.jpg", 
        "images/kimlik1.jpg",
        "images/kimlik2.jpeg"
    ]
    
    goruntuler = {}
    
    for dosya_yolu in belge_dosyalari:
        if os.path.exists(dosya_yolu):
            try:
                goruntu = cv2.imread(dosya_yolu)
                dosya_adi = os.path.basename(dosya_yolu)
                goruntuler[dosya_adi] = goruntu
                print(f"✅ {dosya_adi} yüklendi: {goruntu.shape[1]}x{goruntu.shape[0]} piksel")
            except Exception as e:
                print(f"❌ {dosya_adi} yükleme hatası: {e}")
        else:
            print(f"❌ {dosya_yolu} dosyası bulunamadı!")
    
    return goruntuler

def image_to_data_analizi(goruntu):
    """
    pytesseract.image_to_data ile detaylı OCR analizi yapar
    """
    # Görüntüyü griye çevir
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    
    # image_to_data kullanarak detaylı bilgi al
    data = pytesseract.image_to_data(gri, lang='tur', output_type=pytesseract.Output.DATAFRAME)
    
    # Sadece anlamlı metinleri filtrele (conf > 0)
    anlamli_veriler = data[data['conf'] > 0]
    
    return data, anlamli_veriler

def bounding_box_verilerini_hazirla(data):
    """
    Bounding box verilerini hazırlar
    """
    bounding_boxes = []
    
    for idx, row in data.iterrows():
        if row['conf'] > 0:  # Sadece güvenilir sonuçları al
            x = row['left']
            y = row['top']
            w = row['width']
            h = row['height']
            text = row['text']
            conf = row['conf']
            
            bounding_boxes.append({
                'x': x,
                'y': y,
                'w': w,
                'h': h,
                'text': text,
                'conf': conf,
                'level': row['level'],
                'page_num': row['page_num'],
                'block_num': row['block_num'],
                'par_num': row['par_num'],
                'line_num': row['line_num'],
                'word_num': row['word_num']
            })
    
    return bounding_boxes

def metin_temizleme_fonksiyonlari():
    """
    Metin temizleme fonksiyonlarını tanımlar
    """
    def temizle_ozel_karakterler(text):
        """Özel karakterleri temizler"""
        # Gereksiz özel karakterleri kaldır
        text = re.sub(r'[!@#$%^&*()_+\-=\[\]{};\':"\\|,.<>/?]', '', text)
        return text
    
    def duzelt_karakter_karisikliklari(text):
        """Karakter karışıklıklarını düzeltir"""
        # 0 ↔ O, 1 ↔ l, 5 ↔ S, 8 ↔ B, 6 ↔ G
        replacements = {
            'O': '0',  # Büyük O'yu 0'a çevir
            'l': '1',  # Küçük l'yi 1'e çevir
            'S': '5',  # Büyük S'yi 5'e çevir
            'B': '8',  # Büyük B'yi 8'e çevir
            'G': '6',  # Büyük G'yi 6'ya çevir
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        return text
    
    def normalizasyon_boşluklar(text):
        """Boşlukları normalize eder"""
        # Fazla boşlukları tek boşluğa çevir
        text = re.sub(r'\s+', ' ', text)
        # Başındaki ve sonundaki boşlukları kaldır
        text = text.strip()
        return text
    
    def temizle_satir_sonu_karakterleri(text):
        """Satır sonu karakterlerini temizler"""
        # \n, \r, \t karakterlerini boşluğa çevir
        text = re.sub(r'[\n\r\t]', ' ', text)
        return text
    
    def duzelt_turkce_karakterler(text):
        """Türkçe karakter sorunlarını düzeltir"""
        # Yaygın Türkçe karakter hatalarını düzelt
        turkce_duzeltmeler = {
            'İ': 'İ',
            'ı': 'ı',
            'Ğ': 'Ğ',
            'ğ': 'ğ',
            'Ü': 'Ü',
            'ü': 'ü',
            'Ş': 'Ş',
            'ş': 'ş',
            'Ö': 'Ö',
            'ö': 'ö',
            'Ç': 'Ç',
            'ç': 'ç'
        }
        
        for old, new in turkce_duzeltmeler.items():
            text = text.replace(old, new)
        
        return text
    
    return {
        'temizle_ozel_karakterler': temizle_ozel_karakterler,
        'duzelt_karakter_karisikliklari': duzelt_karakter_karisikliklari,
        'normalizasyon_boşluklar': normalizasyon_boşluklar,
        'temizle_satir_sonu_karakterleri': temizle_satir_sonu_karakterleri,
        'duzelt_turkce_karakterler': duzelt_turkce_karakterler
    }

def metin_temizle(original_text):
    """
    Metni tüm temizleme fonksiyonları ile temizler
    """
    temizleme_fonksiyonlari = metin_temizleme_fonksiyonlari()
    
    # Her adımda değişiklikleri takip et
    adimlar = []
    current_text = original_text
    
    # 1. Satır sonu karakterlerini temizle
    new_text = temizleme_fonksiyonlari['temizle_satir_sonu_karakterleri'](current_text)
    if new_text != current_text:
        adimlar.append(f"Satır sonu temizlendi: '{current_text}' → '{new_text}'")
        current_text = new_text
    
    # 2. Özel karakterleri temizle
    new_text = temizleme_fonksiyonlari['temizle_ozel_karakterler'](current_text)
    if new_text != current_text:
        adimlar.append(f"Özel karakterler temizlendi: '{current_text}' → '{new_text}'")
        current_text = new_text
    
    # 3. Karakter karışıklıklarını düzelt
    new_text = temizleme_fonksiyonlari['duzelt_karakter_karisikliklari'](current_text)
    if new_text != current_text:
        adimlar.append(f"Karakter düzeltildi: '{current_text}' → '{new_text}'")
        current_text = new_text
    
    # 4. Türkçe karakterleri düzelt
    new_text = temizleme_fonksiyonlari['duzelt_turkce_karakterler'](current_text)
    if new_text != current_text:
        adimlar.append(f"Türkçe karakter düzeltildi: '{current_text}' → '{new_text}'")
        current_text = new_text
    
    # 5. Boşlukları normalize et
    new_text = temizleme_fonksiyonlari['normalizasyon_boşluklar'](current_text)
    if new_text != current_text:
        adimlar.append(f"Boşluklar normalize edildi: '{current_text}' → '{new_text}'")
        current_text = new_text
    
    return {
        'original': original_text,
        'cleaned': current_text,
        'changed': len(adimlar) > 0,
        'steps': adimlar
    }

def bounding_box_gorsellestirme(goruntu, bounding_boxes, baslik="OCR Temizleme Karşılaştırması"):
    """
    Bounding box'ları temizleme öncesi/sonrası karşılaştırmalı görselleştirir
    """
    img_copy = goruntu.copy()
    
    # Farklı durumlar için farklı renkler
    colors = {
        'unchanged': (0, 255, 0),    # Yeşil - Değişmedi
        'changed': (255, 0, 0),      # Kırmızı - Değişti
        'high_conf': (0, 255, 255),  # Sarı - Yüksek güven
        'low_conf': (128, 128, 128)  # Gri - Düşük güven
    }
    
    # Her bounding box için temizleme yap
    for box in bounding_boxes:
        original_text = box['text']
        temizleme_sonucu = metin_temizle(original_text)
        
        # Renk belirleme
        if temizleme_sonucu['changed']:
            color = colors['changed']
        elif box['conf'] >= 80:
            color = colors['high_conf']
        else:
            color = colors['low_conf']
        
        # Bounding box çiz
        cv2.rectangle(img_copy, (box['x'], box['y']), 
                     (box['x'] + box['w'], box['y'] + box['h']), 
                     color, 2)
        
        # Metni kutunun üzerine yaz
        display_text = f"'{original_text}'"
        if temizleme_sonucu['changed']:
            display_text += f" → '{temizleme_sonucu['cleaned']}'"
        
        # Metni birden fazla satıra böl
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.4
        thickness = 1
        
        # Metin boyutunu hesapla
        (text_width, text_height), baseline = cv2.getTextSize(display_text, font, font_scale, thickness)
        
        # Metin çok uzunsa kısalt
        if text_width > box['w']:
            display_text = f"'{original_text[:10]}...'"
            if temizleme_sonucu['changed']:
                display_text += f" → '{temizleme_sonucu['cleaned'][:10]}...'"
        
        # Metni yaz
        cv2.putText(img_copy, display_text, (box['x'], box['y'] - 5),
                   font, font_scale, color, thickness)
    
    # Görselleştirme
    plt.figure(figsize=(15, 12))
    plt.imshow(cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB))
    plt.title(baslik)
    plt.axis('off')
    
    # Renk açıklaması ekle
    legend_text = f"""
    Renk Açıklaması:
    🔴 Kırmızı: Temizleme yapıldı
    🟡 Sarı: Yüksek güven (≥80%) - Değişmedi
    🟢 Yeşil: Değişmedi
    ⚫ Gri: Düşük güven (<80%)
    """
    plt.figtext(0.02, 0.02, legend_text, fontsize=10, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    plt.show()
    
    return img_copy

def detayli_temizleme_raporu(bounding_boxes):
    """
    Detaylı temizleme raporu oluşturur
    """
    print("\n📊 DETAYLI TEMİZLEME RAPORU")
    print("=" * 50)
    
    toplam_kelime = len(bounding_boxes)
    temizlenen_kelime = 0
    toplam_degisiklik = 0
    
    print(f"Toplam analiz edilen kelime: {toplam_kelime}")
    
    # Her kelime için temizleme yap ve istatistik topla
    for i, box in enumerate(bounding_boxes, 1):
        original_text = box['text']
        temizleme_sonucu = metin_temizle(original_text)
        
        if temizleme_sonucu['changed']:
            temizlenen_kelime += 1
            toplam_degisiklik += len(temizleme_sonucu['steps'])
            
            print(f"\n{i}. Kelime: '{original_text}'")
            print(f"   Güven: {box['conf']}%")
            print(f"   Temizlenmiş: '{temizleme_sonucu['cleaned']}'")
            print(f"   Yapılan değişiklikler:")
            for step in temizleme_sonucu['steps']:
                print(f"   - {step}")
    
    print(f"\n📈 İSTATİSTİKLER:")
    print(f"Temizlenen kelime sayısı: {temizlenen_kelime}/{toplam_kelime} ({temizlenen_kelime/toplam_kelime*100:.1f}%)")
    print(f"Toplam yapılan değişiklik: {toplam_degisiklik}")
    
    return {
        'toplam_kelime': toplam_kelime,
        'temizlenen_kelime': temizlenen_kelime,
        'toplam_degisiklik': toplam_degisiklik
    }

def sonuclari_json_kaydet(sonuclar, goruntu_boyutu):
    """
    Sonuçları JSON formatında kaydeder
    """
    print("\n💾 Sonuçlar JSON Dosyasına Kaydediliyor...")
    
    results_dir = "results"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        print(f"✅ {results_dir} klasörü oluşturuldu")
    
    json_data = {
        "görev": "07_ocr_temizleme",
        "açıklama": "OCR Sonuçlarını Temizleme (Regex ve String İşleme)",
        "tarih": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dosyalar": list(sonuclar.keys()),
        "istatistikler": sonuclar,
        "temizleme_fonksiyonlari": [
            "temizle_ozel_karakterler",
            "duzelt_karakter_karisikliklari", 
            "normalizasyon_boşluklar",
            "temizle_satir_sonu_karakterleri",
            "duzelt_turkce_karakterler"
        ]
    }
    
    json_dosya_yolu = os.path.join(results_dir, "07_ocr_temizleme_results.json")
    
    try:
        with open(json_dosya_yolu, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        
        print(f"✅ Sonuçlar başarıyla kaydedildi: {json_dosya_yolu}")
        print(f"📄 Dosya boyutu: {os.path.getsize(json_dosya_yolu)} bytes")
        
    except Exception as e:
        print(f"❌ JSON kaydetme hatası: {e}")

def main():
    """
    Ana fonksiyon - OCR temizleme uygulamasını çalıştırır
    """
    print("🧹 OCR SONUÇLARINI TEMİZLEME UYGULAMASI")
    print("=" * 60)
    
    # Belge görüntülerini yükle
    goruntuler = belge_goruntulerini_yukle()
    if not goruntuler:
        print("❌ Hiçbir görüntü yüklenemedi!")
        return
    
    print(f"\n✅ {len(goruntuler)} görüntü yüklendi")
    
    # Her görüntü için işlem yap
    sonuclar = {}
    
    for dosya_adi, goruntu in goruntuler.items():
        print(f"\n🔍 {dosya_adi} analiz ediliyor...")
        
        # OCR analizi yap
        data, anlamli_veriler = image_to_data_analizi(goruntu)
        
        # Bounding box verilerini hazırla
        bounding_boxes = bounding_box_verilerini_hazirla(anlamli_veriler)
        
        print(f"✅ {len(bounding_boxes)} kelime tespit edildi")
        
        # Bounding box'ları görselleştir
        print(f"🎨 {dosya_adi} için görselleştirme...")
        gorsellestirilmis_goruntu = bounding_box_gorsellestirme(
            goruntu, bounding_boxes, f"{dosya_adi} - OCR Temizleme"
        )
        
        # Detaylı rapor oluştur
        istatistikler = detayli_temizleme_raporu(bounding_boxes)
        sonuclar[dosya_adi] = istatistikler
    
    # Genel sonuçları JSON'a kaydet
    sonuclari_json_kaydet(sonuclar, (goruntu.shape[1], goruntu.shape[0]))
    
    print("\n" + "=" * 60)
    print("✅ OCR temizleme uygulaması tamamlandı!")
    print("📊 Sonuçlar JSON dosyasına kaydedildi")
    print("Bir sonraki adım: OCR Post-Processing ve Düzeltme")
    print("=" * 60)

if __name__ == "__main__":
    main() 