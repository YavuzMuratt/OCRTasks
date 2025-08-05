#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OCR + Bounding Box Görselleştirme
==================================

Bu script pytesseract.image_to_data kullanarak OCR ile tespit edilen
metinlerin kutularla işaretlenerek görüntüye bastırılmasını sağlar.
"""

import cv2
import numpy as np
import pytesseract
import matplotlib.pyplot as plt
import pandas as pd
import os
import json
from datetime import datetime

def belge_goruntusunu_yukle():
    """
    Belge görüntüsünü yükler
    """
    print("📄 Belge Görüntüsü Yükleniyor...")
    belge_path = "images/belge1.jpg"
    
    if not os.path.exists(belge_path):
        print(f"❌ Hata: {belge_path} dosyası bulunamadı!")
        return None
    
    try:
        goruntu = cv2.imread(belge_path)
        print(f"✅ Belge yüklendi: {goruntu.shape[1]}x{goruntu.shape[0]} piksel")
        return goruntu
    except Exception as e:
        print(f"❌ Belge yükleme hatası: {e}")
        return None

def image_to_data_analizi(goruntu):
    """
    pytesseract.image_to_data ile detaylı OCR analizi yapar
    """
    print("\n🔍 image_to_data Analizi Yapılıyor...")
    
    # Görüntüyü griye çevir
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    
    # image_to_data kullanarak detaylı bilgi al
    data = pytesseract.image_to_data(gri, lang='tur', output_type=pytesseract.Output.DATAFRAME)
    
    print(f"✅ Tespit edilen toplam öğe sayısı: {len(data)}")
    
    # Sadece anlamlı metinleri filtrele (conf > 0)
    anlamli_veriler = data[data['conf'] > 0]
    print(f"✅ Anlamlı metin sayısı: {len(anlamli_veriler)}")
    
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

def bounding_box_gorsellestirme(goruntu, bounding_boxes, baslik="Bounding Box Görselleştirme"):
    """
    Bounding box'ları görselleştirir
    """
    img_copy = goruntu.copy()
    
    # Farklı güven seviyeleri için farklı renkler
    colors = {
        'high': (0, 255, 0),    # Yeşil - Yüksek güven
        'medium': (255, 255, 0), # Sarı - Orta güven
        'low': (0, 0, 255)      # Kırmızı - Düşük güven
    }
    
    # Güven seviyelerine göre grupla
    high_conf = []
    medium_conf = []
    low_conf = []
    
    for box in bounding_boxes:
        if box['conf'] >= 80:
            high_conf.append(box)
        elif box['conf'] >= 50:
            medium_conf.append(box)
        else:
            low_conf.append(box)
    
    # Yüksek güvenli kutuları çiz
    for box in high_conf:
        cv2.rectangle(img_copy, (box['x'], box['y']), 
                     (box['x'] + box['w'], box['y'] + box['h']), 
                     colors['high'], 2)
        # Metni kutunun üzerine yaz
        cv2.putText(img_copy, box['text'], (box['x'], box['y'] - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['high'], 1)
    
    # Orta güvenli kutuları çiz
    for box in medium_conf:
        cv2.rectangle(img_copy, (box['x'], box['y']), 
                     (box['x'] + box['w'], box['y'] + box['h']), 
                     colors['medium'], 2)
        cv2.putText(img_copy, box['text'], (box['x'], box['y'] - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['medium'], 1)
    
    # Düşük güvenli kutuları çiz
    for box in low_conf:
        cv2.rectangle(img_copy, (box['x'], box['y']), 
                     (box['x'] + box['w'], box['y'] + box['h']), 
                     colors['low'], 2)
        cv2.putText(img_copy, box['text'], (box['x'], box['y'] - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['low'], 1)
    
    # Görselleştirme
    plt.figure(figsize=(15, 12))
    plt.imshow(cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB))
    plt.title(baslik)
    plt.axis('off')
    
    # Renk açıklaması ekle
    legend_text = f"""
    Renk Açıklaması:
    🟢 Yeşil: Yüksek güven (≥80%) - {len(high_conf)} kelime
    🟡 Sarı: Orta güven (50-79%) - {len(medium_conf)} kelime  
    🔴 Kırmızı: Düşük güven (<50%) - {len(low_conf)} kelime
    """
    plt.figtext(0.02, 0.02, legend_text, fontsize=10, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    plt.show()
    
    return img_copy

def detayli_analiz_raporu(bounding_boxes):
    """
    Detaylı analiz raporu oluşturur
    """
    print("\n📊 DETAYLI ANALİZ RAPORU")
    print("=" * 50)
    
    # Güven seviyelerine göre istatistikler
    conf_levels = {
        'yuksek': [box for box in bounding_boxes if box['conf'] >= 80],
        'orta': [box for box in bounding_boxes if 50 <= box['conf'] < 80],
        'dusuk': [box for box in bounding_boxes if box['conf'] < 50]
    }
    
    print(f"Toplam tespit edilen kelime: {len(bounding_boxes)}")
    print(f"Yüksek güvenli (≥80%): {len(conf_levels['yuksek'])}")
    print(f"Orta güvenli (50-79%): {len(conf_levels['orta'])}")
    print(f"Düşük güvenli (<50%): {len(conf_levels['dusuk'])}")
    
    # Ortalama güven skoru
    if bounding_boxes:
        avg_conf = sum(box['conf'] for box in bounding_boxes) / len(bounding_boxes)
        print(f"Ortalama güven skoru: {avg_conf:.2f}%")
    
    # En yüksek güvenli kelimeler
    print("\n🏆 En Yüksek Güvenli Kelimeler:")
    sorted_by_conf = sorted(bounding_boxes, key=lambda x: x['conf'], reverse=True)
    for i, box in enumerate(sorted_by_conf[:10], 1):
        print(f"{i}. '{box['text']}' - Güven: {box['conf']}%")
    
    # En uzun kelimeler
    print("\n📏 En Uzun Kelimeler:")
    sorted_by_length = sorted(bounding_boxes, key=lambda x: len(x['text']), reverse=True)
    for i, box in enumerate(sorted_by_length[:10], 1):
        print(f"{i}. '{box['text']}' - Uzunluk: {len(box['text'])} karakter")
    
    return conf_levels

def sonuclari_json_kaydet(bounding_boxes, conf_levels, goruntu_boyutu):
    """
    Sonuçları JSON formatında kaydeder
    """
    print("\n💾 Sonuçlar JSON Dosyasına Kaydediliyor...")
    
    results_dir = "results"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        print(f"✅ {results_dir} klasörü oluşturuldu")
    
    # İstatistikler
    stats = {
        'toplam_kelime': len(bounding_boxes),
        'yuksek_guvenli': len(conf_levels['yuksek']),
        'orta_guvenli': len(conf_levels['orta']),
        'dusuk_guvenli': len(conf_levels['dusuk']),
        'ortalama_guven': sum(box['conf'] for box in bounding_boxes) / len(bounding_boxes) if bounding_boxes else 0
    }
    
    json_data = {
        "görev": "05_bounding_box",
        "açıklama": "OCR + Bounding Box Görselleştirme (pytesseract.image_to_data)",
        "tarih": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dosya": "images/belge1.jpg",
        "goruntu_boyutu": f"{goruntu_boyutu[0]}x{goruntu_boyutu[1]}",
        "istatistikler": stats,
        "bounding_boxes": bounding_boxes
    }
    
    json_dosya_yolu = os.path.join(results_dir, "05_bounding_box_results.json")
    
    try:
        with open(json_dosya_yolu, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        
        print(f"✅ Sonuçlar başarıyla kaydedildi: {json_dosya_yolu}")
        print(f"📄 Dosya boyutu: {os.path.getsize(json_dosya_yolu)} bytes")
        
    except Exception as e:
        print(f"❌ JSON kaydetme hatası: {e}")

def main():
    """
    Ana fonksiyon - Bounding box görselleştirme uygulamasını çalıştırır
    """
    print("🔍 OCR + BOUNDING BOX GÖRSELLEŞTİRME UYGULAMASI")
    print("=" * 60)
    
    # Belge görüntüsünü yükle
    goruntu = belge_goruntusunu_yukle()
    if goruntu is None:
        return
    
    # image_to_data analizi yap
    data, anlamli_veriler = image_to_data_analizi(goruntu)
    
    # Bounding box verilerini hazırla
    bounding_boxes = bounding_box_verilerini_hazirla(anlamli_veriler)
    
    print(f"\n✅ Bounding box verileri hazırlandı: {len(bounding_boxes)} kelime")
    
    # Bounding box'ları görselleştir
    print("\n🎨 Bounding Box Görselleştirme...")
    gorsellestirilmis_goruntu = bounding_box_gorsellestirme(goruntu, bounding_boxes)
    
    # Detaylı analiz raporu
    conf_levels = detayli_analiz_raporu(bounding_boxes)
    
    # Sonuçları JSON'a kaydet
    sonuclari_json_kaydet(bounding_boxes, conf_levels, (goruntu.shape[1], goruntu.shape[0]))
    
    print("\n" + "=" * 60)
    print("✅ Bounding box görselleştirme uygulaması tamamlandı!")
    print("📊 Sonuçlar JSON dosyasına kaydedildi")
    print("Bir sonraki adım: OCR ile Türkçe Metin Tanıma")
    print("=" * 60)

if __name__ == "__main__":
    main() 