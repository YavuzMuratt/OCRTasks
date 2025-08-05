#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OCR Post-Processing ve Düzeltme
===============================

Bu script OCR çıktısını Levenshtein Distance, kelime sözlüğü ve
akıllı düzeltme algoritmaları ile gelişmiş post-processing yapar.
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
from difflib import SequenceMatcher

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

def levenshtein_distance(s1, s2):
    """
    İki string arasındaki Levenshtein mesafesini hesaplar
    """
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    
    if len(s2) == 0:
        return len(s1)
    
    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]

def turkce_kelime_sozlugu():
    """
    Türkçe kelime sözlüğü oluşturur
    """
    # Yaygın Türkçe kelimeler
    turkce_kelimeler = [
        # Ülke ve kurum isimleri
        "Türkiye", "Cumhuriyeti", "Kimlik", "Nüfus", "Cüzdanı", "Belgesi",
        "Ad", "Soyad", "Doğum", "Tarihi", "Yeri", "Uyruk", "Cinsiyet",
        
        # Yaygın isimler
        "Ahmet", "Mehmet", "Ali", "Ayşe", "Fatma", "Zeynep", "Mustafa",
        "Hasan", "Hüseyin", "İbrahim", "Osman", "Yusuf", "Murat", "Emre",
        "Can", "Deniz", "Burak", "Serkan", "Ömer", "Yılmaz", "Demir",
        "Kaya", "Çelik", "Şahin", "Özkan", "Arslan", "Doğan", "Kılıç",
        
        # Adres kelimeleri
        "Mahalle", "Sokak", "Cadde", "Bulvar", "Caddesi", "Sokağı",
        "Mahallesi", "İl", "İlçe", "Köy", "Kasaba", "Şehir", "Ülke",
        
        # Fiş/fatura kelimeleri
        "Fiş", "Fatura", "Tarih", "Saat", "Tutar", "KDV", "Toplam",
        "Ödeme", "Nakit", "Kredi", "Kartı", "Para", "Lira", "Kuruş",
        "Ürün", "Mal", "Hizmet", "Satış", "Alış", "İade", "İptal",
        
        # Diğer yaygın kelimeler
        "Evet", "Hayır", "Var", "Yok", "Büyük", "Küçük", "Yeni", "Eski",
        "Güzel", "Kötü", "İyi", "Kötü", "Uzun", "Kısa", "Geniş", "Dar"
    ]
    
    return set(turkce_kelimeler)

def tc_kimlik_no_kontrol(text):
    """
    TC Kimlik No formatını kontrol eder ve düzeltir
    """
    # Sadece rakamları al
    rakamlar = re.sub(r'[^0-9]', '', text)
    
    # 11 haneli mi kontrol et
    if len(rakamlar) == 11:
        return rakamlar
    elif len(rakamlar) > 11:
        return rakamlar[:11]
    else:
        return None

def tarih_format_kontrol(text):
    """
    Tarih formatını kontrol eder ve düzeltir
    """
    # DD/MM/YYYY formatını ara
    tarih_pattern = r'(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{2,4})'
    match = re.search(tarih_pattern, text)
    
    if match:
        gun, ay, yil = match.groups()
        
        # Yıl 2 haneliyse 4 haneye çevir
        if len(yil) == 2:
            yil = '20' + yil if int(yil) < 50 else '19' + yil
        
        return f"{gun.zfill(2)}/{ay.zfill(2)}/{yil}"
    
    return None

def akilli_metin_duzeltme(original_text):
    """
    Metni akıllı algoritmalarla düzeltir
    """
    turkce_sozluk = turkce_kelime_sozlugu()
    
    # 1. TC Kimlik No kontrolü
    tc_duzeltme = tc_kimlik_no_kontrol(original_text)
    if tc_duzeltme and tc_duzeltme != original_text:
        return {
            'original': original_text,
            'corrected': tc_duzeltme,
            'method': 'TC Kimlik No Formatı',
            'confidence': 95,
            'changed': True
        }
    
    # 2. Tarih format kontrolü
    tarih_duzeltme = tarih_format_kontrol(original_text)
    if tarih_duzeltme and tarih_duzeltme != original_text:
        return {
            'original': original_text,
            'corrected': tarih_duzeltme,
            'method': 'Tarih Formatı',
            'confidence': 90,
            'changed': True
        }
    
    # 3. Levenshtein Distance ile kelime düzeltme
    en_iyi_kelime = None
    en_iyi_mesafe = float('inf')
    en_iyi_benzerlik = 0
    
    for kelime in turkce_sozluk:
        mesafe = levenshtein_distance(original_text.lower(), kelime.lower())
        benzerlik = SequenceMatcher(None, original_text.lower(), kelime.lower()).ratio()
        
        # Mesafe 3'ten azsa ve benzerlik %70'den fazlaysa
        if mesafe <= 3 and benzerlik > 0.7:
            if mesafe < en_iyi_mesafe or (mesafe == en_iyi_mesafe and benzerlik > en_iyi_benzerlik):
                en_iyi_kelime = kelime
                en_iyi_mesafe = mesafe
                en_iyi_benzerlik = benzerlik
    
    if en_iyi_kelime and en_iyi_kelime != original_text:
        confidence = int(en_iyi_benzerlik * 100)
        return {
            'original': original_text,
            'corrected': en_iyi_kelime,
            'method': f'Levenshtein Distance (Mesafe: {en_iyi_mesafe})',
            'confidence': confidence,
            'changed': True
        }
    
    # 4. Karakter karışıklığı düzeltme (görev 7'den)
    karakter_duzeltmeleri = {
        'O': '0', 'l': '1', 'S': '5', 'B': '8', 'G': '6',
        '0': 'O', '1': 'l', '5': 'S', '8': 'B', '6': 'G'
    }
    
    duzeltilmis_text = original_text
    for old, new in karakter_duzeltmeleri.items():
        duzeltilmis_text = duzeltilmis_text.replace(old, new)
    
    if duzeltilmis_text != original_text:
        return {
            'original': original_text,
            'corrected': duzeltilmis_text,
            'method': 'Karakter Karışıklığı Düzeltme',
            'confidence': 80,
            'changed': True
        }
    
    # Hiçbir düzeltme yapılamadı
    return {
        'original': original_text,
        'corrected': original_text,
        'method': 'Düzeltme Gerekmedi',
        'confidence': 100,
        'changed': False
    }

def bounding_box_gorsellestirme(goruntu, bounding_boxes, baslik="OCR Post-Processing Karşılaştırması"):
    """
    Bounding box'ları post-processing öncesi/sonrası karşılaştırmalı görselleştirir
    """
    img_copy = goruntu.copy()
    
    # Farklı durumlar için farklı renkler
    colors = {
        'unchanged': (0, 255, 0),      # Yeşil - Değişmedi
        'tc_corrected': (255, 0, 0),   # Kırmızı - TC düzeltildi
        'date_corrected': (0, 0, 255), # Mavi - Tarih düzeltildi
        'word_corrected': (255, 255, 0), # Sarı - Kelime düzeltildi
        'char_corrected': (255, 0, 255), # Magenta - Karakter düzeltildi
        'high_conf': (0, 255, 255),    # Cyan - Yüksek güven
        'low_conf': (128, 128, 128)    # Gri - Düşük güven
    }
    
    # Her bounding box için post-processing yap
    for box in bounding_boxes:
        original_text = box['text']
        duzeltme_sonucu = akilli_metin_duzeltme(original_text)
        
        # Renk belirleme
        if duzeltme_sonucu['changed']:
            if 'TC Kimlik' in duzeltme_sonucu['method']:
                color = colors['tc_corrected']
            elif 'Tarih' in duzeltme_sonucu['method']:
                color = colors['date_corrected']
            elif 'Levenshtein' in duzeltme_sonucu['method']:
                color = colors['word_corrected']
            elif 'Karakter' in duzeltme_sonucu['method']:
                color = colors['char_corrected']
            else:
                color = colors['unchanged']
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
        if duzeltme_sonucu['changed']:
            display_text += f" → '{duzeltme_sonucu['corrected']}'"
            display_text += f" ({duzeltme_sonucu['confidence']}%)"
        
        # Metni birden fazla satıra böl
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.4
        thickness = 1
        
        # Metin boyutunu hesapla
        (text_width, text_height), baseline = cv2.getTextSize(display_text, font, font_scale, thickness)
        
        # Metin çok uzunsa kısalt
        if text_width > box['w']:
            display_text = f"'{original_text[:8]}...'"
            if duzeltme_sonucu['changed']:
                display_text += f" → '{duzeltme_sonucu['corrected'][:8]}...'"
        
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
    🔴 Kırmızı: TC Kimlik No düzeltildi
    🔵 Mavi: Tarih formatı düzeltildi
    🟡 Sarı: Kelime düzeltildi (Levenshtein)
    🟣 Magenta: Karakter düzeltildi
    🟢 Yeşil: Değişmedi
    🟡 Sarı: Yüksek güven (≥80%) - Değişmedi
    ⚫ Gri: Düşük güven (<80%)
    """
    plt.figtext(0.02, 0.02, legend_text, fontsize=10, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    plt.show()
    
    return img_copy

def detayli_post_processing_raporu(bounding_boxes):
    """
    Detaylı post-processing raporu oluşturur
    """
    print("\n📊 DETAYLI POST-PROCESSING RAPORU")
    print("=" * 50)
    
    toplam_kelime = len(bounding_boxes)
    duzeltilen_kelime = 0
    tc_duzeltmeleri = 0
    tarih_duzeltmeleri = 0
    kelime_duzeltmeleri = 0
    karakter_duzeltmeleri = 0
    
    print(f"Toplam analiz edilen kelime: {toplam_kelime}")
    
    # Her kelime için post-processing yap ve istatistik topla
    for i, box in enumerate(bounding_boxes, 1):
        original_text = box['text']
        duzeltme_sonucu = akilli_metin_duzeltme(original_text)
        
        if duzeltme_sonucu['changed']:
            duzeltilen_kelime += 1
            
            if 'TC Kimlik' in duzeltme_sonucu['method']:
                tc_duzeltmeleri += 1
            elif 'Tarih' in duzeltme_sonucu['method']:
                tarih_duzeltmeleri += 1
            elif 'Levenshtein' in duzeltme_sonucu['method']:
                kelime_duzeltmeleri += 1
            elif 'Karakter' in duzeltme_sonucu['method']:
                karakter_duzeltmeleri += 1
            
            print(f"\n{i}. Kelime: '{original_text}'")
            print(f"   Güven: {box['conf']}%")
            print(f"   Düzeltilmiş: '{duzeltme_sonucu['corrected']}'")
            print(f"   Yöntem: {duzeltme_sonucu['method']}")
            print(f"   Düzeltme Güveni: {duzeltme_sonucu['confidence']}%")
    
    print(f"\n📈 İSTATİSTİKLER:")
    print(f"Düzeltilen kelime sayısı: {duzeltilen_kelime}/{toplam_kelime} ({duzeltilen_kelime/toplam_kelime*100:.1f}%)")
    print(f"TC Kimlik No düzeltmeleri: {tc_duzeltmeleri}")
    print(f"Tarih formatı düzeltmeleri: {tarih_duzeltmeleri}")
    print(f"Kelime düzeltmeleri (Levenshtein): {kelime_duzeltmeleri}")
    print(f"Karakter düzeltmeleri: {karakter_duzeltmeleri}")
    
    return {
        'toplam_kelime': toplam_kelime,
        'duzeltilen_kelime': duzeltilen_kelime,
        'tc_duzeltmeleri': tc_duzeltmeleri,
        'tarih_duzeltmeleri': tarih_duzeltmeleri,
        'kelime_duzeltmeleri': kelime_duzeltmeleri,
        'karakter_duzeltmeleri': karakter_duzeltmeleri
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
        "görev": "08_ocr_post_processing",
        "açıklama": "OCR Post-Processing ve Düzeltme (Levenshtein Distance + Akıllı Algoritmalar)",
        "tarih": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dosyalar": list(sonuclar.keys()),
        "istatistikler": sonuclar,
        "kullanilan_algoritmalar": [
            "Levenshtein Distance",
            "TC Kimlik No Format Kontrolü",
            "Tarih Format Kontrolü",
            "Türkçe Kelime Sözlüğü",
            "Karakter Karışıklığı Düzeltme"
        ]
    }
    
    json_dosya_yolu = os.path.join(results_dir, "08_ocr_post_processing_results.json")
    
    try:
        with open(json_dosya_yolu, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        
        print(f"✅ Sonuçlar başarıyla kaydedildi: {json_dosya_yolu}")
        print(f"📄 Dosya boyutu: {os.path.getsize(json_dosya_yolu)} bytes")
        
    except Exception as e:
        print(f"❌ JSON kaydetme hatası: {e}")

def main():
    """
    Ana fonksiyon - OCR post-processing uygulamasını çalıştırır
    """
    print("🧠 OCR POST-PROCESSING VE DÜZELTME UYGULAMASI")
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
            goruntu, bounding_boxes, f"{dosya_adi} - OCR Post-Processing"
        )
        
        # Detaylı rapor oluştur
        istatistikler = detayli_post_processing_raporu(bounding_boxes)
        sonuclar[dosya_adi] = istatistikler
    
    # Genel sonuçları JSON'a kaydet
    sonuclari_json_kaydet(sonuclar, (goruntu.shape[1], goruntu.shape[0]))
    
    print("\n" + "=" * 60)
    print("✅ OCR post-processing uygulaması tamamlandı!")
    print("📊 Sonuçlar JSON dosyasına kaydedildi")
    print("Bir sonraki adım: OCR ile Alan Bazlı Veri Çıkarımı")
    print("=" * 60)

if __name__ == "__main__":
    main() 