
"""
OCR Nedir? - OCR Teknolojisi Temelleri
========================================

Bu script OCR (Optical Character Recognition) teknolojisinin ne olduğunu,
kullanım alanlarını ve çalışma prensibini açıklar.

OCR: Görsel olarak algılanan metinleri dijital metne dönüştürme teknolojisidir.
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

def ocr_nedir_aciklama():
    """
    OCR teknolojisinin temel açıklamasını yapar
    """
    print("=" * 60)
    print("OCR (OPTICAL CHARACTER RECOGNITION) NEDİR?")
    print("=" * 60)
    
    print("\n📖 OCR Tanımı:")
    print("OCR (Optical Character Recognition), görsel olarak algılanan")
    print("metinleri dijital metne dönüştürme teknolojisidir.")
    
    print("\n🔍 Çalışma Prensibi:")
    print("1. Görüntü yakalama ve ön işleme")
    print("2. Metin bölgesi tespiti")
    print("3. Karakter segmentasyonu")
    print("4. Karakter tanıma")
    print("5. Post-processing ve düzeltme")
    
    print("\n📋 Kullanım Alanları:")
    print("• Belge dijitalleştirme")
    print("• Kimlik kartı okuma")
    print("• Fatura ve fiş işleme")
    print("• Plaka tanıma")
    print("• Form otomasyonu")
    print("• Kitap ve dergi dijitalleştirme")
    print("• E-posta adresi okuma")
    print("• Barkod ve QR kod okuma")

def gercek_kimlik_goruntulerini_yukle():
    """
    Gerçek kimlik görüntülerini yükler ve gösterir
    """
    print("\n📄 Gerçek Kimlik Görüntüleri:")
    print("Aşağıda OCR ile okunabilecek gerçek kimlik görüntüleri gösterilmektedir.")
    
    # Görüntü dosyalarının yolları
    kimlik1_path = "images/kimlik1.jpg"
    kimlik2_path = "images/kimlik2.jpeg"
    
    # Görüntülerin var olup olmadığını kontrol et
    if not os.path.exists(kimlik1_path):
        print(f"❌ Hata: {kimlik1_path} dosyası bulunamadı!")
        return
    
    if not os.path.exists(kimlik2_path):
        print(f"❌ Hata: {kimlik2_path} dosyası bulunamadı!")
        return
    
    # Görüntüleri yükle
    try:
        kimlik1 = cv2.imread(kimlik1_path)
        kimlik2 = cv2.imread(kimlik2_path)
        
        # BGR'den RGB'ye dönüştür (matplotlib için)
        kimlik1_rgb = cv2.cvtColor(kimlik1, cv2.COLOR_BGR2RGB)
        kimlik2_rgb = cv2.cvtColor(kimlik2, cv2.COLOR_BGR2RGB)
        
        # Görselleştirme
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 8))
        
        # Kimlik 1
        ax1.imshow(kimlik1_rgb)
        ax1.set_title('Kimlik Görüntüsü 1', fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        # Kimlik 2
        ax2.imshow(kimlik2_rgb)
        ax2.set_title('Kimlik Görüntüsü 2', fontsize=14, fontweight='bold')
        ax2.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        print("\n✅ Bu gerçek kimlik görüntülerindeki metinler OCR teknolojisi ile dijital metne dönüştürülebilir.")
        print("Örneğin:")
        print("• Kimlik numarası")
        print("• Ad soyad bilgileri")
        print("• Doğum tarihi ve yeri")
        print("• Seri numarası")
        print("• Diğer kimlik bilgileri")
        
        # Görüntü bilgilerini göster
        print(f"\n📊 Görüntü Bilgileri:")
        print(f"Kimlik 1: {kimlik1.shape[1]}x{kimlik1.shape[0]} piksel")
        print(f"Kimlik 2: {kimlik2.shape[1]}x{kimlik2.shape[0]} piksel")
        
    except Exception as e:
        print(f"❌ Görüntü yükleme hatası: {e}")

def ocr_avantajlari():
    """
    OCR teknolojisinin avantajlarını listeler
    """
    print("\n🚀 OCR Teknolojisinin Avantajları:")
    print("• Manuel veri girişine göre çok daha hızlı")
    print("• İnsan hatası riskini minimize eder")
    print("• Büyük miktarda belgeyi otomatik işleyebilir")
    print("• Maliyet tasarrufu sağlar")
    print("• Veri güvenliği artırır")
    print("• Arama ve indeksleme kolaylığı")
    print("• Arşivleme ve depolama verimliliği")

def ocr_zorluklari():
    """
    OCR teknolojisinin karşılaştığı zorlukları açıklar
    """
    print("\n⚠️ OCR Teknolojisinin Zorlukları:")
    print("• Düşük kaliteli görüntülerde hata oranı yüksek")
    print("• El yazısı tanıma zorluğu")
    print("• Farklı fontlar ve dillerde performans değişkenliği")
    print("• Karmaşık düzenli belgelerde zorluk")
    print("• Gürültülü görüntülerde yanlış tanıma")
    print("• Özel karakterler ve sembollerde zorluk")

def gercek_ornek_analizi():
    """
    Gerçek kimlik görüntülerinin OCR analizini açıklar
    """
    print("\n🔍 Gerçek Kimlik Görüntülerinin OCR Analizi:")
    print("Bu kimlik görüntülerinde OCR ile çıkarılabilecek bilgiler:")
    
    print("\n📋 Kimlik 1'de Tespit Edilebilecek Alanlar:")
    print("• T.C. Kimlik Numarası")
    print("• Ad Soyad")
    print("• Baba Adı")
    print("• Anne Adı")
    print("• Doğum Yeri")
    print("• Doğum Tarihi")
    print("• Medeni Hal")
    print("• Dini")
    print("• Seri No")
    print("• Veriliş Nedeni")
    print("• Veriliş Tarihi")
    print("• Veren Makam")
    
    print("\n📋 Kimlik 2'de Tespit Edilebilecek Alanlar:")
    print("• T.C. Kimlik Numarası")
    print("• Ad Soyad")
    print("• Baba Adı")
    print("• Anne Adı")
    print("• Doğum Yeri")
    print("• Doğum Tarihi")
    print("• Medeni Hal")
    print("• Dini")
    print("• Seri No")
    print("• Veriliş Nedeni")
    print("• Veriliş Tarihi")
    print("• Veren Makam")
    
    print("\n🎯 OCR Süreci:")
    print("1. Görüntü ön işleme (gürültü azaltma, kontrast artırma)")
    print("2. Metin bölgelerinin tespiti")
    print("3. Her bölgenin ayrı ayrı OCR ile okunması")
    print("4. Sonuçların doğrulanması ve temizlenmesi")
    print("5. Yapılandırılmış veri formatına dönüştürme")

def main():
    """
    Ana fonksiyon - OCR nedir konusunu kapsamlı şekilde açıklar
    """
    print("OCR TEKNOLOJİSİ ÖĞRENME MODÜLÜ")
    print("=" * 50)
    
    # OCR açıklaması
    ocr_nedir_aciklama()
    
    # Avantajlar
    ocr_avantajlari()
    
    # Zorluklar
    ocr_zorluklari()
    
    # Gerçek kimlik görüntülerini göster
    gercek_kimlik_goruntulerini_yukle()
    
    # Gerçek örnek analizi
    gercek_ornek_analizi()
    
    print("\n" + "=" * 60)
    print("✅ OCR Nedir? modülü tamamlandı!")
    print("Bir sonraki adım: Tesseract OCR Kurulumu ve Kullanımı")
    print("=" * 60)

if __name__ == "__main__":
    main() 