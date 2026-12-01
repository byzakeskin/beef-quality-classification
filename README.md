# Elektronik Burun Verileriyle Sığır Eti Tazeliğinin Sınıflandırılması

Düşük maliyetli gaz sensörlerinin (e-burun) ölçümlerinden sığır etinin tazelik sınıfını tahmin eden makine öğrenmesi modelleri.

## Problem ve Amaç

Etin bozulup bozulmadığı bugün çoğunlukla laboratuvarda bakteri sayımıyla (TVC) belirlenir; bu yöntem günler sürer ve maliyetlidir. Bu projede etten yayılan uçucu organik bileşikleri ölçen gaz sensörlerinin verisiyle etin tazelik sınıfı tahmin edilir. Amaç, gıda güvenliği için hızlı ve ucuz bir karar destek yöntemi önermektir.

## Veri Seti

- **Kaynak:** Surjith, S. ve Alex Raj, S. M. (2025). *e nose based Beef Quality Classification Dataset (4classes)* (Sürüm 1). Mendeley Data. https://doi.org/10.17632/n8mc3nspfn.1
- **Lisans:** CC BY 4.0
- **Dosya:** `data/beef-quality-4-classes.csv`
- **Ölçüm:** Taze et kapalı bir haznede ~29 saat izlenmiş, 5 saniyede bir ölçüm alınmıştır.
- **Girdiler:** 8 gaz sensörü (MQ2, MQ3, MQ4, MQ5, MQ135, MQ136, MQ137, MQ138), sıcaklık, nem
- **Hedef:** TVC (log10) değerine göre 4 sınıf

| Sınıf | Etiket | TVC (log10) | Satır sayısı | Oran |
|---|---|---|---|---|
| 1 | Mükemmel | < 3 | 2.940 | %14 |
| 2 | İyi | 3 – 4 | 2.268 | %11 |
| 3 | Kabul edilebilir | 4 – 5 | 2.292 | %11 |
| 4 | Bozuk | ≥ 5 | 13.315 | %64 |

## Yöntem

### Ön İşleme
Veri, modellemeden önce temizleme, özellik seçimi ve ölçekleme adımlarından geçirilir.

### Modeller
- **RBF çekirdekli SVM:** Doğrusal olmayan karar sınırlarını öğrenebilir.
- **Random Forest:** Sensörlerin önem sırasını da gösterir.
- **K-En Yakın Komşu (KNN):** Basit, mesafe tabanlı karşılaştırma modeli.

### Değerlendirme
- 10 katlı tabakalı K-Fold çapraz doğrulama, hiperparametre seçimi için `GridSearchCV`
- **Ana metrik:** Makro F1 (dengesiz sınıflarda her sınıfa eşit ağırlık verdiği için)
- Ek metrikler: doğruluk, kesinlik, duyarlılık
- Her model için 4×4 karmaşıklık matrisi; özellikle "Kabul edilebilir" ve "Bozuk" sınıflarının karışması incelenir.

## Klasör Yapısı

```
beef-quality-classification/
├── data/              # ham veri (değiştirilmez)
├── notebooks/         # keşifsel veri analizi
├── src/               # ön işleme, eğitim ve değerlendirme kodu
├── results/           # grafikler ve tablolar
├── requirements.txt   # gerekli kütüphaneler
└── README.md
```

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Sonuçlar

*Proje tamamlandığında eklenecek.*

## Lisans

Kod MIT lisansı ile paylaşılmıştır. Veri seti, orijinal yazarlarına ait olup CC BY 4.0 lisansına tabidir.
