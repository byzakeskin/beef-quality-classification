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
- 5 katlı, zaman bloklarına göre gruplanmış tabakalı çapraz doğrulama (`StratifiedGroupKFold`); hiperparametre seçimi için `GridSearchCV`
  - Ardışık ölçümler birbirine çok benzediğinden, rastgele bölme test skorlarını yapay olarak yükseltir. Bu yüzden 30 dakikalık bloklar ya tamamen eğitimde ya tamamen testte tutulur.
- **Ana metrik:** Makro F1 (dengesiz sınıflarda her sınıfa eşit ağırlık verdiği için)
- Ek metrikler: doğruluk, kesinlik, duyarlılık
- Her model için 4×4 karmaşıklık matrisi; özellikle "Kabul edilebilir" ve "Bozuk" sınıflarının karışması incelendi.

## Klasör Yapısı

```
beef-quality-classification/
├── data/              # ham veri
├── notebooks/         # keşifsel analiz ve modelleme adımları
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
Tüm sonuçları yeniden üretmek için:

```bash
python src/train.py
```

## Sonuçlar

### Model performansı

Blok tabanlı 5 katlı çapraz doğrulama, `GridSearchCV` ile seçilen en iyi parametreler:

| Model | En iyi parametreler | Makro F1 (ort. ± std) |
|---|---|---|
| SVM (RBF) | `C=1`, `gamma="scale"` | **0.904 ± 0.061** |
| Random Forest | `n_estimators=100`, `min_samples_leaf=5` | 0.893 ± 0.063 |
| KNN | `n_neighbors=5`, `weights="uniform"` | 0.894 ± 0.072 |

Üç modelin skorları katlar arası standart sapmanın içinde kaldığından aralarındaki fark istatistiksel olarak anlamlı değildir.

![Son modellerin karmaşıklık matrisleri](results/final-confusion-matrix-normalized.png)

### Bulgular

- **En zor sınıf "Kabul edilebilir".** İki komşu sınıf arasında kaldığı için en çok karışan sınıf. Hatalar çoğunlukla "Bozuk" yönündedir; bu, gıda güvenliği açısından ihtiyatlı taraftır.
- **Bozuk eti kaçırma oranı düşük.** Bozuk etin "Kabul edilebilir" sanılma oranı SVM'de %4,9, Random Forest'ta %4,3, KNN'de %2,3'tür. Taze et hiçbir modelde "Bozuk" olarak tahmin edilmemiştir (SVM'de ısınma sonrası ilk dakikalardaki %1,3 hariç).
- **Hatalar komşu sınıflar arasında.** Bozulma kademeli bir süreç olduğundan sınıf sınırlarına yakın ölçümler karışmaktadır.

### Sensör önem sırası

![Random Forest sensör önem sırası](results/feature-importance.png)

- **MQ-135** (amonyak/amin) toplam önemin yaklaşık üçte birini oluşturan en belirleyici sensördür.
- İlk beş sensör (MQ-135, MQ-4, MQ-136, MQ-5, MQ-138) toplam önemin ~%82'sini taşır; daha az sensörle düşük maliyetli bir cihaz tasarlanabilir.
- Sıcaklık ve nemin etkisi düşüktür; model kararını ortam koşullarına değil gaz ölçümlerine dayandırır.

### Sınırlılıklar

- Veri tek bir et örneği ve tek bir deneyden gelmektedir; farklı örneklere genellenebilirlik test edilmemiştir.
- Sınıf başına az sayıda zaman bloğu olduğundan skorların varyansı yüksektir (±0.06).
- Hiperparametreler değerlendirmede kullanılan katlarla seçildiğinden skorlar hafif iyimserdir; daha kesin ölçüm için iç içe çapraz doğrulama (nested CV) kullanılabilir.

## Lisans

Kod MIT lisansı ile paylaşılmıştır. Veri seti, orijinal yazarlarına ait olup CC BY 4.0 lisansına tabidir.
