"""Modelleri ayarlar, değerlendirir ve sonuçları results/ klasörüne yazar."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # grafikleri pencere açmadan dosyaya kaydetmek için
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import load_data

SONUC_KLASORU = Path(__file__).resolve().parent.parent / "results"
SINIF_ADLARI = ["Mükemmel", "İyi", "Kabul edilebilir", "Bozuk"]
RASTGELE = 42
KAT_SAYISI = 5

AYARLAR = {
    "SVM": (
        SVC(class_weight="balanced", random_state=RASTGELE),
        {"model__C": [0.1, 1, 10, 100],
         "model__gamma": ["scale", 0.01, 0.1, 1]},
    ),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", random_state=RASTGELE, n_jobs=-1),
        {"model__n_estimators": [100, 300],
         "model__max_depth": [None, 5, 10],
         "model__min_samples_leaf": [1, 5]},
    ),
    "KNN": (
        KNeighborsClassifier(),
        {"model__n_neighbors": [3, 5, 11, 21, 31],
         "model__weights": ["uniform", "distance"]},
    ),
}


def ayarla(X, y, gruplar, cv):
    """Her model için GridSearchCV çalıştırır; en iyi modelleri ve özet tabloyu döndürür."""
    en_iyiler, ozet = {}, []
    for ad, (model, grid) in AYARLAR.items():
        pipe = Pipeline([("olcekle", StandardScaler()), ("model", model)])
        arama = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        arama.fit(X, y, groups=gruplar)
        en_iyiler[ad] = arama.best_estimator_
        std = pd.DataFrame(arama.cv_results_).loc[arama.best_index_, "std_test_score"]
        ozet.append({
            "model": ad,
            "en_iyi_parametreler": arama.best_params_,
            "makro_f1_ort": round(arama.best_score_, 4),
            "makro_f1_std": round(std, 4),
        })
        print(f"{ad:14s} makro F1 = {arama.best_score_:.4f} ± {std:.4f}  {arama.best_params_}")
    return en_iyiler, pd.DataFrame(ozet)


def degerlendir(en_iyiler, X, y, gruplar, cv):
    """Blok CV tahminleriyle sınıf raporlarını yazdırır ve karmaşıklık matrislerini kaydeder."""
    fig, axes = plt.subplots(1, len(en_iyiler), figsize=(16, 5))
    for ax, (ad, model) in zip(axes, en_iyiler.items()):
        tahmin = cross_val_predict(model, X, y, cv=cv, groups=gruplar, n_jobs=-1)
        print(f"\n===== {ad} =====  makro F1 = {f1_score(y, tahmin, average='macro'):.4f}")
        print(classification_report(y, tahmin, target_names=SINIF_ADLARI, digits=3))
        ConfusionMatrixDisplay.from_predictions(
            y, tahmin, display_labels=SINIF_ADLARI,
            normalize="true", values_format=".3f",
            ax=ax, colorbar=False, xticks_rotation=30)
        ax.set_title(ad)
    fig.tight_layout()
    fig.savefig(SONUC_KLASORU / "final-confusion-matrix-normalized.png", dpi=150)
    plt.close(fig)


def onem_sirasi(rf_pipeline, X, y):
    """Random Forest'ı tüm veriyle eğitip sensör önem grafiğini kaydeder."""
    rf_pipeline.fit(X, y)
    onem = pd.Series(
        rf_pipeline.named_steps["model"].feature_importances_, index=X.columns
    ).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(onem.index, onem.values)
    ax.set_xlabel("Önem (ortalama safsızlık azalması)")
    ax.set_title("Random Forest — sensör önem sırası")
    fig.tight_layout()
    fig.savefig(SONUC_KLASORU / "feature-importance.png", dpi=150)
    plt.close(fig)
    print("\nSensör önem sırası:")
    print(onem.sort_values(ascending=False).round(3).to_string())


def main():
    SONUC_KLASORU.mkdir(exist_ok=True)
    X, y, gruplar = load_data()
    cv = StratifiedGroupKFold(n_splits=KAT_SAYISI, shuffle=True, random_state=RASTGELE)

    print("Hiperparametre araması...")
    en_iyiler, ozet = ayarla(X, y, gruplar, cv)
    ozet.to_csv(SONUC_KLASORU / "model-scores.csv", index=False)

    degerlendir(en_iyiler, X, y, gruplar, cv)
    onem_sirasi(en_iyiler["Random Forest"], X, y)
    print(f"\nSonuçlar kaydedildi: {SONUC_KLASORU}")


if __name__ == "__main__":
    main()