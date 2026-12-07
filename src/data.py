"""Veri yükleme ve ön işleme."""
from pathlib import Path

import pandas as pd

VERI_YOLU = Path(__file__).resolve().parent.parent / "data" / "beef-quality-4-classes.csv"

OZELLIKLER = [
    "Temperature", "Humidity",
    "Mq-2", "Mq-3", "Mq-4", "Mq-5",
    "Mq-135", "Mq-136", "Mq-137", "Mq-138",
]
HEDEF = "class"
ISINMA_SURESI = 15   # dakika: sensörlerin kararlı ölçüm vermesi için geçen süre
BLOK_UZUNLUGU = 30   # dakika: blok tabanlı çapraz doğrulamadaki grup uzunluğu


def load_data(yol=VERI_YOLU):
    """Ham veriyi okuyup modellemeye hazır X, y ve grupları döndürür."""
    df = pd.read_csv(yol)
    df.columns = df.columns.str.strip()

    df = df[(df["Temperature"] > 0) & (df["Humidity"] > 0)]

    dakikalik = df.groupby("minutes").agg(
        {**{s: "mean" for s in OZELLIKLER}, HEDEF: "first"}
    )
    dakikalik = dakikalik[dakikalik.index > ISINMA_SURESI]

    X = dakikalik[OZELLIKLER]
    y = dakikalik[HEDEF]
    gruplar = dakikalik.index // BLOK_UZUNLUGU
    return X, y, gruplar


if __name__ == "__main__":
    X, y, gruplar = load_data()
    print("X:", X.shape)
    print("Sınıflar:", y.value_counts().sort_index().to_dict())
    print("Blok sayısı:", gruplar.nunique())