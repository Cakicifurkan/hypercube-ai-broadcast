"""Lojistik Regresyon modeli: sınıfları doğrusal sınırlarla ayıran hızlı temel model."""
import time

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression


def train_logreg(X_train, X_test, y_train, y_test):
    print("[Lojistik Regresyon] Eğitim başladı.")
    baslangic = time.perf_counter()

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    sure = round(time.perf_counter() - baslangic, 4)

    print(f"[Lojistik Regresyon] Eğitim tamamlandı: {sure} saniye.")
    return {
        "model": "Lojistik Regresyon",
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "training_time_sec": sure,
    }


if __name__ == "__main__":
    from model_vgg16 import prepare_data

    for anahtar, deger in train_logreg(*prepare_data()).items():
        print(f"{anahtar}: {deger}")
