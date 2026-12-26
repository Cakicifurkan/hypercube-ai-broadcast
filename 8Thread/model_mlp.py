"""MLP modeli: 100 nöronlu tek gizli katmanı olan yapay sinir ağı."""
import time

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.neural_network import MLPClassifier


def train_mlp(X_train, X_test, y_train, y_test):
    print("[MLP] Eğitim başladı.")
    baslangic = time.perf_counter()

    model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    sure = round(time.perf_counter() - baslangic, 4)

    print(f"[MLP] Eğitim tamamlandı: {sure} saniye.")
    return {
        "model": "MLP",
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "training_time_sec": sure,
    }


if __name__ == "__main__":
    from model_vgg16 import prepare_data

    for anahtar, deger in train_mlp(*prepare_data()).items():
        print(f"{anahtar}: {deger}")
