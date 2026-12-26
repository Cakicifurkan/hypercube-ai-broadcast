"""VGG19 modeli. VGG16 ile aynı aile, 3 evrişim katmanı daha derin."""
import time

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG19


def _goruntuye_cevir(X):
    """64 özellikli satırları VGG'nin beklediği 32x32x3 görüntüye çevirir."""
    X = np.asarray(X).reshape(-1, 8, 8)
    X = np.repeat(np.repeat(X, 4, axis=1), 4, axis=2)
    return np.stack([X] * 3, axis=-1)


def train_vgg19(X_train, X_test, y_train, y_test, epochs=10, batch_size=32):
    print("[VGG19] Eğitim başladı.")
    baslangic = time.perf_counter()

    X_train_img = _goruntuye_cevir(X_train)
    X_test_img = _goruntuye_cevir(X_test)

    taban = VGG19(weights="imagenet", include_top=False, input_shape=(32, 32, 3))
    taban.trainable = False

    model = models.Sequential([
        taban,
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(X_train_img, y_train, epochs=epochs, batch_size=batch_size, verbose=0)

    y_pred = np.argmax(model.predict(X_test_img, verbose=0), axis=1)
    sure = round(time.perf_counter() - baslangic, 4)

    print(f"[VGG19] Eğitim tamamlandı: {sure} saniye.")
    return {
        "model": "VGG19",
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "training_time_sec": sure,
    }


if __name__ == "__main__":
    from model_vgg16 import prepare_data

    for anahtar, deger in train_vgg19(*prepare_data()).items():
        print(f"{anahtar}: {deger}")
