# 8. model (MLP): 5. modül sahibi için

Senden beklenen tek yeni dosya: **`model_mlp.py`**. Bu klasöre koyduğunda sistem onu kendiliğinden bulur,
başka dosyada değişiklik gerekmez. Dosya gelene kadar T8 "model bekleniyor" görünür.

## Kurallar

1. Fonksiyonun adı ve parametreleri: `train_mlp(X_train, X_test, y_train, y_test)`
2. Bir sözlük (dict) döndürmeli ve şu alanlar bulunmalı:

| Alan | Değer |
|---|---|
| `accuracy`, `precision`, `recall`, `f1_score` | 0 ile 1 arasında `float` |
| `training_time_sec` | saniye, `float` |

3. Gelen veri: `X_train` (1437, 64), `X_test` (360, 64), değerler 0-1 arası. Etiketler 0-9.
4. Öneri: `sklearn.neural_network.MLPClassifier`. Ek kurulum istemez.

`model_knn.py` aynı biçimde yazılmış kısa bir örnektir.

## Senin main.py dosyan

`main.py` değiştirilmedi. 8 düğüme geçiş `hiperkup8.py` içinde, senin `HypercubeSystem` sınıfından miras
alınarak yapıldı. Dağıtım ve toplama senin kodunla çalışıyor.

- `sonuclari_topla`'yı değiştirmek istersen `main.py` içinde değiştir. Arayüzdeki oklar da buna göre değişir.
- `veri_dagit`, `sonuclari_topla`, `komutlari_gonder`, `model_calistir` adları ve thread adları (`T1`...`T8`)
  aynı kalmalı. `hiperkup8.py` ve `veri_aktarim.py` bunları kullanıyor.
- Paralel / seri süre karşılaştırması `performans_analizi.py`, gerçek veri kopyalama `veri_aktarim.py`
  içinde. Bunları ayrıca yazmana gerek yok.

## Deneme

```powershell
python arayuz.py
```
