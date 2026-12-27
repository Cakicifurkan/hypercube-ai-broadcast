# 8 Düğümlü Hiperküp (Q3): Broadcast ve Paralel Model Eğitimi

8 thread bir küpün köşelerine yerleşir. T1 veriyi 3 adımda herkese dağıtır, her thread kendi modelini
eğitir, sonuçlar 3 adımda ters yönde T1'de toplanır.

## Çalıştırma

```powershell
python arayuz.py
```

Tarayıcı kendiliğinden açılır (http://127.0.0.1:8008). İnternet gerekmez. Yeni bir bilgisayarda VGG16 ve VGG19
ağırlıkları ilk çalıştırmada bir kez indirilir. Gerekli paketler: `tensorflow`, `scikit-learn`, `numpy`.

- **İleri / Geri** düğmeleri veya klavyedeki sağ / sol ok: adımlar arasında gezer.
- **Model atama:** bir modeli başka düğümün üstüne sürükle, ikisi yer değiştirir.
- **Programı çalıştır:** gerçek eğitimi başlatır, bitince Sonuçlar açılır.
- Son sonuç `sonuclar/son_sonuc.json` dosyasında saklanır ve program açılınca yüklenir.

## Hangi dosya ne yapıyor?

| Dosya | Görevi |
|---|---|
| `main.py` | 8 thread'li hiperküp: kuyruklar, XOR komşuluğu, veri dağıtımı, eğitim, sonuç toplama ve paralel-seri karşılaştırması. Model listesi (`KATALOG`) burada |
| `model_vgg16.py` | Veri hazırlığı (`prepare_data`) ve VGG16 |
| `model_gboost.py` | Gradient Boosting |
| `model_rf.py` | Random Forest |
| `model_svm.py` | SVM |
| `model_vgg19.py` | VGG19 |
| `model_knn.py` | KNN |
| `model_logreg.py` | Lojistik Regresyon |
| `model_mlp.py` | MLP (yapay sinir ağı) |
| `arayuz.py` | Yerel web sunucusu, arayüzü `main.py`'ye bağlar |
| `arayuz/index.html` | Arayüzün kendisi |

Her model dosyası tek başına da çalıştırılıp denenebilir, örneğin `python model_knn.py`.
`python main.py` 8 düğümlü sistemi arayüzsüz çalıştırır, seri süreyi ölçmez.

## Akış

| Adım | Aktarımlar |
|---|---|
| Dağıtım 1 (sağdaki bit) | T1→T2 |
| Dağıtım 2 (ortadaki bit) | T1→T3, T2→T4 |
| Dağıtım 3 (soldaki bit) | T1→T5, T2→T6, T3→T7, T4→T8 |
| Eğitim | 8 model aynı anda |
| Toplama 1 | T5→T1, T6→T2, T7→T3, T8→T4 |
| Toplama 2 | T3→T1, T4→T2 |
| Toplama 3 | T2→T1 |

Gönderici ve alıcı, `main.py` içinde maske ve XOR işlemiyle hesaplanır. Veri her aktarımda byte dizisine
çevrilip alıcıda yeniden açılır, böylece her düğüm kendi bağımsız kopyasıyla çalışır.

## Ölçümler

- `T_paralel = T_iletişim + T_işlem`
- `T_iletişim`: dağıtım ve toplama adımlarının süresi
- `T_işlem`: modeller aynı anda çalışırken geçen süre, en yavaş model belirler
- `T_seri`: aynı modellerin tek tek çalıştırılma süresi
- `Hızlanma = T_seri / T_paralel`, `Verimlilik = Hızlanma / 8`

Bütün thread'ler aynı işlemciyi paylaşır. VGG ve Random Forest tek başına çalışırken de birden çok çekirdek
kullandığı için hızlanma 8 katına yaklaşmaz.
