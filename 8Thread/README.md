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
- Son başarılı sonuç `sonuclar/son_sonuc.json` dosyasında saklanır ve program açılınca yüklenir.

## Hangi dosya ne yapıyor?

| Dosya | Durum | Görevi |
|---|---|---|
| `main.py` | 5. modül, **8 düğüme geçişi (`BOYUT = 3`) sahibi yapacak** | Thread'ler, kuyruklar, XOR komşuluğu, dağıtım ve toplama sırası |
| `model_vgg16.py` | 1. modül, tek satır değişti (`verbose=0`) | `prepare_data` ile veri hazırlığı ve VGG16 |
| `model_gboost.py` | 2. modül, **değiştirilmedi** | Gradient Boosting |
| `model_rf.py` | 3. modül, **değiştirilmedi** | Random Forest |
| `model_svm.py` | 4. modül, **değiştirilmedi** | SVM |
| `model_vgg19.py` | yeni | VGG19 (ikinci ağır model) |
| `model_knn.py` | yeni | KNN |
| `model_logreg.py` | yeni | Lojistik Regresyon |
| `model_mlp.py` | **5. modül sahibi yazacak** | MLP, fonksiyon adı `train_mlp` |
| `hiperkup8.py` | yeni | Arayüz ile `main.py` arasındaki köprü, model listesi burada |
| `veri_aktarim.py` | yeni | Veriyi düğümler arasında gerçekten kopyalar ve süresini ölçer |
| `performans_analizi.py` | **5. modül sahibi yazacak** | Paralel-seri karşılaştırması: `karsilastir(gorevler, veri, t_paralel)` fonksiyonu `t_seri`, `hizlanma`, `verimlilik` alanlı bir sözlük döndürür. `gorevler`: `(düğüm, eğitim fonksiyonu)` listesi |
| `arayuz.py`, `arayuz/index.html` | yeni | Yerel sunucu ve arayüz |

5. modülün parçaları gelene kadar arayüz açılır ve adım adım anlatım çalışır, eksik parçalar "bekleniyor"
görünür. "Programı çalıştır" düğmesi `main.py` 8 düğüme geçince açılır.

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

Arayüz bu sırayı elle yazılmış bir listeden değil, `main.py`'deki `veri_dagit` ve `sonuclari_topla`
fonksiyonlarından okur.

## Ölçümler

- `T_paralel = T_iletişim + T_işlem`
- `T_iletişim`: dağıtım ve toplama adımlarının süresi
- `T_işlem`: modeller aynı anda çalışırken geçen süre, en yavaş model belirler
- `T_seri`: aynı modellerin tek tek çalıştırılma süresi
- `Hızlanma = T_seri / T_paralel`, `Verimlilik = Hızlanma / çalışan düğüm sayısı`

Bütün thread'ler aynı işlemciyi paylaşır. VGG ve Random Forest tek başına çalışırken de birden çok çekirdek
kullandığı için hızlanma 8 katına yaklaşmaz.
