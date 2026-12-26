"""
Arayüz ile main.py arasındaki köprü. main.py'deki HypercubeSystem'den miras alır,
modelleri düğümlere atar ve arayüze durum bildirir. Küpün boyutu main.py'deki BOYUT'tur.
Dağıtım ve toplama sırası tamamen main.py'deki veri_dagit / sonuclari_topla'dan gelir.
"""
import contextlib
import importlib
import importlib.util
import io
import time
from datetime import datetime

import main
from veri_aktarim import KopyalayanKuyruk

DUGUM_SAYISI = 8

# Yeni model eklemek için: dosyayı bu klasöre koy, buraya bir satır ekle.
# (modül, fonksiyon, görünen ad)
KATALOG = [
    ("model_vgg16", "train_vgg16", "VGG16"),
    ("model_gboost", "train_gboost", "Gradient Boosting"),
    ("model_rf", "train_rf", "Random Forest"),
    ("model_svm", "train_svm", "SVM"),
    ("model_vgg19", "train_vgg19", "VGG19"),
    ("model_knn", "train_knn", "KNN"),
    ("model_logreg", "train_logreg", "Lojistik Regresyon"),
    ("model_mlp", "train_mlp", "MLP"),  # 5. modül sahibi yazacak
]
FONKSIYONLAR = {modul: fonksiyon for modul, fonksiyon, _ in KATALOG}
VARSAYILAN_ATAMA = [modul for modul, _, _ in KATALOG]


def main_hazir():
    """main.py 8 düğüme (BOYUT = 3) geçirildi mi?"""
    return main.THREAD_SAYISI == DUGUM_SAYISI


def karsilastirma_hazir():
    """performans_analizi.py eklendi mi?"""
    return model_hazir("performans_analizi")


def model_hazir(modul):
    importlib.invalidate_caches()
    return importlib.util.find_spec(modul) is not None


def atama_dogrula(atama):
    if not isinstance(atama, list) or sorted(map(str, atama)) != sorted(VARSAYILAN_ATAMA):
        raise ValueError("Her model tam olarak bir düğüme atanmalıdır.")


class _PlanKaydedici(main.HypercubeSystem):
    """Hiçbir şey çalıştırmadan main.py'nin gönderim sırasını kaydeder."""

    def __init__(self):
        super().__init__()
        self.adimlar = []

    def komutlari_gonder(self, gorevler):
        ciftler = [
            [kaynak, veri["hedef"]] for kaynak, _, veri in gorevler if "hedef" in veri
        ]
        if ciftler:
            self.adimlar.append(ciftler)


def iletisim_plani():
    """8 düğümlü gönderim sırası. main.py henüz 4 düğümlüyse de anlatım için hesaplanır."""
    plan = {}
    eski = main.BOYUT, main.THREAD_SAYISI
    main.BOYUT, main.THREAD_SAYISI = 3, DUGUM_SAYISI
    try:
        _plani_doldur(plan)
    finally:
        main.BOYUT, main.THREAD_SAYISI = eski
    return plan


def _plani_doldur(plan):
    with contextlib.redirect_stdout(io.StringIO()):
        for faz, metot, arg in (
            ("dagitim", "veri_dagit", [None]),
            ("toplama", "sonuclari_topla", []),
        ):
            kaydedici = _PlanKaydedici()
            getattr(kaydedici, metot)(*arg)
            plan[faz] = kaydedici.adimlar


class Hiperkup8(main.HypercubeSystem):
    def __init__(self, bildir=lambda **olay: None):
        super().__init__()
        self.bildir = bildir
        self.aktarimlar = []
        self.adim_sureleri = {"dagitim": [], "toplama": []}
        self.egitim_araliklari = {}
        self.model_hatalari = {}
        self.kuyruklar = [
            KopyalayanKuyruk(dugum, self.aktarimlar) for dugum in range(DUGUM_SAYISI)
        ]

    def komutlari_gonder(self, gorevler):
        islem = gorevler[0][1] if gorevler else None
        faz = {"VERI_GONDER": "dagitim", "SONUC_GONDER": "toplama"}.get(islem)
        if faz is None:
            return super().komutlari_gonder(gorevler)
        baslangic = time.perf_counter()
        super().komutlari_gonder(gorevler)
        self.adim_sureleri[faz].append(time.perf_counter() - baslangic)

    def modelleri_calistir(self):
        gorevler = [
            (dugum, "MODEL_CALISTIR", {})
            for dugum in range(DUGUM_SAYISI)
            if model_hazir(main.MODELLER[dugum][0])
        ]
        main.log_yaz(f"{len(gorevler)} model eşzamanlı olarak başlatılıyor.")
        self.egitim_basi = time.perf_counter()
        self.komutlari_gonder(gorevler)
        self.islem_sn = time.perf_counter() - self.egitim_basi
        main.log_yaz("Bütün model eğitimleri tamamlandı.")

    def model_calistir(self, dugum):
        self.bildir(dugum=dugum, durum="egitiliyor")
        baslangic = time.perf_counter() - self.egitim_basi
        try:
            super().model_calistir(dugum)
        except Exception as hata:  # Bir modelin hatası diğer düğümleri durdurmasın.
            self.model_hatalari[dugum] = f"{type(hata).__name__}: {hata}"
            main.log_yaz(f"{main.thread_adi(dugum)} HATA: {self.model_hatalari[dugum]}")
            self.bildir(dugum=dugum, durum="hata")
            return
        bitis = time.perf_counter() - self.egitim_basi
        self.egitim_araliklari[dugum] = [baslangic, bitis]
        self.bildir(dugum=dugum, durum="bitti")


def performans(sistem, atama, veri, seri, bildir):
    """Süreleri toplar. Seri karşılaştırma performans_analizi.karsilastir'dan gelir."""
    dagitim = sum(sistem.adim_sureleri["dagitim"])
    toplama = sum(sistem.adim_sureleri["toplama"])
    calisan = sorted(sistem.egitim_araliklari)
    olcum = {
        "t_iletisim": dagitim + toplama,
        "t_islem": sistem.islem_sn,
        "t_paralel": dagitim + toplama + sistem.islem_sn,
        "dugum_sayisi": len(calisan),
        "t_seri": None,
    }
    if seri and calisan and karsilastirma_hazir():
        bildir(faz="seri")
        gorevler = [
            (d, getattr(importlib.import_module(atama[d]), FONKSIYONLAR[atama[d]]))
            for d in calisan
        ]
        try:
            analiz = importlib.import_module("performans_analizi")
            sonuc = analiz.karsilastir(gorevler, veri, olcum["t_paralel"])
            olcum.update({
                "t_seri": float(sonuc["t_seri"]),
                "hizlanma": float(sonuc["hizlanma"]),
                "verimlilik": float(sonuc["verimlilik"]),
            })
        except Exception as hata:  # Eğitim sonuçları kaybolmasın.
            olcum["hata"] = f"{type(hata).__name__}: {hata}"
            main.log_yaz(f"Karşılaştırma HATA: {olcum['hata']}")
    return olcum


def calistir(atama, seri=True, bildir=lambda **olay: None):
    """Tüm akışı çalıştırır ve arayüzün gösterdiği sonuç sözlüğünü döndürür."""
    atama_dogrula(atama)
    if not main_hazir():
        raise RuntimeError("main.py henüz 8 düğüme geçirilmedi (BOYUT = 3 olmalı).")
    main.MODELLER = {d: (m, FONKSIYONLAR[m]) for d, m in enumerate(atama)}

    bildir(faz="hazirlik")
    veri = main.veri_yukle()
    # İçe aktarma süreleri ölçümlere karışmasın diye modüller baştan yüklenir.
    for modul in atama:
        if model_hazir(modul):
            importlib.import_module(modul)

    sistem = Hiperkup8(bildir)
    try:
        sistem.baslat()
        bildir(faz="dagitim")
        sistem.veri_dagit(veri)
        bildir(faz="egitim")
        sistem.modelleri_calistir()
        bildir(faz="toplama")
        sistem.sonuclari_topla()
    finally:
        sistem.kapat()

    olcum = performans(sistem, atama, veri, seri, bildir)
    toplanan = sistem.sonuclar[0]  # Yalnızca T1'de toplanan sonuçlar kullanılır.
    dugumler = []
    for dugum, modul in enumerate(atama):
        durum = "bitti" if modul in toplanan else (
            "hata" if dugum in sistem.model_hatalari else "eksik"
        )
        dugumler.append({
            "dugum": dugum,
            "modul": modul,
            "durum": durum,
            "hata": sistem.model_hatalari.get(dugum),
            "metrikler": {
                k: v for k, v in toplanan.get(modul, {}).items()
                if k in ("accuracy", "precision", "recall", "f1_score")
            },
            "aralik": sistem.egitim_araliklari.get(dugum),
        })

    return {
        "tarih": datetime.now().strftime("%d.%m.%Y %H:%M"),
        "atama": atama,
        "dugumler": dugumler,
        "aktarimlar": sistem.aktarimlar,
        "adim_sureleri": sistem.adim_sureleri,
        "performans": olcum,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(calistir(VARSAYILAN_ATAMA), ensure_ascii=False, indent=2))
