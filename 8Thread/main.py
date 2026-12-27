import importlib
import importlib.util
import pickle
import queue
import threading
import time
from datetime import datetime

BOYUT = 3
THREAD_SAYISI = 2 ** BOYUT
VERI_MODULU = "model_vgg16"
VERI_FONKSIYONU = "prepare_data"

KATALOG = [
    ("model_vgg16", "train_vgg16", "VGG16"),
    ("model_gboost", "train_gboost", "Gradient Boosting"),
    ("model_rf", "train_rf", "Random Forest"),
    ("model_svm", "train_svm", "SVM"),
    ("model_vgg19", "train_vgg19", "VGG19"),
    ("model_knn", "train_knn", "KNN"),
    ("model_logreg", "train_logreg", "Lojistik Regresyon"),
    ("model_mlp", "train_mlp", "MLP"),
]
MODELLER = {i: (modul, fonksiyon) for i, (modul, fonksiyon, _) in enumerate(KATALOG)}
FONKSIYONLAR = {modul: fonksiyon for modul, fonksiyon, _ in KATALOG}
VARSAYILAN_ATAMA = [modul for modul, _, _ in KATALOG]
MODEL_ADLARI = {modul: ad for modul, _, ad in KATALOG}


def log_yaz(mesaj):
    print(f"[{datetime.now():%H:%M:%S}] {mesaj}", flush=True)


def thread_adi(dugum):
    return f"T{dugum + 1}"


def ikili_kod(dugum):
    return f"{dugum:0{BOYUT}b}"


def xor_komsusu(dugum, bit):
    return dugum ^ (1 << bit)


def model_hazir(modul):
    importlib.invalidate_caches()
    try:
        return importlib.util.find_spec(modul) is not None
    except (ImportError, ValueError):
        return False


def atama_dogrula(atama):
    if not isinstance(atama, list) or sorted(atama) != sorted(VARSAYILAN_ATAMA):
        raise ValueError("Her model tam olarak bir düğüme atanmalıdır.")


def iletisim_plani():
    dagitim = []
    maske = (1 << BOYUT) - 1
    for bit in range(BOYUT):
        maske ^= 1 << bit
        tur = []
        for kaynak in range(THREAD_SAYISI):
            if (kaynak & maske) == 0 and (kaynak & (1 << bit)) == 0:
                tur.append([kaynak, xor_komsusu(kaynak, bit)])
        dagitim.append(tur)

    toplama = []
    maske = 0
    for bit in reversed(range(BOYUT)):
        tur = []
        for kaynak in range(THREAD_SAYISI):
            if (kaynak & maske) == 0 and (kaynak & (1 << bit)) != 0:
                tur.append([kaynak, xor_komsusu(kaynak, bit)])
        toplama.append(tur)
        maske ^= 1 << bit
    return {"dagitim": dagitim, "toplama": toplama}


class HypercubeSystem:

    def __init__(self, bildir=None):
        self.kuyruklar = [queue.Queue() for _ in range(THREAD_SAYISI)]
        self.threadler = []
        self.veriler = [None] * THREAD_SAYISI
        self.sonuclar = [{} for _ in range(THREAD_SAYISI)]
        self.bildir = bildir or (lambda **olay: None)
        self.aktarimlar = []
        self.adim_sureleri = {"dagitim": [], "toplama": []}
        self.egitim_araliklari = {}
        self.model_hatalari = {}
        self.atama = VARSAYILAN_ATAMA.copy()
        self._aktarim_kilidi = threading.Lock()

    def baslat(self):
        for dugum in range(THREAD_SAYISI):
            thread = threading.Thread(
                target=self.thread_calistir,
                args=(dugum,),
                name=thread_adi(dugum),
                daemon=True,
            )
            thread.start()
            self.threadler.append(thread)
            komsular = [thread_adi(xor_komsusu(dugum, bit)) for bit in range(BOYUT)]
            log_yaz(f"{thread_adi(dugum)} ({ikili_kod(dugum)}) başlatıldı. Komşular: {', '.join(komsular)}")

    def _mesaj_gonder(self, hedef, mesaj):
        islem = mesaj.get("islem")
        if islem in ("VERI_AL", "SONUC_BIRLESTIR"):
            faz = "dagitim" if islem == "VERI_AL" else "toplama"
            baslangic = time.perf_counter()
            paket = pickle.dumps(mesaj["veri"], protocol=pickle.HIGHEST_PROTOCOL)
            paketleme_ms = (time.perf_counter() - baslangic) * 1000
            mesaj["veri"] = paket
            mesaj["_aktarim"] = {
                "faz": faz,
                "kaynak": int(threading.current_thread().name[1:]) - 1,
                "hedef": hedef,
                "bayt": len(paket),
                "paketleme_ms": paketleme_ms,
            }
        self.kuyruklar[hedef].put(mesaj)

    def _mesaji_ac(self, mesaj):
        if "_aktarim" not in mesaj:
            return
        baslangic = time.perf_counter()
        mesaj["veri"] = pickle.loads(mesaj["veri"])
        kayit = mesaj.pop("_aktarim")
        kayit["acma_ms"] = (time.perf_counter() - baslangic) * 1000
        kayit["sure_ms"] = kayit["paketleme_ms"] + kayit["acma_ms"]
        with self._aktarim_kilidi:
            self.aktarimlar.append(kayit)

    def thread_calistir(self, dugum):
        while True:
            mesaj = self.kuyruklar[dugum].get()
            if mesaj is None:
                self.kuyruklar[dugum].task_done()
                break
            try:
                self._mesaji_ac(mesaj)
                islem = mesaj["islem"]

                if islem == "VERI_BASLAT":
                    self.veriler[dugum] = mesaj["veri"]
                elif islem == "VERI_GONDER":
                    tamamlandi = threading.Event()
                    aktarim = {"islem": "VERI_AL", "veri": self.veriler[dugum], "tamamlandi": tamamlandi}
                    self._mesaj_gonder(mesaj["hedef"], aktarim)
                    tamamlandi.wait()
                    if "hata" in aktarim:
                        raise aktarim["hata"]
                    log_yaz(f"{thread_adi(dugum)} -> {thread_adi(mesaj['hedef'])}: Veri gönderildi.")
                elif islem == "VERI_AL":
                    self.veriler[dugum] = mesaj["veri"]
                    log_yaz(f"{thread_adi(dugum)} veriyi aldı.")
                elif islem == "MODEL_CALISTIR":
                    self.model_calistir(dugum)
                elif islem == "SONUC_GONDER":
                    tamamlandi = threading.Event()
                    aktarim = {
                        "islem": "SONUC_BIRLESTIR",
                        "veri": self.sonuclar[dugum].copy(),
                        "tamamlandi": tamamlandi,
                    }
                    self._mesaj_gonder(mesaj["hedef"], aktarim)
                    tamamlandi.wait()
                    if "hata" in aktarim:
                        raise aktarim["hata"]
                    log_yaz(f"{thread_adi(dugum)} -> {thread_adi(mesaj['hedef'])}: Sonuç gönderildi.")
                elif islem == "SONUC_BIRLESTIR":
                    self.sonuclar[dugum].update(mesaj["veri"])
                    log_yaz(f"{thread_adi(dugum)} sonuçları birleştirdi.")
            except Exception as hata:
                mesaj["hata"] = hata
            finally:
                if "tamamlandi" in mesaj:
                    mesaj["tamamlandi"].set()
                self.kuyruklar[dugum].task_done()

    def komutlari_gonder(self, gorevler):
        mesajlar = []
        for hedef, islem, veri in gorevler:
            mesaj = {"islem": islem, **veri, "tamamlandi": threading.Event()}
            self.kuyruklar[hedef].put(mesaj)
            mesajlar.append(mesaj)
        for mesaj in mesajlar:
            mesaj["tamamlandi"].wait()
        hatalar = [mesaj["hata"] for mesaj in mesajlar if "hata" in mesaj]
        if hatalar:
            raise RuntimeError(f"Thread işlemi başarısız: {hatalar[0]}") from hatalar[0]

    def veri_dagit(self, veri):
        self.komutlari_gonder([(0, "VERI_BASLAT", {"veri": veri})])
        maske = (1 << BOYUT) - 1
        for bit in range(BOYUT):
            maske ^= 1 << bit
            gorevler = []
            for kaynak in range(THREAD_SAYISI):
                if (kaynak & maske) == 0 and (kaynak & (1 << bit)) == 0:
                    gorevler.append((kaynak, "VERI_GONDER", {"hedef": xor_komsusu(kaynak, bit)}))
            baslangic = time.perf_counter()
            self.komutlari_gonder(gorevler)
            self.adim_sureleri["dagitim"].append(time.perf_counter() - baslangic)
        log_yaz("Veri dağıtımı üç aşamada tamamlandı.")

    def model_calistir(self, dugum):
        modul_adi, fonksiyon_adi = self.atama[dugum], FONKSIYONLAR[self.atama[dugum]]
        self.bildir(dugum=dugum, durum="egitiliyor")
        baslangic = time.perf_counter()
        try:
            modul = importlib.import_module(modul_adi)
            fonksiyon = getattr(modul, fonksiyon_adi)
            sonuc = fonksiyon(*self.veriler[dugum])
            if not isinstance(sonuc, dict):
                raise TypeError(f"{modul_adi}.{fonksiyon_adi} sözlük (dict) döndürmelidir.")
            sonuc.setdefault("training_time_sec", time.perf_counter() - baslangic)
            self.sonuclar[dugum][modul_adi] = sonuc
            self.egitim_araliklari[dugum] = [
                baslangic - self._egitim_baslangic,
                time.perf_counter() - self._egitim_baslangic,
            ]
            log_yaz(f"{thread_adi(dugum)} - {modul_adi} eğitimi tamamlandı.")
            self.bildir(dugum=dugum, durum="bitti")
        except Exception as hata:
            self.model_hatalari[dugum] = f"{type(hata).__name__}: {hata}"
            log_yaz(f"{thread_adi(dugum)} - {modul_adi} HATA: {self.model_hatalari[dugum]}")
            self.bildir(dugum=dugum, durum="hata")

    def modelleri_calistir(self):
        self._egitim_baslangic = time.perf_counter()
        gorevler = [(dugum, "MODEL_CALISTIR", {}) for dugum in range(THREAD_SAYISI)]
        log_yaz("Sekiz model eşzamanlı olarak başlatılıyor.")
        self.komutlari_gonder(gorevler)
        self.islem_sn = time.perf_counter() - self._egitim_baslangic
        log_yaz("Paralel model çalıştırma aşaması tamamlandı.")

    def sonuclari_topla(self):
        maske = 0
        for bit in reversed(range(BOYUT)):
            gorevler = []
            for kaynak in range(THREAD_SAYISI):
                if (kaynak & maske) == 0 and (kaynak & (1 << bit)) != 0:
                    gorevler.append((kaynak, "SONUC_GONDER", {"hedef": xor_komsusu(kaynak, bit)}))
            baslangic = time.perf_counter()
            self.komutlari_gonder(gorevler)
            self.adim_sureleri["toplama"].append(time.perf_counter() - baslangic)
            maske ^= 1 << bit
        log_yaz("Bütün sonuçlar üç aşamada T1 üzerinde toplandı.")

    def kapat(self):
        for kuyruk in self.kuyruklar:
            kuyruk.put(None)
        for thread in self.threadler:
            thread.join()
        log_yaz("Bütün threadler kapatıldı.")


def veri_yukle():
    modul = importlib.import_module(VERI_MODULU)
    fonksiyon = getattr(modul, VERI_FONKSIYONU)
    veri = fonksiyon()
    if not isinstance(veri, (tuple, list)) or len(veri) != 4:
        raise ValueError("Veri hazırlama fonksiyonu (X_train, X_test, y_train, y_test) döndürmelidir.")
    return tuple(veri)


def seri_modelleri_calistir(atama, veri, bildir=None):
    """Aynı veri ve modelleri tek iş parçacığında arka arkaya çalıştırır."""
    baslangic = time.perf_counter()
    for dugum, modul_adi in enumerate(atama):
        if bildir:
            bildir(faz="seri", dugum=dugum, durum="egitiliyor")
        modul = importlib.import_module(modul_adi)
        fonksiyon = getattr(modul, FONKSIYONLAR[modul_adi])
        fonksiyon(*veri)
        if bildir:
            bildir(dugum=dugum, durum="bitti")
    return time.perf_counter() - baslangic


def calistir(atama=None, seri=True, bildir=None):
    """Arayüz ve komut satırı için tüm deney akışını çalıştırır."""
    atama = list(atama or VARSAYILAN_ATAMA)
    atama_dogrula(atama)
    bildir = bildir or (lambda **olay: None)
    for modul in atama:
        if not model_hazir(modul):
            raise ImportError(f"Model dosyası bulunamadı: {modul}.py")

    bildir(faz="hazirlik")
    veri = veri_yukle()
    sistem = HypercubeSystem(bildir)
    sistem.atama = atama
    baslangic_toplam = time.perf_counter()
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

    t_iletisim = sum(sistem.adim_sureleri["dagitim"]) + sum(sistem.adim_sureleri["toplama"])
    t_islem = sistem.islem_sn
    t_paralel = t_iletisim + t_islem
    olcum = {
        "t_iletisim": t_iletisim,
        "t_islem": t_islem,
        "t_paralel": t_paralel,
        "t_seri": None,
        "hizlanma": None,
        "verimlilik": None,
        "dugum_sayisi": sum(1 for d in range(THREAD_SAYISI) if d not in sistem.model_hatalari),
    }

    if seri and not sistem.model_hatalari:
        bildir(faz="seri")
        try:
            t_seri = seri_modelleri_calistir(atama, veri, bildir)
            olcum["t_seri"] = t_seri
            olcum["hizlanma"] = t_seri / t_paralel if t_paralel > 0 else 0.0
            olcum["verimlilik"] = olcum["hizlanma"] / THREAD_SAYISI
        except Exception as hata:
            olcum["hata"] = f"{type(hata).__name__}: {hata}"
            log_yaz(f"Seri süre ölçümü başarısız: {olcum['hata']}")

    toplanan = sistem.sonuclar[0]
    dugumler = []
    for dugum, modul in enumerate(atama):
        sonuc = toplanan.get(modul, {})
        dugum_durumu = "bitti" if sonuc else ("hata" if dugum in sistem.model_hatalari else "eksik")
        dugumler.append({
            "dugum": dugum,
            "modul": modul,
            "durum": dugum_durumu,
            "hata": sistem.model_hatalari.get(dugum),
            "metrikler": {k: sonuc[k] for k in ("accuracy", "precision", "recall", "f1_score") if k in sonuc},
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


def main():
    sonuc = calistir(VARSAYILAN_ATAMA, seri=False)
    for dugum in sonuc["dugumler"]:
        print(dugum)
    print("Performans:", sonuc["performans"])


if __name__ == "__main__":
    main()
