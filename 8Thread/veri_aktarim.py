"""
3. EKSİĞİN ÇÖZÜMÜ: Düğümler arası gerçek veri kopyalama.

main.py veriyi kuyruğa koyarken yalnızca bellek referansı bırakır. Buradaki kuyruk,
main.py'yi değiştirmeden araya girer:
  - Gönderen thread veriyi byte dizisine paketler (put).
  - Alan thread byte dizisini açıp kendi bağımsız kopyasını oluşturur (get).
Böylece her düğümün kendi verisi olur ve iletişimin gerçek bir maliyeti ölçülür.
"""
import pickle
import queue
import threading
import time

TASIYAN_ISLEMLER = {"VERI_AL": "dagitim", "SONUC_BIRLESTIR": "toplama"}


class KopyalayanKuyruk(queue.Queue):
    def __init__(self, dugum, kayitlar):
        super().__init__()
        self.dugum = dugum
        self.kayitlar = kayitlar  # list.append thread-güvenlidir

    def put(self, mesaj, *args, **kwargs):
        if mesaj is not None and mesaj.get("islem") in TASIYAN_ISLEMLER:
            baslangic = time.perf_counter()
            paket = pickle.dumps(mesaj["veri"], protocol=pickle.HIGHEST_PROTOCOL)
            mesaj["veri"] = paket
            mesaj["_olcum"] = {
                "faz": TASIYAN_ISLEMLER[mesaj["islem"]],
                # Thread adları main.py'de T1..T8 olarak verilir.
                "kaynak": int(threading.current_thread().name[1:]) - 1,
                "hedef": self.dugum,
                "bayt": len(paket),
                "paketleme_ms": (time.perf_counter() - baslangic) * 1000,
            }
        super().put(mesaj, *args, **kwargs)

    def get(self, *args, **kwargs):
        mesaj = super().get(*args, **kwargs)
        if mesaj is not None and "_olcum" in mesaj:
            baslangic = time.perf_counter()
            mesaj["veri"] = pickle.loads(mesaj["veri"])
            olcum = mesaj.pop("_olcum")
            olcum["acma_ms"] = (time.perf_counter() - baslangic) * 1000
            olcum["sure_ms"] = olcum["paketleme_ms"] + olcum["acma_ms"]
            self.kayitlar.append(olcum)
        return mesaj
