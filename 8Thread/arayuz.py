"""Yerel web arayüzü. Çalıştırmak için: python arayuz.py"""

import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
for akis in (sys.stdout, sys.stderr):
    if hasattr(akis, "reconfigure"):
        akis.reconfigure(encoding="utf-8", errors="replace")

import main

KLASOR = Path(__file__).resolve().parent
SAYFA = KLASOR / "arayuz" / "index.html"
SONUC_DOSYASI = KLASOR / "sonuclar" / "son_sonuc.json"
PORT = int(os.environ.get("PORT", 8008))
kilit = threading.Lock()
durum = {
    "calisiyor": False,
    "faz": None,
    "dugum_durumlari": {},
    "hata": None,
    "sonuc": None,
    "sonuc_kayitli": False,
}


def kayitli_sonucu_yukle():
    try:
        durum["sonuc"] = json.loads(SONUC_DOSYASI.read_text(encoding="utf-8"))
        durum["sonuc_kayitli"] = True
    except FileNotFoundError:
        pass
    except (ValueError, OSError) as hata:
        print(f"Kayıtlı sonuç okunamadı: {hata}")


def bildir(faz=None, dugum=None, **olay):
    with kilit:
        if faz:
            durum["faz"] = faz
        if dugum is not None:
            durum["dugum_durumlari"][str(dugum)] = olay.get("durum")


def arka_planda_calistir(atama, seri):
    try:
        sonuc = main.calistir(atama, seri, bildir)
        metin = json.dumps(sonuc, ensure_ascii=False, indent=2, default=str)
        with kilit:
            durum["sonuc"] = json.loads(metin)
            durum["sonuc_kayitli"] = False
        SONUC_DOSYASI.parent.mkdir(parents=True, exist_ok=True)
        SONUC_DOSYASI.write_text(metin, encoding="utf-8")
    except Exception as hata:
        with kilit:
            durum["hata"] = f"{type(hata).__name__}: {hata}"
        print("Çalıştırma hatası:", durum["hata"])
    finally:
        with kilit:
            durum["calisiyor"] = False
            durum["faz"] = None


class Istek(BaseHTTPRequestHandler):
    def yanit(self, kod, govde, tur="application/json; charset=utf-8"):
        if not isinstance(govde, bytes):
            govde = json.dumps(govde, ensure_ascii=False).encode("utf-8")
        self.send_response(kod)
        self.send_header("Content-Type", tur)
        self.send_header("Content-Length", str(len(govde)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(govde)

    def do_GET(self):
        if self.path == "/":
            if not SAYFA.exists():
                return self.yanit(404, {"hata": "arayuz/index.html bulunamadı."})
            self.yanit(200, SAYFA.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/kurulum":
            self.yanit(200, {
                "plan": main.iletisim_plani(),
                "main_hazir": main.THREAD_SAYISI == 8,
                "karsilastirma_hazir": True,
                "varsayilan_atama": main.VARSAYILAN_ATAMA,
                "modeller": [
                    {"modul": modul, "ad": ad, "hazir": main.model_hazir(modul)}
                    for modul, _, ad in main.KATALOG
                ],
            })
        elif self.path == "/api/durum":
            with kilit:
                self.yanit(200, durum.copy())
        else:
            self.yanit(404, {"hata": "Bulunamadı"})

    def do_POST(self):
        if self.path != "/api/calistir":
            return self.yanit(404, {"hata": "Bulunamadı"})
        try:
            uzunluk = int(self.headers.get("Content-Length", 0))
            istek = json.loads(self.rfile.read(uzunluk))
            atama = istek["atama"]
            seri = bool(istek.get("seri", True))
            main.atama_dogrula(atama)
            eksikler = [modul for modul in atama if not main.model_hazir(modul)]
            if eksikler:
                raise ValueError("Eksik model dosyaları: " + ", ".join(eksikler))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as hata:
            return self.yanit(400, {"hata": str(hata)})

        with kilit:
            if durum["calisiyor"]:
                return self.yanit(409, {"hata": "Program zaten çalışıyor."})
            durum.update(calisiyor=True, faz="hazirlik", hata=None, dugum_durumlari={})
        threading.Thread(target=arka_planda_calistir, args=(atama, seri), daemon=True).start()
        self.yanit(202, {"tamam": True})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    kayitli_sonucu_yukle()
    sunucu = ThreadingHTTPServer(("127.0.0.1", PORT), Istek)
    adres = f"http://127.0.0.1:{PORT}"
    print(f"Arayüz hazır: {adres} (kapatmak için Ctrl+C)")
    if "--tarayici-acma" not in sys.argv:
        webbrowser.open(adres)
    try:
        sunucu.serve_forever()
    except KeyboardInterrupt:
        print("Kapatıldı.")
    finally:
        sunucu.server_close()
