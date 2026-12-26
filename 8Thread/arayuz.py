"""
Arayüzü başlatır:  python arayuz.py
Yalnızca bu bilgisayardan erişilir (127.0.0.1), internet gerektirmez.
"""
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
for akis in (sys.stdout, sys.stderr):
    akis.reconfigure(encoding="utf-8", errors="replace")

import hiperkup8

KLASOR = Path(__file__).resolve().parent
SAYFA = KLASOR / "arayuz" / "index.html"
SONUC_DOSYASI = KLASOR / "sonuclar" / "son_sonuc.json"
PORT = int(os.environ.get("PORT", 8008))

kilit = threading.Lock()
durum = {
    "calisiyor": False,
    "faz": None,
    "seri_dugum": None,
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
    except ValueError as hata:
        print(f"Kayıtlı sonuç okunamadı: {hata}")


def bildir(faz=None, dugum=None, seri_dugum=None, **olay):
    with kilit:
        if faz:
            durum["faz"] = faz
        if dugum is not None:
            durum["dugum_durumlari"][dugum] = olay.get("durum")
        if seri_dugum is not None:
            durum["seri_dugum"] = seri_dugum


def arka_planda_calistir(atama, seri):
    try:
        # JSON'dan geçirmek, canlı ve kayıtlı sonucun aynı biçimde olmasını sağlar.
        metin = json.dumps(hiperkup8.calistir(atama, seri, bildir), ensure_ascii=False, indent=2)
        sonuc = json.loads(metin)
        with kilit:
            durum["sonuc"] = sonuc
            durum["sonuc_kayitli"] = False
        # Yedek olarak yalnızca hatasız ve seri ölçümü olan sonuç saklanır.
        if seri and all(d["durum"] != "hata" for d in sonuc["dugumler"]):
            SONUC_DOSYASI.parent.mkdir(exist_ok=True)
            SONUC_DOSYASI.write_text(metin, encoding="utf-8")
    except Exception as hata:
        with kilit:
            durum["hata"] = f"{type(hata).__name__}: {hata}"
        print("Çalıştırma hatası:", durum["hata"])
    finally:
        with kilit:
            durum["calisiyor"] = False
            durum["faz"] = None
            durum["seri_dugum"] = None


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
            self.yanit(200, SAYFA.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/kurulum":
            self.yanit(200, {
                "plan": hiperkup8.iletisim_plani(),
                "varsayilan_atama": hiperkup8.VARSAYILAN_ATAMA,
                "modeller": [
                    {"modul": m, "ad": ad, "hazir": hiperkup8.model_hazir(m)}
                    for m, _, ad in hiperkup8.KATALOG
                ],
            })
        elif self.path == "/api/durum":
            with kilit:
                self.yanit(200, durum)
        else:
            self.yanit(404, {"hata": "Bulunamadı"})

    def do_POST(self):
        if self.path != "/api/calistir":
            return self.yanit(404, {"hata": "Bulunamadı"})
        if self.headers.get("Content-Type") != "application/json":
            return self.yanit(415, {"hata": "JSON bekleniyor"})
        try:
            istek = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            atama, seri = istek["atama"], bool(istek.get("seri", True))
            hiperkup8.atama_dogrula(atama)
        except (ValueError, KeyError, TypeError) as hata:
            return self.yanit(400, {"hata": str(hata)})
        with kilit:
            if durum["calisiyor"]:
                return self.yanit(409, {"hata": "Program zaten çalışıyor."})
            durum.update(calisiyor=True, faz="hazirlik", hata=None, dugum_durumlari={})
        threading.Thread(target=arka_planda_calistir, args=(atama, seri), daemon=True).start()
        self.yanit(202, {"tamam": True})

    def log_message(self, *args):
        pass  # Sorgu satırları thread loglarını boğmasın.


if __name__ == "__main__":
    kayitli_sonucu_yukle()
    sunucu = ThreadingHTTPServer(("127.0.0.1", PORT), Istek)
    adres = f"http://127.0.0.1:{PORT}"
    print(f"Arayüz hazır: {adres}   (kapatmak için Ctrl+C)")
    if "--tarayici-acma" not in sys.argv:
        webbrowser.open(adres)
    try:
        sunucu.serve_forever()
    except KeyboardInterrupt:
        print("Kapatıldı.")
