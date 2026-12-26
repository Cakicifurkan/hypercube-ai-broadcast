"""
1. EKSİĞİN ÇÖZÜMÜ: Paralel ve seri çalışma sürelerinin karşılaştırılması.

  T_paralel  = T_iletişim + T_işlem
  T_iletişim = dağıtım adımlarının süresi + toplama adımlarının süresi
  T_işlem    = modeller aynı anda çalışırken geçen süre (en yavaş düğüm belirler)
  T_seri     = aynı modeller tek tek, sırayla çalışınca geçen süre
  Hızlanma   = T_seri / T_paralel
  Verimlilik = Hızlanma / çalışan düğüm sayısı
"""
import copy
import time


def seri_calistir(gorevler, veri, bildir=lambda dugum: None):
    """gorevler: [(dugum, fonksiyon)]. Her modeli tek başına çalıştırıp süresini ölçer."""
    sureler = {}
    for dugum, fonksiyon in gorevler:
        bildir(dugum)
        kopya = copy.deepcopy(veri)
        baslangic = time.perf_counter()
        fonksiyon(*kopya)
        sureler[dugum] = time.perf_counter() - baslangic
    return sureler


def analiz_et(dagitim_sn, islem_sn, toplama_sn, seri_sureler, dugum_sayisi):
    iletisim = dagitim_sn + toplama_sn
    paralel = iletisim + islem_sn
    sonuc = {
        "t_dagitim": dagitim_sn,
        "t_toplama": toplama_sn,
        "t_iletisim": iletisim,
        "t_islem": islem_sn,
        "t_paralel": paralel,
        "dugum_sayisi": dugum_sayisi,
        "t_seri": None,
    }
    if seri_sureler:
        seri = sum(seri_sureler.values())
        hizlanma = seri / paralel
        sonuc.update({
            "t_seri": seri,
            "seri_sureler": seri_sureler,
            "hizlanma": hizlanma,
            "verimlilik": hizlanma / dugum_sayisi,
            "paralel_kazandi": paralel < seri,
        })
    return sonuc
