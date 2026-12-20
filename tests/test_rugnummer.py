"""Rugnummers: uitsnede, lezer met nep-OCR en stemmen per track."""

import numpy as np
import pytest

from korfbal_tracker.rugnummer import RugnummerLezer, RugnummerStemmer, geldig_nummer, rug_uitsnede


def test_uitsnede_te_klein_en_groot_genoeg():
    frame = np.zeros((400, 400, 3), np.uint8)
    assert rug_uitsnede(frame, np.array([10, 10, 40, 60])) is None  # 50 px hoog: te ver weg
    u = rug_uitsnede(frame, np.array([100, 50, 180, 250]))
    assert u is not None and u.shape[0] == 160


def test_geldig_nummer():
    assert geldig_nummer("7") == 7
    assert geldig_nummer(" 23 ") == 23
    assert geldig_nummer("123") is None
    assert geldig_nummer("") is None
    assert geldig_nummer("1a") is None


class NepReader:
    def __init__(self, tekst, recog):
        self.tekst, self.recog = tekst, recog

    def readtext(self, beeld, allowlist, detail):
        return self.tekst

    def recognize(self, beeld, allowlist, detail):
        return self.recog


def test_lezer_gebruikt_snelle_herkenner_en_kiest_zekerste():
    b = np.zeros((160, 100, 3), np.uint8)
    lezer = RugnummerLezer(reader=NepReader([(None, "27", 0.9)], [(None, "23", 0.98)]))
    assert lezer(b) == (23, 0.98)
    lezer = RugnummerLezer(reader=NepReader([], [(None, "5", 0.7), (None, "15", 0.9)]))
    assert lezer(b) == (15, 0.9)
    assert RugnummerLezer(reader=NepReader([(None, "8", 0.9)], [(None, "abc", 0.9)]))(b) is None  # geen tekstzoeker
    met = RugnummerLezer(reader=NepReader([(None, "8", 0.9)], [(None, "x", 0.9)]), met_tekstzoeker=True)
    assert met(b) == (8, 0.9)


def test_nummer_wordt_vastgezet_en_af_en_toe_gecontroleerd():
    s = RugnummerStemmer(min_stemmen=3, min_aandeel=0.6, controle_factor=6)
    for beeld, n in enumerate([7, 7, 1]):
        s.gelezen(1, beeld * 10, n)
    assert s.nummer(1) is None  # pas 2 stemmen voor 7
    assert s.moet_lezen(1, 30, interval=10)
    s.gelezen(1, 30, 7)
    assert s.nummer(1) == 7 and s.is_vast(1)
    # Vastgezet: een paar foute lezingen veranderen niets meer (vroeger viel het nummer dan weg).
    s.gelezen(1, 90, 1)
    s.gelezen(1, 150, 4)
    assert s.nummer(1) == 7
    # Alleen nog controleren: eens per 6 intervallen.
    assert not s.moet_lezen(1, 200, interval=10) and s.moet_lezen(1, 210, interval=10)
    # Drie controles op rij een ander nummer: de tracker heeft spelers verwisseld.
    for beeld in (210, 270, 330):
        s.gelezen(1, beeld, 12)
    assert s.nummer(1) == 12
    s.gelezen(2, 0, None)
    assert s.nummer(2) is None
    assert [r["track_id"] for r in s.overzicht()] == [1]


def test_nieuw_volgnummer_erft_nummer():
    s = RugnummerStemmer()
    s.erf(5, 9)
    assert s.nummer(5) == 9 and s.is_vast(5)
    # Lezingen gaan voor een geërfd nummer: na een duidelijke meerderheid wint wat we lezen.
    for b in (0, 10, 20):
        s.gelezen(5, b, 11)
    assert s.nummer(5) == 11


def test_echte_easyocr_leest_cijfers():
    pytest.importorskip("easyocr")
    import cv2

    try:
        lezer = RugnummerLezer()
    except Exception as e:  # modellen niet te downloaden (geen netwerk)
        pytest.skip(f"EasyOCR niet beschikbaar: {e}")
    beeld = np.full((160, 120, 3), 255, np.uint8)
    cv2.putText(beeld, "12", (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 8)
    assert lezer(beeld) is not None and lezer(beeld)[0] == 12


class MiddenReader:
    """Leest op de hele uitsnede alleen "1", op het smallere midden "12"."""

    def __init__(self):
        self.breedtes = []

    def recognize(self, beeld, allowlist, detail):
        self.breedtes.append(beeld.shape[1])
        return [(None, "1", 0.8)] if len(self.breedtes) == 1 else [(None, "12", 0.7)]


def test_midden_van_de_rug_vindt_tweecijferig_nummer():
    r = MiddenReader()
    assert RugnummerLezer(reader=r)(np.zeros((160, 100, 3), np.uint8)) == (12, 0.7)
    assert r.breedtes[1] < r.breedtes[0]
