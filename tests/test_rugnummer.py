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


def test_lezer_kiest_zekerste_en_valt_terug_op_recognize():
    b = np.zeros((160, 100, 3), np.uint8)
    lezer = RugnummerLezer(reader=NepReader([(None, "27", 0.36)], [(None, "23", 0.98)]))
    assert lezer(b) == (23, 0.98)  # readtext te onzeker, dan recognize
    lezer = RugnummerLezer(reader=NepReader([(None, "5", 0.7), (None, "15", 0.9)], []))
    assert lezer(b) == (15, 0.9)
    assert RugnummerLezer(reader=NepReader([], [(None, "abc", 0.9)]))(b) is None


def test_stemmer_heeft_meerderheid_nodig():
    s = RugnummerStemmer(min_stemmen=3, min_aandeel=0.6, genoeg_stemmen=4)
    for beeld, n in enumerate([7, 7, 1]):
        s.gelezen(1, beeld * 10, n)
    assert s.nummer(1) is None  # pas 2 stemmen voor 7
    s.gelezen(1, 40, 7)
    assert s.nummer(1) == 7
    assert not s.moet_lezen(1, 45, interval=10)  # te kort geleden
    assert s.moet_lezen(1, 60, interval=10)  # 3 van 4 stemmen, nog niet 'genoeg'
    s.gelezen(1, 60, 7)
    assert not s.moet_lezen(1, 100, interval=10)  # zeker genoeg: veel minder vaak lezen
    assert s.moet_lezen(1, 110, interval=10)
    s.gelezen(2, 0, None)
    assert s.nummer(2) is None
    assert [r["track_id"] for r in s.overzicht()] == [1]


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
