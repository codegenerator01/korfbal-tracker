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
    """readtext geeft per aanroep het volgende antwoord uit de lijst."""

    def __init__(self, *antwoorden):
        self.antwoorden = list(antwoorden)
        self.aanroepen = []

    def readtext(self, beeld, allowlist, detail, **kw):
        self.aanroepen.append((beeld.shape, kw))
        return self.antwoorden.pop(0) if self.antwoorden else []


def test_lezer_brede_zone_eerst_dan_smal():
    breed, smal = np.zeros((270, 200, 3), np.uint8), np.zeros((160, 100, 3), np.uint8)
    r = NepReader([(None, "12", 0.9), (None, "1", 0.95)])
    assert RugnummerLezer(reader=r)((breed, smal)) == (1, 0.95)  # zekerste geldige lezing
    assert len(r.aanroepen) == 1 and r.aanroepen[0][0] == breed.shape
    # Niets op de brede zone: dan de smalle, gevoeliger afgesteld.
    r = NepReader([], [(None, "11", 0.8)])
    assert RugnummerLezer(reader=r)((breed, smal)) == (11, 0.8)
    assert r.aanroepen[1] == (smal.shape, {"text_threshold": 0.5, "low_text": 0.3})
    # Te onzeker of geen nummer: niets (liever niets dan een fout nummer).
    assert RugnummerLezer(reader=NepReader([(None, "7", 0.4)], [(None, "abc", 0.9)]))((breed, smal)) is None
    assert RugnummerLezer(reader=NepReader([(None, "123", 0.9)]))(smal) is None


def test_rug_uitsnedes_geeft_brede_en_smalle():
    from korfbal_tracker.rugnummer import rug_uitsnedes

    frame = np.zeros((400, 400, 3), np.uint8)
    assert rug_uitsnedes(frame, np.array([10, 10, 40, 60])) is None
    breed, smal = rug_uitsnedes(frame, np.array([100, 50, 180, 250]))
    assert breed.shape[0] == 3 * 90 and smal.shape[0] == 160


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
