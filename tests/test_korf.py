import numpy as np

from korfbal_tracker.korf import Korf, KorfDetector, KorfGeheugen, bal_bij_korf, filter_korven


def test_filter_houdt_kleine_vierkante_korven():
    kandidaten = [
        Korf((100, 100, 130, 125), 0.6),   # korf
        Korf((102, 101, 131, 126), 0.5),   # zelfde korf, andere omschrijving
        Korf((0, 0, 900, 500), 0.9),       # te groot
        Korf((500, 100, 600, 110), 0.8),   # te plat
        Korf((700, 50, 725, 75), 0.4),     # tweede korf
    ]
    korven = filter_korven(kandidaten, 1920, 1080)
    assert [k.zekerheid for k in korven] == [0.6, 0.4]


def test_geheugen_vergeet_na_een_tijd():
    g = KorfGeheugen(fps=10, vergeet_na_s=1.0)
    g.gezien([Korf((0, 0, 10, 10), 0.5)])
    assert g.tik() and g.vers
    for _ in range(9):
        g.tik()
    assert g.korven and not g.vers
    g.tik()
    g.tik()
    assert g.tik() == []


def test_bal_bij_korf():
    k = [Korf((100, 100, 120, 120), 0.5)]
    assert bal_bij_korf((115, 130), k)
    assert not bal_bij_korf((300, 300), k)
    assert not bal_bij_korf(None, k)


def test_detector_zet_pijplijn_uitkomst_om():
    def nep_pijplijn(invoer, threshold):
        assert all(i["candidate_labels"] for i in invoer) and threshold == 0.3
        beelden = [i["image"] for i in invoer]
        return [[{"score": 0.7, "label": "basket", "box": {"xmin": 10, "ymin": 10, "xmax": 30, "ymax": 28}}]
                for _ in beelden]

    det = KorfDetector(pijplijn=nep_pijplijn)
    uit = det([np.zeros((200, 300, 3), np.uint8)] * 2)
    assert len(uit) == 2 and uit[0][0].xyxy == (10, 10, 30, 28)


def test_detector_met_een_beeld():
    det = KorfDetector(pijplijn=lambda invoer, threshold: [
        {"score": 0.7, "label": "basket", "box": {"xmin": 10, "ymin": 10, "xmax": 30, "ymax": 28}}])
    assert len(det([np.zeros((200, 300, 3), np.uint8)])[0]) == 1
