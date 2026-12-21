import numpy as np

from korfbal_tracker.balbezit import Balbezit, dichtstbijzijnde_speler
from korfbal_tracker.teams import ONBEKEND

SPELERS = np.array([[0, 0, 20, 60], [100, 0, 120, 60]], float)  # speler 7 (team A) links, 9 (team B) rechts
IDS = np.array([7, 9])
TEAMS = np.array([0, 1])


def bal(x, y):
    return np.array([[x - 3, y - 3, x + 3, y + 3]], float)


def test_dichtstbijzijnde_speler():
    assert dichtstbijzijnde_speler((10, 30), SPELERS) == 0
    assert dichtstbijzijnde_speler((125, 30), SPELERS) == 1
    assert dichtstbijzijnde_speler((60, 30), SPELERS) is None  # te ver van iedereen


def test_bezit_wisselt_pas_na_bevestiging_en_blijft_tijdens_pass():
    b = Balbezit(fps=10, bevestig_beelden=3)
    for _ in range(3):
        s = b.update(bal(10, 30), SPELERS, IDS, TEAMS)
    assert s.team == 0 and s.bezitter == 7
    # Bal vliegt (geen speler dichtbij): bezit blijft bij A.
    assert b.update(bal(60, 30), SPELERS, IDS, TEAMS).team == 0
    # Eén beeld bij B is nog geen balverlies.
    assert b.update(bal(110, 30), SPELERS, IDS, TEAMS).team == 0
    b.update(bal(110, 30), SPELERS, IDS, TEAMS)
    assert b.update(bal(110, 30), SPELERS, IDS, TEAMS).team == 1


def test_onzichtbare_bal_onthoudt_positie_en_bezitter():
    b = Balbezit(fps=10, bevestig_beelden=1, max_weg_s=1.0)
    b.update(bal(10, 30), SPELERS, IDS, TEAMS)
    s = b.update(None, SPELERS, IDS, TEAMS)
    assert not s.zichtbaar and s.positie == (10.0, 30.0) and s.bezitter == 7 and s.team == 0
    for _ in range(15):
        s = b.update(None, SPELERS, IDS, TEAMS)
    assert s.team == ONBEKEND and s.seconden_weg > 1.0
    assert s.positie == (10.0, 30.0) and s.bezitter == 7


def test_percentages():
    b = Balbezit(fps=10, bevestig_beelden=1)
    for _ in range(30):
        b.update(bal(10, 30), SPELERS, IDS, TEAMS)
    for _ in range(10):
        b.update(bal(110, 30), SPELERS, IDS, TEAMS)
    s = b.samenvatting()
    assert s["procent_van_bekend"] == {"A": 75.0, "B": 25.0}
    assert s["procent_van_tijd"]["onbekend"] == 0.0


def test_verdediger_tegen_schutter_aan_krijgt_de_bal_niet():
    import numpy as np

    # Schutter (0) en verdediger (1) overlappen; de bal zit in beide kaders, maar bij de schutter
    # helemaal bovenin (handen boven het hoofd), bij de verdediger lager.
    kaders = np.array([[100, 100, 140, 200], [115, 90, 155, 210]], dtype=float)
    bal = (125, 108)
    assert dichtstbijzijnde_speler(bal, kaders, voorkeur=None) == 0  # bal zit hoger bij 0
    # Wie de bal al had, houdt hem zolang hij net zo dichtbij is.
    assert dichtstbijzijnde_speler(bal, kaders, voorkeur=1) == 1
    b = Balbezit(fps=10)
    tracks, teams = np.array([7, 8]), np.array([0, 1])
    for _ in range(5):
        s = b.update(np.array([[120, 103, 130, 113]]), kaders, tracks, teams)
    assert s.bezitter == 7 and s.team == 0
