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
