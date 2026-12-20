import numpy as np

from korfbal_tracker.teams import ONBEKEND, TeamIndeler, TrackTeamStemmer, romp_uitsnede

ROOD = (40, 40, 210)   # BGR
BLAUW = (200, 80, 30)
GEEL = (20, 220, 230)


def shirt(kleur, rng, ruis=12):
    beeld = np.full((30, 20, 3), kleur, dtype=np.int16)
    beeld += rng.integers(-ruis, ruis, size=beeld.shape)
    return np.clip(beeld, 0, 255).astype(np.uint8)


def test_twee_teams_worden_gescheiden():
    rng = np.random.default_rng(1)
    voorbeelden = [shirt(ROOD, rng) for _ in range(20)] + [shirt(BLAUW, rng) for _ in range(20)]
    indeler = TeamIndeler()
    indeler.train(voorbeelden)

    rood = indeler.voorspel([shirt(ROOD, rng) for _ in range(5)])
    blauw = indeler.voorspel([shirt(BLAUW, rng) for _ in range(5)])
    assert len(set(rood)) == 1 and len(set(blauw)) == 1
    assert rood[0] != blauw[0]
    assert ONBEKEND not in rood and ONBEKEND not in blauw


def test_afwijkende_kleur_is_onbekend():
    rng = np.random.default_rng(2)
    indeler = TeamIndeler()
    indeler.train([shirt(ROOD, rng) for _ in range(20)] + [shirt(BLAUW, rng) for _ in range(20)])
    assert indeler.voorspel([shirt(GEEL, rng)])[0] == ONBEKEND


def test_teamkleur_benadert_shirtkleur():
    rng = np.random.default_rng(3)
    indeler = TeamIndeler()
    indeler.train([shirt(ROOD, rng) for _ in range(20)] + [shirt(BLAUW, rng) for _ in range(20)])
    kleuren = indeler.team_kleuren_bgr()
    rood_team = indeler.voorspel([shirt(ROOD, rng)])[0]
    b, g, r = kleuren[rood_team]
    assert r > b and r > g


def test_stemmer_kiest_meerderheid_en_wacht_op_genoeg_stemmen():
    s = TrackTeamStemmer(min_stemmen=3)
    s.stem(7, 1)
    s.stem(7, 1)
    assert s.team(7) == ONBEKEND
    s.stem(7, 0)
    s.stem(7, 1)
    assert s.team(7) == 1
    s.stem(-1, 0)  # onbevestigde track telt niet
    assert -1 not in s.alle()


def test_romp_uitsnede_te_klein_kader():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    assert romp_uitsnede(frame, np.array([10, 10, 12, 15])) is None
    u = romp_uitsnede(frame, np.array([10, 10, 50, 90]))
    assert u is not None and u.shape[0] > 0 and u.shape[1] > 0


def test_tijd_notatie_in_cli():
    from korfbal_tracker.cli import _tijd

    assert _tijd("90") == 90
    assert _tijd("1:30") == 90
    assert _tijd("1:00:05") == 3605


def test_scheidsrechter_trekt_teams_niet_samen():
    """Twee op elkaar lijkende donkere teams plus een witte scheidsrechter: de teams moeten
    gescheiden blijven en de scheidsrechter hoort bij geen van beide."""
    rng = np.random.default_rng(4)
    oranje, zwartrood, wit = (30, 90, 200), (30, 30, 120), (235, 235, 235)
    voorbeelden = ([shirt(oranje, rng) for _ in range(30)] + [shirt(zwartrood, rng) for _ in range(30)]
                   + [shirt(wit, rng, ruis=6) for _ in range(6)])
    indeler = TeamIndeler()
    indeler.train(voorbeelden)
    a = indeler.voorspel([shirt(oranje, rng) for _ in range(5)])
    b = indeler.voorspel([shirt(zwartrood, rng) for _ in range(5)])
    s = indeler.voorspel([shirt(wit, rng, ruis=6) for _ in range(3)])
    assert len(set(a)) == 1 and len(set(b)) == 1 and a[0] != b[0]
    assert ONBEKEND not in a and ONBEKEND not in b
    assert set(s) == {ONBEKEND}


def test_oranje_tegen_roodzwart_met_veel_scheidsrechter():
    """Zoals in een echte U17-wedstrijd: oranje tegen rood-zwart gestreept, en de scheidsrechter
    (grijswit) in bijna een derde van de uitsnedes. Hij mag geen team worden."""
    rng = np.random.default_rng(5)

    def roodzwart():
        u = shirt((30, 30, 170), rng).astype(np.int16)
        u[:, ::4] = 25
        u[:, 1::4] = 25
        return np.clip(u, 0, 255).astype(np.uint8)

    oranje = lambda: shirt((40, 120, 235), rng)  # noqa: E731
    scheids = lambda: shirt((175, 180, 185), rng, ruis=8)  # noqa: E731
    indeler = TeamIndeler()
    indeler.train([oranje() for _ in range(30)] + [roodzwart() for _ in range(30)] + [scheids() for _ in range(28)])
    o = indeler.voorspel([oranje() for _ in range(6)])
    r = indeler.voorspel([roodzwart() for _ in range(6)])
    s = indeler.voorspel([scheids() for _ in range(4)])
    assert len(set(o)) == 1 and len(set(r)) == 1 and o[0] != r[0] and ONBEKEND not in (o[0], r[0])
    assert set(s) == {ONBEKEND}


def test_stemmer_draait_mee_na_wissel_en_knippen_op_team():
    from korfbal_tracker.teams import team_knippen

    s = TrackTeamStemmer(venster=10)
    for b in range(30):
        s.stem(1, 0, b)
    for b in range(30, 45):
        s.stem(1, 1, b)
    assert s.team(1) == 1           # recent: team B
    assert s.alle()[1] == 0         # hele track: meer A
    # Een losse foute stem knipt niet; een echte wissel wel.
    ruis = [(b, 0) for b in range(40)]
    ruis[20] = (20, 1)
    assert team_knippen(ruis) == []
    knip = team_knippen(s.geschiedenis()[1])
    assert len(knip) == 1 and 28 <= knip[0] <= 32


def test_team_knippen_negeert_korte_flitsen():
    from korfbal_tracker.teams import ONBEKEND, team_knippen

    # 15 stemmen "geen team" achter elkaar (speler even in de schaduw), maar maar 0,5 s lang.
    stemmen = [(b, 0) for b in range(60)] + [(b, ONBEKEND) for b in range(60, 75)] + [(b, 0) for b in range(75, 140)]
    assert team_knippen(stemmen, min_beelden=50) == []
    # Een korte flits naar het andere team (15 stemmen, 15 beelden) knipt met een tijdgrens ook niet...
    flits = [(b, 0) for b in range(60)] + [(b, 1) for b in range(60, 75)] + [(b, 0) for b in range(75, 140)]
    assert team_knippen(flits, min_beelden=50) == []
    assert len(team_knippen(flits)) == 2  # (zonder tijdgrens wel: zo ging het in v0.17)
    # ...maar een echte wissel naar het andere team wel.
    wissel = [(b, 0) for b in range(100)] + [(b, 1) for b in range(100, 200)]
    assert team_knippen(wissel, min_beelden=50) == [100]
