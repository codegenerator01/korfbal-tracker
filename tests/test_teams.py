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
