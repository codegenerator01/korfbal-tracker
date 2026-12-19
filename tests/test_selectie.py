from korfbal_tracker.server.selectie import koppel_ploegen, spelers_met_namen

THUIS = {"id": 1, "naam": "Thuis", "spelers": [{"nummer": 7, "naam": "Anna"}, {"nummer": 12, "naam": "Bram"}]}
UIT = {"id": 2, "naam": "Uit", "spelers": [{"nummer": 9, "naam": "Dirk"}]}


def sp(team, nr):
    return {"speler": 1, "team": team, "rugnummer": nr, "beelden": 1, "eerste_beeld": 0, "laatste_beeld": 0}


def test_koppeling_volgt_de_gelezen_nummers():
    assert koppel_ploegen([sp("A", 7), sp("B", 9)], [THUIS, UIT]) == {"A": THUIS, "B": UIT}
    assert koppel_ploegen([sp("A", 9), sp("B", 12), sp("B", 7)], [THUIS, UIT]) == {"A": UIT, "B": THUIS}
    assert koppel_ploegen([sp("B", 7)], [THUIS]) == {"A": None, "B": THUIS}
    assert koppel_ploegen([sp("A", 7)], []) == {"A": None, "B": None}


def test_onbekend_nummer_heeft_geen_naam():
    d = spelers_met_namen([sp("A", 7), sp("A", 33)], [THUIS])
    assert [(s["rugnummer"], s["naam"], s["ploeg"]) for s in d["spelers"]] == [(7, "Anna", "Thuis"), (33, None, "Thuis")]


def test_voorstel_laat_kort_geziene_nummers_weg():
    from korfbal_tracker.server.selectie import stel_selecties_voor

    spelers = [dict(sp("A", 7), beelden=100), dict(sp("A", 7), beelden=50), dict(sp("A", 71), beelden=5),
               dict(sp("B", 3), beelden=30), dict(sp("?", 9), beelden=500), dict(sp("B", None), beelden=900)]
    assert stel_selecties_voor(spelers) == {"A": [7], "B": [3]}
