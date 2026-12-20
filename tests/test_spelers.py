"""Spelersgeheugen: knippen, terugrekenen en koppelen van tracks."""

import csv

from korfbal_tracker.spelers import SpelersGeheugen, knippunten, meerderheid

KOP = ["beeld", "tijd_s", "soort", "track_id", "team", "x1", "y1", "x2", "y2", "zekerheid", "rugnummer"]


def schrijf(pad, rijen):
    """rijen: (beeld, track, x) — kader van 40x100 op hoogte 100."""
    with open(pad, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(KOP)
        for beeld, tid, x in rijen:
            w.writerow([beeld, beeld / 10, "speler", tid, "A", x, 100, x + 40, 200, 0.9, ""])
        w.writerow([5, 0.5, "bal", "", "", 1, 1, 2, 2, 0.5, ""])


def lees(pad):
    return [r for r in csv.DictReader(open(pad)) if r["soort"] == "speler"]


def test_meerderheid():
    assert meerderheid([7, 7, 7, 1]) == (7, 3)
    assert meerderheid([7, 7, 1]) == (None, 2)
    assert meerderheid([7, 7, 7, 1, 1, 1]) == (None, 3)


def test_knippunten_vindt_wissel():
    lezingen = [(b, 7) for b in range(0, 50, 10)] + [(b, 12) for b in range(60, 120, 10)]
    assert knippunten(lezingen) == [51]  # midden tussen laatste 7 en eerste 12
    assert knippunten([(b, 7) for b in range(0, 100, 10)] + [(100, 12)]) == []


def test_terugrekenen_en_knippen(tmp_path):
    pad = tmp_path / "d.csv"
    schrijf(pad, [(b, 1, 100) for b in range(100)])
    g = SpelersGeheugen(fps=10)
    lezingen = {1: [(b, 7) for b in (30, 35, 40)] + [(b, 12) for b in (70, 75, 80)]}
    g.maak_stukken(pad, lezingen, {1: 0})
    g.koppel()
    t = g.herschrijf(pad)
    rijen = lees(pad)
    assert rijen[0]["rugnummer"] == "7"  # vóór de eerste lezing al teruggerekend
    assert rijen[-1]["rugnummer"] == "12"
    assert rijen[0]["speler"] != rijen[-1]["speler"]
    assert t["procent_detecties_met_nummer"] == 100.0 and t["procent_detecties_met_nummer_voor"] == 0.0
    assert g.aantal_knippen() == 1


def test_stuk_zonder_nummer_erft_van_buurman(tmp_path):
    pad = tmp_path / "d.csv"
    # Track 1 (nr 7) stopt op beeld 49 bij x=100; track 2 begint op beeld 55 bij x=120: zelfde speler.
    # Track 3 begint ook kort daarna, maar ver weg (x=900): andere speler.
    schrijf(pad, [(b, 1, 100) for b in range(50)] + [(b, 2, 120) for b in range(55, 100)]
            + [(b, 3, 900) for b in range(56, 100)])
    g = SpelersGeheugen(fps=10)
    g.maak_stukken(pad, {1: [(10, 7), (20, 7), (30, 7)]}, {1: 0, 2: 0, 3: 0})
    g.koppel()
    g.herschrijf(pad)
    per_track = {r["track_id"]: (r["speler"], r["rugnummer"]) for r in lees(pad)}
    assert per_track["2"] == per_track["1"] == (per_track["1"][0], "7")
    assert per_track["3"][1] == "" and per_track["3"][0] != per_track["1"][0]
    spelers = g.spelers()
    assert [p["tracks"] for p in spelers] == [[1, 2], [3]]


def test_geen_koppeling_tussen_teams_of_na_lang_gat(tmp_path):
    pad = tmp_path / "d.csv"
    schrijf(pad, [(b, 1, 100) for b in range(50)] + [(b, 2, 100) for b in range(52, 60)]
            + [(b, 3, 100) for b in range(200, 220)])
    g = SpelersGeheugen(fps=10)
    g.maak_stukken(pad, {1: [(10, 7), (20, 7), (30, 7)]}, {1: 0, 2: 1, 3: 0})
    g.koppel()
    g.herschrijf(pad)
    per_track = {r["track_id"]: r["rugnummer"] for r in lees(pad)}
    assert per_track == {"1": "7", "2": "", "3": ""}


def test_zelfde_nummer_later_is_dezelfde_speler(tmp_path):
    pad = tmp_path / "d.csv"
    schrijf(pad, [(b, 1, 100) for b in range(50)] + [(b, 2, 600) for b in range(300, 350)])
    g = SpelersGeheugen(fps=10)
    g.maak_stukken(pad, {1: [(10, 7)] * 3, 2: [(310, 7)] * 3}, {1: 0, 2: 0})
    g.koppel()
    assert [p["tracks"] for p in g.spelers()] == [[1, 2]]


def test_koppelen_rekent_camerazwaai_terug(tmp_path):
    # Track 1 stopt op beeld 49 bij x=100. Daarna zwaait de camera 600 px naar rechts: dezelfde
    # speler staat nu op x=-500 in beeld... maar wij laten hem op x=700 terugkomen als de camera
    # 600 px naar links is gedraaid. Zonder camera.csv is dat te ver; mét is het dezelfde plek.
    pad = tmp_path / "d.csv"
    schrijf(pad, [(b, 1, 100) for b in range(50)] + [(b, 2, 700) for b in range(60, 100)])
    cam = tmp_path / "camera.csv"
    with open(cam, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["beeld", "a", "b", "c", "d", "e", "f"])
        for b in range(100):
            w.writerow([b, 1, 0, 0 if b < 55 else -600, 0, 1, 0])

    def koppel(met_camera):
        g = SpelersGeheugen(fps=10)
        if met_camera:
            g.lees_camera(cam)
        g.maak_stukken(pad, {1: [(10, 7), (20, 7), (30, 7)]}, {1: 0, 2: 0})
        g.koppel()
        return [p["tracks"] for p in g.spelers()]

    assert koppel(False) == [[1], [2]]
    assert koppel(True) == [[1, 2]]


def test_langer_gat_mag_verder_weg(tmp_path):
    pad = tmp_path / "d.csv"
    # 2,5 s weg en 3 spelerhoogtes (300 px) verder: dat kan een speler lopen.
    schrijf(pad, [(b, 1, 100) for b in range(50)] + [(b, 2, 400) for b in range(75, 100)])
    g = SpelersGeheugen(fps=10)
    g.maak_stukken(pad, {1: [(10, 7), (20, 7), (30, 7)]}, {1: 0, 2: 0})
    g.koppel()
    assert [p["tracks"] for p in g.spelers()] == [[1, 2]]
