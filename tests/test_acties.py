"""Schoten, goals en assists uit balbezit.csv en korven.csv."""

from fastapi.testclient import TestClient

from korfbal_tracker.acties import schrijf_acties, vind_acties
from korfbal_tracker.server.app import maak_app
from korfbal_tracker.server.config import Config

FPS = 10.0
KORF = (500, 200, 520, 220)  # 20 x 20 px


def maak_wedstrijd(map_):
    """Team A: nr 5 (track 1) passt naar nr 7 (track 2), die scoort. Team B: nr 9 (track 3) schiet mis."""
    map_.mkdir(parents=True)
    det = ["beeld,tijd_s,soort,track_id,team,x1,y1,x2,y2,zekerheid,rugnummer,speler"]
    bezit = ["beeld,tijd_s,bal_zichtbaar,bal_x,bal_y,bezitter_track,bezit_team,seconden_weg,bezitter_speler,bezitter_rugnummer"]
    korven = ["beeld,tijd_s,korf,x1,y1,x2,y2,zekerheid,vers,bal_bij_korf"]

    def beeld(nr, bal, houder):
        for track, team, rugnr, speler in ((1, "A", 5, 11), (2, "A", 7, 12), (3, "B", 9, 13)):
            det.append(f"{nr},{nr / FPS},speler,{track},{team},0,300,40,400,0.9,{rugnr},{speler}")
        x, y = bal if bal else ("", "")
        t = houder or ""
        team = {1: "A", 2: "A", 3: "B"}.get(houder, "")
        bezit.append(f"{nr},{nr / FPS},{int(bal is not None)},{x},{y},{t},{team},0,,")
        korven.append(f"{nr},{nr / FPS},0,{','.join(map(str, KORF))},0.9,1,0")

    for nr in range(0, 30):
        beeld(nr, (100, 350), 1)          # nr 5 heeft de bal
    for nr in range(30, 60):
        beeld(nr, (300, 350), 2)          # pass naar nr 7
    for nr in range(60, 64):
        beeld(nr, (510, 170 + 5 * nr - 300), 2)  # bal zakt vlak boven de korf (bezitter blijft nr 7)
    beeld(64, None, 2)                    # even achter de korf
    beeld(65, (511, 225), 2)              # recht onder de korf weer in beeld...
    beeld(66, (511, 238), 2)              # ...en nog vallend: goal
    for nr in range(67, 71):
        beeld(nr, None, 2)
    for nr in range(71, 200):
        beeld(nr, (400, 350), 3)          # B heeft de bal
    for nr in range(200, 204):
        beeld(nr, (525, 170), 3)          # schot van nr 9
    beeld(206, (560, 240), 3)             # valt naast de korf: mis
    for nr in range(207, 300):
        beeld(nr, (400, 350), 3)
    (map_ / "detecties.csv").write_text("\n".join(det) + "\n")
    (map_ / "balbezit.csv").write_text("\n".join(bezit) + "\n")
    (map_ / "korven.csv").write_text("\n".join(korven) + "\n")


def test_goal_schutter_en_assist(tmp_path):
    maak_wedstrijd(tmp_path / "r")
    uit = vind_acties(tmp_path / "r", FPS)
    schoten = uit["schoten"]
    assert [(s["beeld"], s["goal"]) for s in schoten] == [(60, True), (200, False)]
    goal, mis = schoten
    assert (goal["schutter"]["team"], goal["schutter"]["rugnummer"]) == ("A", 7)
    assert (goal["assist"]["team"], goal["assist"]["rugnummer"]) == ("A", 5)
    assert mis["schutter"]["rugnummer"] == 9 and mis["assist"] is None  # nr 9 had de bal al > 5 s
    assert uit["per_team"] == {"A": {"schoten": 1, "goals": 1}, "B": {"schoten": 1, "goals": 0}}
    per = {(p["team"], p["rugnummer"]): p for p in uit["per_speler"]}
    assert per[("A", 7)]["goals"] == 1 and per[("A", 5)]["assists"] == 1 and per[("B", 9)]["schoten"] == 1


def test_correcties_tellen_mee(tmp_path):
    maak_wedstrijd(tmp_path / "r")
    # De analyse las nr 7 fout: het is nr 17.
    ident = lambda track, speler, team, nr: (team, 17 if track == 2 else nr)  # noqa: E731
    goal = vind_acties(tmp_path / "r", FPS, ident)["schoten"][0]
    assert goal["schutter"]["rugnummer"] == 17


def test_pass_van_tegenstander_is_geen_assist(tmp_path):
    maak_wedstrijd(tmp_path / "r")
    ident = lambda track, speler, team, nr: ("B" if track == 1 else team, nr)  # noqa: E731
    assert vind_acties(tmp_path / "r", FPS, ident)["schoten"][0]["assist"] is None


def test_acties_csv_en_webapp(tmp_path):
    cfg = Config(data_map=tmp_path / "ssd", worker_token="t", gpu_mac="")
    app = maak_app(cfg, wek_functie=lambda *a: None, start_planner=False, downloader=lambda *a, **k: None)
    db = app.state.db
    vid = db.nieuwe_video("Wedstrijd", "upload", "w.mp4", "klaar")
    jid = db.nieuwe_job(vid, {"stap": 1})
    db.job_klaar(jid, {"fps": FPS})
    map_ = cfg.resultaat_map / str(jid)
    maak_wedstrijd(map_)
    assert schrijf_acties(map_, FPS)["goals"] == 1
    assert "goal" in (map_ / "acties.csv").read_text()

    client = TestClient(app)
    p = client.post("/api/ploegen", json={"naam": "Unitas"}).json()
    client.put(f"/api/ploegen/{p['id']}/spelers/7", json={"naam": "Sanne"})
    (map_ / "spelers.csv").write_text("speler,team,rugnummer,tracks,eerste_beeld,laatste_beeld,beelden\n"
                                      "12,A,7,2,0,70,70\n11,A,5,1,0,30,30\n")
    db.zet_job_instellingen(jid, {"stap": 1, "ploegen": [p["id"]]})
    d = client.get(f"/api/jobs/{jid}/acties").json()
    assert d["heeft_korf"] and d["schoten"][0]["schutter"]["naam"] == "Sanne"
    assert d["ploegen"]["A"] == "Unitas"
    # Correctie in de webapp: track 2 is eigenlijk team B → geen assist meer van nr 5 (team A).
    client.put(f"/api/jobs/{jid}/correcties/tracks/2", json={"team": "B"})
    assert client.get(f"/api/jobs/{jid}/acties").json()["schoten"][0]["assist"] is None


def test_bal_naast_de_korf_of_later_vastgehouden_is_geen_goal(tmp_path):
    """Zo zagen de valse goals in #15/#17 eruit."""
    from korfbal_tracker.acties import Instellingen, _goals

    # Bal valt op 0,5 korfbreedte naast de korf.
    naast = [(0, 0.5, -0.5, 0), (2, 0.5, 1.0, 0), (3, 0.5, 1.5, 0)]
    # Bal hangt boven de korf, maar wordt pas 1,1 s later onder de korf vastgehouden.
    later = [(0, 0.0, -0.5, 0), (66, 0.1, 3.5, 0), (67, 0.1, 3.5, 0)]
    # Echte goal: recht boven, 4 beelden weg, recht onder en nog vallend.
    echt = [(0, 0.05, -0.4, 0), (4, 0.1, 1.0, 0), (6, 0.1, 1.4, 0)]
    inst = Instellingen()
    assert _goals(naast, 60, inst) == [] and _goals(later, 60, inst) == []
    assert _goals(echt, 60, inst) == [0]


def test_losse_foute_baldetectie_in_het_gat_breekt_de_goal_niet(tmp_path):
    from korfbal_tracker.acties import Instellingen, _goals

    punten = [(0, 0.05, -0.4, 0), (2, 3.6, 11.4, 0), (4, 0.03, 1.23, 0), (6, 0.03, 1.6, 0)]
    assert _goals(punten, 60, Instellingen()) == [0]
