"""Handmatige correcties en de analysevideo opnieuw maken op de Pi."""

import shutil
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from korfbal_tracker.server.app import maak_app
from korfbal_tracker.server.config import Config
from korfbal_tracker.server.overlay import Identiteit, lees_correcties, maak_video, zet_correctie

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg nodig")


def maak_bronvideo(pad, beelden=20, fps=10):
    w = cv2.VideoWriter(str(pad), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(beelden):
        frame = np.full((240, 320, 3), 40, np.uint8)
        cv2.rectangle(frame, (50 + i, 60), (90 + i, 160), (40, 40, 200), -1)    # speler track 1
        cv2.rectangle(frame, (200, 70), (240, 170), (200, 200, 200), -1)       # scheidsrechter track 2
        w.write(frame)
    w.release()


def maak_resultaat(map_, beelden=20, stap=2):
    map_.mkdir(parents=True)
    det = ["beeld,tijd_s,soort,track_id,team,x1,y1,x2,y2,zekerheid,rugnummer,speler"]
    bezit = ["beeld,tijd_s,bal_zichtbaar,bal_x,bal_y,bezitter_track,bezit_team,seconden_weg,bezitter_speler,bezitter_rugnummer"]
    for nr in range(0, beelden, stap):
        det.append(f"{nr},{nr / 10:.2f},speler,1,A,{50 + nr},60,{90 + nr},160,0.9,3,1")
        det.append(f"{nr},{nr / 10:.2f},speler,2,B,200,70,240,170,0.8,4,2")
        if nr < 10:
            det.append(f"{nr},{nr / 10:.2f},bal,,,{95 + nr},100,{105 + nr},110,0.7,,")
            bezit.append(f"{nr},{nr / 10:.2f},1,{100 + nr},105,1,A,0,1,3")
        else:
            bezit.append(f"{nr},{nr / 10:.2f},0,110,105,2,B,{(nr - 10) / 10:.2f},2,4")
    (map_ / "detecties.csv").write_text("\n".join(det) + "\n")
    (map_ / "balbezit.csv").write_text("\n".join(bezit) + "\n")
    (map_ / "spelers.csv").write_text("speler,team,rugnummer,tracks,eerste_beeld,laatste_beeld,beelden\n"
                                      "1,A,3,1,0,18,10\n2,B,4,2,0,18,10\n")
    (map_ / "analyse.mp4").write_bytes(b"oude video")


def test_correcties_track_wint_van_speler():
    c = {"spelers": {}, "tracks": {}}
    zet_correctie(c, "spelers", 8, "B", 12)
    zet_correctie(c, "tracks", 57, None, 4)
    ident = Identiteit(c)
    assert ident(57, 8, "A", 3) == ("B", 4)       # team van de speler, nummer van de track
    assert ident(58, 8, "A", 3) == ("B", 12)
    assert ident(99, 99, "A", 3) == ("A", 3)       # niets aangepast
    zet_correctie(c, "tracks", 60, "x", None)
    assert Identiteit(c)(60, None, "A", 7) == ("x", None)
    zet_correctie(c, "spelers", 9, None, None, wis_nummer=True)
    assert Identiteit(c)(1, 9, "A", 7) == ("A", None)
    zet_correctie(c, "tracks", 57, None, None)     # leeg = correctie weg
    assert "57" not in c["tracks"]
    with pytest.raises(ValueError):
        zet_correctie(c, "tracks", 1, "Z", None)


def test_video_opnieuw_maken_met_correcties(tmp_path):
    bron = tmp_path / "bron.mp4"
    maak_bronvideo(bron)
    map_ = tmp_path / "res"
    maak_resultaat(map_)
    # Track 2 is de scheidsrechter: geen team, en dus ook geen bezit voor B.
    (map_ / "correcties.json").write_text('{"tracks": {"2": {"team": "?"}}}')
    stappen = []
    uit = maak_video(bron, map_, {"A": "#c82828", "B": "#2850c8"}, {("A", 3): "Anna"}, {"A": "Thuis"},
                     voortgang=stappen.append)
    assert (map_ / "analyse_origineel.mp4").read_bytes() == b"oude video"
    cap = cv2.VideoCapture(str(map_ / "analyse.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 10
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(5, abs=0.1)
    cap.release()
    # Bal eerst 5 beelden bij A; daarna "laatst bij" de scheidsrechter: die telt niet als B.
    assert uit["procent_van_bekend"]["A"] == 100.0
    assert stappen and stappen[0] == 0


def test_correcties_en_video_via_de_webapp(tmp_path):
    cfg = Config(data_map=tmp_path / "ssd", worker_token="t", gpu_mac="aa:bb:cc:dd:ee:ff")
    app = maak_app(cfg, wek_functie=lambda *a: None, start_planner=False, downloader=lambda *a, **k: None)
    client = TestClient(app)
    db = app.state.db
    maak_bronvideo(cfg.video_map / "w.mp4")
    vid = db.nieuwe_video("Wedstrijd", "upload", "w.mp4", "klaar")
    jid = db.nieuwe_job(vid, {"stap": 2})
    db.job_klaar(jid, {"fps": 10.0, "team_kleuren": {"A": "#c82828", "B": "#2850c8"}})
    maak_resultaat(cfg.resultaat_map / str(jid))

    r = client.put(f"/api/jobs/{jid}/correcties/spelers/1", json={"rugnummer": 12})
    assert r.status_code == 200 and r.json()["spelers"] == {"1": {"rugnummer": 12}}
    client.put(f"/api/jobs/{jid}/correcties/tracks/2", json={"team": "?"})
    assert client.put(f"/api/jobs/{jid}/correcties/tracks/2", json={"team": "Z"}).status_code == 422
    assert client.put(f"/api/jobs/{jid}/correcties/iets/2", json={"team": "A"}).status_code == 400
    d = client.get(f"/api/jobs/{jid}/spelers").json()
    eerste = next(s for s in d["spelers"] if s["speler"] == 1)
    assert eerste["rugnummer"] == 12 and eerste["rugnummer_analyse"] == 3 and eerste["gecorrigeerd"]
    assert d["tracks"] == {"2": {"team": "?"}}

    f = client.get(f"/api/jobs/{jid}/foto/spelers/1.jpg")
    assert f.status_code == 200 and f.content[:2] == b"\xff\xd8"
    assert client.get(f"/api/jobs/{jid}/foto/tracks/2.jpg").status_code == 200
    assert client.get(f"/api/jobs/{jid}/foto/tracks/99.jpg").status_code == 404

    assert client.post(f"/api/jobs/{jid}/video-opnieuw").json()["status"] in ("wachtrij", "bezig", "klaar")
    for _ in range(200):
        st = next(j for j in client.get("/api/jobs").json() if j["id"] == jid)["video_opnieuw"]
        if st["status"] in ("klaar", "fout"):
            break
        time.sleep(0.05)
    assert st["status"] == "klaar", st
    j = next(j for j in client.get("/api/jobs").json() if j["id"] == jid)
    assert j["heeft_origineel"]
    assert client.get(f"/resultaten/{jid}/analyse_origineel.mp4").content == b"oude video"

    client.delete(f"/api/jobs/{jid}/correcties/spelers/1")
    assert lees_correcties(cfg.resultaat_map / str(jid))["spelers"] == {}
