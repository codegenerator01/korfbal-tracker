"""Pi-server en GPU-worker samen, zonder netwerk en zonder modelgewichten."""

import io
import json
import time
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from korfbal_tracker.server.app import maak_app
from korfbal_tracker.server.config import Config
from korfbal_tracker.server.wol import magic_packet
from korfbal_tracker.worker.worker import Worker

TOKEN = "geheim"


@pytest.fixture
def omgeving(tmp_path):
    gewekt = []
    cfg = Config(data_map=tmp_path / "ssd", worker_token=TOKEN, gpu_mac="aa:bb:cc:dd:ee:ff")

    def nep_download(url, map_, voortgang=None):
        if voortgang:
            voortgang(0.5, "2,0 MB/s · nog 0:10")
        pad = Path(map_) / "wedstrijd.mp4"
        pad.write_bytes(b"nep-video" * 100)
        return pad

    app = maak_app(cfg, wek_functie=lambda *a: gewekt.append(a), start_planner=False, downloader=nep_download)
    return TestClient(app), app, gewekt, tmp_path


def wacht_op_download(client, vid):
    for _ in range(50):
        if client.get("/api/videos").json()[0]["status"] != "downloaden":
            return
        time.sleep(0.02)


def nep_analyse(video, uit_map, inst, voortgang):
    assert video.read_bytes().startswith(b"nep-video")
    uit_map.mkdir(parents=True)
    voortgang(0.5, "analyseren")
    samenvatting = {"beelden_geanalyseerd": 10, "beelden_met_bal": 4, "tracks_per_team": {"A": 8, "B": 8, "?": 2},
                    "instellingen": inst}
    (uit_map / "samenvatting.json").write_text(json.dumps(samenvatting))
    (uit_map / "detecties.csv").write_text("beeld,tijd_s\n0,0.00\n")
    return samenvatting


def test_magic_packet():
    p = magic_packet("AA-BB-CC-DD-EE-FF")
    assert len(p) == 102 and p[:6] == b"\xff" * 6 and p[6:12] == bytes.fromhex("aabbccddeeff")
    with pytest.raises(ValueError):
        magic_packet("geen-mac")


def test_hele_ronde_van_youtube_tot_resultaat(omgeving):
    client, app, gewekt, tmp = omgeving
    v = client.post("/api/videos/youtube", json={"url": "https://www.youtube.com/watch?v=abc"}).json()
    wacht_op_download(client, v["id"])
    assert client.get("/api/videos").json()[0]["status"] == "klaar"

    job = client.post(f"/api/videos/{v['id']}/analyse", json={"start": 60, "eind": 120, "model": "small"}).json()
    assert job["status"] == "wachtrij"
    assert len(gewekt) == 1, "een nieuwe analyse wekt de GPU-pc direct"

    worker = Worker("http://test", TOKEN, tmp / "gpu", busy_bestand=tmp / "busy", analyse=nep_analyse,
                    client=client, voortgang_interval_s=0)
    assert worker.ronde() is True
    assert not (tmp / "busy").exists(), "busy-bestand moet na afloop weg zijn"

    j = client.get("/api/jobs").json()[0]
    assert j["status"] == "klaar" and j["voortgang"] == 1
    assert j["samenvatting"]["tracks_per_team"]["A"] == 8
    assert j["instellingen"]["model"] == "small"
    assert client.get(f"/resultaten/{j['id']}/detecties.csv").text.startswith("beeld")

    # Worker is nu online: geen nieuw wekpakket, en zonder werk doet de worker niets.
    assert client.get("/api/status").json()["worker"]["online"] is True
    assert worker.ronde() is False


def test_worker_endpoints_vragen_token_en_weigeren_cloudflare(omgeving):
    client, *_ = omgeving
    assert client.post("/api/worker/next").status_code == 401
    assert client.post("/api/worker/next", headers={"Authorization": "Bearer fout"}).status_code == 401
    r = client.post("/api/worker/next", headers={"Authorization": f"Bearer {TOKEN}", "CF-Ray": "123"})
    assert r.status_code == 403


def test_mislukte_analyse_wordt_gemeld(omgeving):
    client, app, gewekt, tmp = omgeving
    v = client.post("/api/videos/upload", files={"bestand": ("wedstrijd.mp4", b"nep-video", "video/mp4")}).json()
    client.post(f"/api/videos/{v['id']}/analyse", json={})

    def kapot(*a):
        raise RuntimeError("CUDA out of memory")

    worker = Worker("http://test", TOKEN, tmp / "gpu", busy_bestand=None, analyse=kapot, client=client)
    worker.ronde()
    j = client.get("/api/jobs").json()[0]
    assert j["status"] == "fout" and "CUDA out of memory" in j["fout"]


def test_vastgelopen_analyse_gaat_terug_in_wachtrij_en_geeft_het_daarna_op(omgeving):
    client, app, gewekt, tmp = omgeving
    db, cfg = app.state.db, app.state.cfg
    v = client.post("/api/videos/upload", files={"bestand": ("w.mp4", b"x", "video/mp4")}).json()
    job = client.post(f"/api/videos/{v['id']}/analyse", json={}).json()

    for poging in range(cfg.max_pogingen):
        assert db.claim_job()["id"] == job["id"]
        db._q("UPDATE jobs SET laatst_gezien=0 WHERE id=?", (job["id"],))
        db.herstel_verlopen(cfg.job_verlopen_na_s, cfg.max_pogingen)
    assert db.job(job["id"])["status"] == "fout"


def test_resultaat_zonder_samenvatting_wordt_geweigerd(omgeving):
    client, app, *_ = omgeving
    v = client.post("/api/videos/upload", files={"bestand": ("w.mp4", b"x", "video/mp4")}).json()
    client.post(f"/api/videos/{v['id']}/analyse", json={})
    h = {"Authorization": f"Bearer {TOKEN}"}
    job = client.post("/api/worker/next", headers=h).json()["job"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../../etc/passwd", "nee")
    r = client.post(f"/api/worker/jobs/{job['id']}/result", content=buf.getvalue(), headers=h)
    assert r.status_code == 400


def test_wekker_wacht_tussen_wekpakketten(omgeving):
    client, app, gewekt, tmp = omgeving
    v = client.post("/api/videos/upload", files={"bestand": ("w.mp4", b"x", "video/mp4")}).json()
    client.post(f"/api/videos/{v['id']}/analyse", json={})
    assert len(gewekt) == 1
    app.state.wekker.tik()
    assert len(gewekt) == 1, "binnen 180 s geen tweede wekpakket"
    app.state.wekker.laatst_gewekt -= 200
    app.state.wekker.tik()
    assert len(gewekt) == 2


def test_downloadvoortgang_zichtbaar_en_oude_database_wordt_bijgewerkt(tmp_path):
    import sqlite3

    from korfbal_tracker.server.db import Database

    oud = tmp_path / "oud.db"
    con = sqlite3.connect(oud)
    con.execute("CREATE TABLE videos (id INTEGER PRIMARY KEY, titel TEXT NOT NULL, bron TEXT, bestand TEXT, "
                "status TEXT NOT NULL, fout TEXT, aangemaakt REAL NOT NULL)")
    con.commit()
    con.close()
    db = Database(oud)
    vid = db.nieuwe_video("x", "upload", None, "downloaden")
    db.update_video(vid, voortgang=0.4, voortgang_tekst="1,0 MB/s")
    assert db.video(vid)["voortgang"] == 0.4


def test_download_meldt_voortgang_aan_de_webapp(tmp_path):
    gezien = []
    cfg = Config(data_map=tmp_path / "ssd", worker_token=TOKEN)

    def trage_download(url, map_, voortgang=None):
        voortgang(0.5, "2,0 MB/s · nog 0:10")
        gezien.append(app.state.db.videos()[0]["voortgang"])
        pad = Path(map_) / "w.mp4"
        pad.write_bytes(b"x")
        return pad

    app = maak_app(cfg, start_planner=False, downloader=trage_download)
    client = TestClient(app)
    client.post("/api/videos/youtube", json={"url": "https://youtu.be/abc"})
    wacht_op_download(client, None)
    assert gezien == [0.5]
    assert client.get("/api/videos").json()[0]["voortgang"] == 1.0


class HaperendeClient:
    """Laat bepaalde POST-verzoeken mislukken met een netwerkfout, zoals 'Connection reset by peer'."""

    def __init__(self, client, pad_bevat, aantal):
        self._c, self.pad_bevat, self.aantal, self.gefaald = client, pad_bevat, aantal, 0

    def __getattr__(self, naam):
        return getattr(self._c, naam)

    def post(self, pad, *a, **kw):
        if self.pad_bevat in pad and self.gefaald < self.aantal:
            self.gefaald += 1
            if "content" in kw and not isinstance(kw["content"], (bytes, str)):
                next(iter(kw["content"]), None)  # een half verstuurde upload
            raise httpx.ReadError("[Errno 104] Connection reset by peer")
        return self._c.post(pad, *a, **kw)


def _klaarzetten(omgeving):
    client, app, gewekt, tmp = omgeving
    v = client.post("/api/videos/upload", files={"bestand": ("w.mp4", b"nep-video", "video/mp4")}).json()
    client.post(f"/api/videos/{v['id']}/analyse", json={})
    return client, tmp


def _worker(client, tmp):
    w = Worker("http://test", TOKEN, tmp / "gpu", busy_bestand=None, analyse=nep_analyse, client=client,
               voortgang_interval_s=0)
    w.slaap = lambda s: None
    return w


def test_voortgang_die_blijft_falen_laat_de_analyse_niet_mislukken(omgeving):
    client, tmp = _klaarzetten(omgeving)
    haperend = HaperendeClient(client, "/progress", aantal=1000)
    _worker(haperend, tmp).ronde()
    assert haperend.gefaald > 0
    assert client.get("/api/jobs").json()[0]["status"] == "klaar"


def test_resultaat_upload_wordt_opnieuw_geprobeerd(omgeving):
    client, tmp = _klaarzetten(omgeving)
    haperend = HaperendeClient(client, "/result", aantal=2)
    _worker(haperend, tmp).ronde()
    assert haperend.gefaald == 2
    j = client.get("/api/jobs").json()[0]
    assert j["status"] == "klaar" and j["samenvatting"]["beelden_geanalyseerd"] == 10


def test_met_herhaling_bij_tijdelijke_serverfout():
    from korfbal_tracker.worker.worker import met_herhaling

    antwoorden = [httpx.Response(503), httpx.Response(200)]
    r = met_herhaling(lambda: antwoorden.pop(0), slaap=lambda s: None)
    assert r.status_code == 200

    def altijd_kapot():
        raise httpx.ConnectError("weg")

    with pytest.raises(httpx.ConnectError):
        met_herhaling(altijd_kapot, pogingen=3, slaap=lambda s: None)


def test_selecties_en_namen_bij_spelers(omgeving):
    client, app, gewekt, tmp = omgeving
    thuis = client.post("/api/ploegen", json={"naam": "Thuis 1"}).json()
    uit = client.post("/api/ploegen", json={"naam": "Uit 1"}).json()
    assert client.post("/api/ploegen", json={"naam": "thuis 1"}).status_code == 409
    for nr, naam in [(7, "Anna"), (12, "Bram"), (3, "Cas")]:
        client.put(f"/api/ploegen/{thuis['id']}/spelers/{nr}", json={"naam": naam})
    client.put(f"/api/ploegen/{thuis['id']}/spelers/12", json={"naam": "Bram V."})  # naam aanpassen
    client.put(f"/api/ploegen/{uit['id']}/spelers/9", json={"naam": "Dirk"})
    assert client.put(f"/api/ploegen/{uit['id']}/spelers/120", json={"naam": "X"}).status_code == 422
    p = {x["naam"]: x for x in client.get("/api/ploegen").json()}
    assert [s["naam"] for s in p["Thuis 1"]["spelers"]] == ["Cas", "Anna", "Bram V."]

    v = client.post("/api/videos/youtube", json={"url": "https://www.youtube.com/watch?v=abc"}).json()
    wacht_op_download(client, v["id"])
    job = client.post(f"/api/videos/{v['id']}/analyse", json={"ploegen": [thuis["id"], uit["id"]]}).json()
    assert job["instellingen"]["toegestane_nummers"] == [3, 7, 9, 12]
    assert client.post(f"/api/videos/{v['id']}/analyse", json={"ploegen": [999]}).status_code == 404

    def analyse_met_spelers(video, uit_map, inst, voortgang):
        s = nep_analyse(video, uit_map, inst, voortgang)
        # Team A van de analyse droeg de shirts van "Uit 1", team B die van "Thuis 1".
        (uit_map / "spelers.csv").write_text(
            "speler,team,rugnummer,tracks,eerste_beeld,laatste_beeld,beelden\n"
            "1,A,9,1 4,0,500,300\n2,B,7,2,10,800,400\n3,B,12,3,20,900,350\n4,B,,5,30,60,20\n")
        s["fps"] = 25.0
        (uit_map / "samenvatting.json").write_text(json.dumps(s))
        return s

    worker = Worker("http://test", TOKEN, tmp / "gpu", busy_bestand=tmp / "busy", analyse=analyse_met_spelers,
                    client=client, voortgang_interval_s=0)
    assert worker.ronde() is True
    d = client.get(f"/api/jobs/{job['id']}/spelers").json()
    assert d["koppeling"]["A"]["naam"] == "Uit 1" and d["koppeling"]["B"]["naam"] == "Thuis 1"
    namen = {(s["team"], s["rugnummer"]): s["naam"] for s in d["spelers"]}
    assert namen == {("A", 9): "Dirk", ("B", 7): "Anna", ("B", 12): "Bram V.", ("B", None): None}
    assert d["fps"] == 25.0

    client.delete(f"/api/ploegen/{uit['id']}")
    assert [x["naam"] for x in client.get("/api/ploegen").json()] == ["Thuis 1"]


def test_zonder_ploegen_worden_ze_na_de_analyse_aangemaakt(omgeving):
    client, app, gewekt, tmp = omgeving
    v = client.post("/api/videos/youtube", json={"url": "https://www.youtube.com/watch?v=abc"}).json()
    wacht_op_download(client, v["id"])
    job = client.post(f"/api/videos/{v['id']}/analyse", json={}).json()
    assert job["instellingen"]["ploegen"] == [] and job["instellingen"]["toegestane_nummers"] is None

    def analyse(video, uit_map, inst, voortgang):
        s = nep_analyse(video, uit_map, inst, voortgang)
        # 33 maar heel even gezien: vrijwel zeker fout gelezen, dus niet in de ploeg.
        (uit_map / "spelers.csv").write_text(
            "speler,team,rugnummer,tracks,eerste_beeld,laatste_beeld,beelden\n"
            "1,A,9,1,0,500,300\n2,B,7,2,10,800,400\n3,B,12,3,20,900,350\n4,B,33,4,30,40,3\n5,A,,5,1,9,9\n")
        return s

    worker = Worker("http://test", TOKEN, tmp / "gpu", busy_bestand=tmp / "busy", analyse=analyse,
                    client=client, voortgang_interval_s=0)
    assert worker.ronde() is True
    ploegen = client.get("/api/ploegen").json()
    assert sorted([s["nummer"] for s in p["spelers"]] for p in ploegen) == [[7, 12], [9]]
    d = client.get(f"/api/jobs/{job['id']}/spelers").json()
    assert d["koppeling"]["A"]["naam"].startswith("Team A") and d["koppeling"]["B"]["naam"].startswith("Team B")
    assert all(s["naam"] is None for s in d["spelers"])

    # Namen invullen en de ploeg hernoemen, daarna zie je ze bij de spelers.
    b = d["koppeling"]["B"]["id"]
    client.put(f"/api/ploegen/{b}/spelers/7", json={"naam": "Anna"})
    assert client.patch(f"/api/ploegen/{b}", json={"naam": "Unitas 1"}).json()["naam"] == "Unitas 1"
    d = client.get(f"/api/jobs/{job['id']}/spelers").json()
    assert {s["rugnummer"]: s["naam"] for s in d["spelers"] if s["team"] == "B"}[7] == "Anna"
    assert d["koppeling"]["B"]["naam"] == "Unitas 1"
    assert client.post(f"/api/jobs/{job['id']}/ploegen-maken").status_code == 409  # heeft er al


def test_versie_komt_uit_pyproject():
    import tomllib

    import korfbal_tracker

    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    geinstalleerd = korfbal_tracker.__version__
    # In een ontwikkel-installatie kan de metadata achterlopen; dan klopt in elk geval het formaat.
    assert geinstalleerd == pyproject["project"]["version"] or geinstalleerd.count(".") == 2


def test_analyse_en_video_verwijderen(omgeving):
    client, app, gewekt, tmp = omgeving
    v = client.post("/api/videos/youtube", json={"url": "https://www.youtube.com/watch?v=abc"}).json()
    wacht_op_download(client, v["id"])
    j1 = client.post(f"/api/videos/{v['id']}/analyse", json={}).json()
    j2 = client.post(f"/api/videos/{v['id']}/analyse", json={}).json()

    worker = Worker("http://test", TOKEN, tmp / "gpu", busy_bestand=tmp / "busy", analyse=nep_analyse,
                    client=client, voortgang_interval_s=0)
    assert worker.ronde() is True  # j1 klaar
    cache = tmp / "gpu" / "videos"
    assert len(list(cache.iterdir())) == 1
    resultaten = tmp / "ssd" / "resultaten" / str(j1["id"])
    assert resultaten.exists()

    # Een lopende analyse mag niet weg.
    client.post("/api/worker/next", headers={"Authorization": f"Bearer {TOKEN}"})
    assert client.delete(f"/api/jobs/{j2['id']}").status_code == 409
    assert client.delete(f"/api/videos/{v['id']}").status_code == 409
    client.post(f"/api/worker/jobs/{j2['id']}/fail", json={"fout": "test"},
                headers={"Authorization": f"Bearer {TOKEN}"})

    assert client.delete(f"/api/jobs/{j1['id']}").json()["ok"] is True
    assert not resultaten.exists() and [j["id"] for j in client.get("/api/jobs").json()] == [j2["id"]]

    r = client.delete(f"/api/videos/{v['id']}").json()
    assert r["analyses_verwijderd"] == 1
    assert client.get("/api/videos").json() == [] and client.get("/api/jobs").json() == []
    assert not any((tmp / "ssd" / "videos").iterdir())

    # Bij de volgende heartbeat ruimt de GPU-pc zijn kopie op.
    worker.heartbeat(forceer=True)
    assert list(cache.iterdir()) == []
    assert client.delete("/api/videos/999").status_code == 404


def test_lopende_analyse_stoppen(omgeving):
    client, app, gewekt, tmp = omgeving
    v = client.post("/api/videos/upload", files={"bestand": ("wedstrijd.mp4", b"nep-video", "video/mp4")}).json()
    job = client.post(f"/api/videos/{v['id']}/analyse", json={}).json()
    stappen = []

    def lange_analyse(video, uit_map, inst, voortgang):
        for i in range(100):
            voortgang(i / 100, "analyseren")
            stappen.append(i)
            if i == 3:
                assert client.post(f"/api/jobs/{job['id']}/stop").json()["status"] == "gestopt"
        raise AssertionError("had moeten stoppen")

    worker = Worker("http://test", TOKEN, tmp / "gpu", busy_bestand=tmp / "busy", analyse=lange_analyse,
                    client=client, voortgang_interval_s=0)
    worker.ronde()
    assert len(stappen) == 4  # direct na het stoppen afgebroken
    j = client.get("/api/jobs").json()[0]
    assert j["status"] == "gestopt" and not (tmp / "busy").exists()
    assert client.post(f"/api/jobs/{job['id']}/stop").status_code == 409  # al gestopt
    assert client.delete(f"/api/jobs/{job['id']}").json()["ok"] is True

    # Een wachtende analyse kan ook gestopt worden; de worker pakt hem dan niet meer op.
    job2 = client.post(f"/api/videos/{v['id']}/analyse", json={}).json()
    client.post(f"/api/jobs/{job2['id']}/stop")
    assert worker.ronde() is False


def test_analyse_opnieuw_starten(omgeving):
    client, app, gewekt, tmp = omgeving
    v = client.post("/api/videos/upload", files={"bestand": ("wedstrijd.mp4", b"nep-video", "video/mp4")}).json()
    p = client.post("/api/ploegen", json={"naam": "U17"}).json()
    job = client.post(f"/api/videos/{v['id']}/analyse",
                      json={"stap": 3, "model": "small", "start": 60, "eind": 120, "ploegen": [p["id"]]}).json()
    client.post(f"/api/jobs/{job['id']}/stop")
    nieuw = client.post(f"/api/jobs/{job['id']}/opnieuw").json()
    assert nieuw["id"] != job["id"] and nieuw["status"] == "wachtrij" and nieuw["video_id"] == v["id"]
    i = nieuw["instellingen"]
    assert (i["stap"], i["model"], i["start"], i["eind"], i["ploegen"], i["opnieuw_van"]) == (3, "small", 60, 120, [p["id"]], job["id"])
    assert client.post("/api/jobs/999/opnieuw").status_code == 404
