"""Veld: veldmodel, camera volgen, kalibratie en publiek buiten het veld."""

import csv
import json
import shutil
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from korfbal_tracker import veld as V
from korfbal_tracker.server.app import maak_app
from korfbal_tracker.server.config import Config
from korfbal_tracker.server.overlay import Identiteit, pas_toe_op_spelers

B, H, F = 640, 360, 700.0  # beeldmaat en brandpunt van de nep-camera


def _K(f=F):
    return np.array([[f, 0, B / 2], [0, f, H / 2], [0, 0, 1.0]])


def _draai(pan_graden, tilt_graden=0.0):
    p, t = np.radians(pan_graden), np.radians(tilt_graden)
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    return ry @ rx


def _zaal():
    """Een grote 'zaal' met textuur (zodat ORB punten vindt) op het vlak z=1 van de referentiecamera."""
    rng = np.random.default_rng(1)
    beeld = np.full((1400, 3200), 120, np.uint8)
    for _ in range(2500):
        x, y = int(rng.integers(0, 3200)), int(rng.integers(0, 1400))
        kleur = int(rng.integers(0, 255))
        if rng.random() < 0.5:
            cv2.circle(beeld, (x, y), int(rng.integers(3, 25)), kleur, -1)
        else:
            cv2.rectangle(beeld, (x, y), (x + int(rng.integers(5, 60)), y + int(rng.integers(5, 40))), kleur, -1)
    return cv2.GaussianBlur(beeld, (3, 3), 0)


def _render(zaal, rot, f=F):
    """Wat een camera met draaiing ``rot`` (t.o.v. de referentie) ziet."""
    uu, vv = np.meshgrid(np.arange(B), np.arange(H))
    stralen = np.stack([uu, vv, np.ones_like(uu)], -1).reshape(-1, 3) @ np.linalg.inv(_K(f)).T @ rot.T
    schaal = 1100.0
    mx = (stralen[:, 0] / stralen[:, 2] * schaal + 1600).astype(np.float32).reshape(H, B)
    my = (stralen[:, 1] / stralen[:, 2] * schaal + 700).astype(np.float32).reshape(H, B)
    return cv2.remap(zaal, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def test_veldmodel_punten_en_lijnen():
    m = V.VeldModel()
    p = m.punten()
    assert p["paal_l"]["x"] == pytest.approx(40 / 6) and p["paal_l"]["y"] == 10
    assert p["stip_r"]["x"] == pytest.approx(40 - 40 / 6 - 2.5)
    assert m.in_veld(0, 0) and m.in_veld(-0.9, 20.9) and not m.in_veld(-1.5, 10)
    assert m.afstand_korf(40 / 6 + 3, 10) == pytest.approx(3)
    assert len(m.lijnen()) == 6  # buitenlijn, middenlijn, 2 cirkels, 2 strafworpstippen


def test_homografie_uit_punten_en_op_een_lijn():
    h_echt = np.array([[0.05, 0.01, -3], [0.002, 0.08, -9], [0.0001, 0.001, 1]])
    beeld = np.array([[100, 200], [500, 210], [520, 400], [90, 380], [300, 300]], float)
    veld = V.toepassen(h_echt, beeld)
    h, fouten = V.homografie_uit_punten(beeld, veld)
    assert max(fouten) < 1e-6
    with pytest.raises(ValueError):
        V.homografie_uit_punten(beeld[:4], [[0, 0], [1, 0], [2, 0], [3, 0]])


def test_camera_volgen_draaiing_en_brandpunt():
    zaal = _zaal()
    pans = list(np.linspace(0, 25, 26)) + list(np.linspace(25, -20, 46)) + list(np.linspace(-20, 0, 21))
    beelden = [_render(zaal, _draai(p, 0.3 * np.sin(i / 7))) for i, p in enumerate(pans)]
    schatter = V.CameraVolger(B, H)
    for b in beelden:
        schatter.stap(b)
    f = schatter.schat_brandpunt()
    assert f == pytest.approx(F, rel=0.08)

    volger = V.CameraVolger(B, H, brandpunt=f)
    fout = []
    for p, b in zip(pans, beelden):
        st = volger.stap(b)
        assert st.zeker
        pan = np.degrees(np.arctan2(st.rot[0, 2], st.rot[2, 2]))
        fout.append(abs(pan - p))
    assert max(fout) < 1.0
    # Terug bij het begin: bijna geen weglopen dankzij de oude sleutelbeelden.
    assert fout[-1] < 0.3
    assert volger.segmenten == 1


def test_statisch_masker_vindt_scorebord():
    rng = np.random.default_rng(2)
    beelden = []
    for _ in range(12):
        b = rng.integers(0, 255, (H, B), dtype=np.uint8)
        cv2.rectangle(b, (200, 300), (440, 340), 30, -1)
        cv2.putText(b, "UNI 1 0 MID", (210, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 250, 2)
        beelden.append(b)
    m = V.statisch_masker(beelden)
    assert m is not None and m[320, 300] == 0 and m[50, 50] == 255


# ---------- kalibratie en posities: nep-analyse met bekende camerastand ----------

def _nep_analyse(map_, pans, stap=2, f=1400.0, w=1280, h=720):
    """camera_veld.csv/json met bekende draaiingen, detecties met een speler en iemand in het publiek."""
    map_.mkdir(parents=True, exist_ok=True)
    (map_ / V.CAMERA_INFO).write_text(json.dumps({"brandpunt": f, "breedte": w, "hoogte": h}))
    # Camera 12 m achter de dichtbije zijlijn (y=20), 6 m hoog, kijkt naar het midden van het veld.
    k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    camera = np.array([20.0, 32.0, -6.0])  # x, y, z (z omlaag = negatief omhoog)
    kijk = np.array([20.0, 10.0, 0.0]) - camera
    z = kijk / np.linalg.norm(kijk)
    x = np.cross([0, 0, -1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r_wereld = np.stack([x, y, z])  # wereld → referentiecamera

    def veld_naar_pixel(nr_rot, punt):
        p = r_wereld @ (np.array([punt[0], punt[1], 0.0]) - camera)
        q = k @ (nr_rot.T @ p)
        return q[:2] / q[2]

    rots = {}
    with open(map_ / V.CAMERA, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["beeld", "rx", "ry", "rz", "zoom", "zeker", "inliers", "segment"])
        for i, pan in enumerate(pans):
            r = _draai(pan)
            rots[i * stap] = r
            wr.writerow([i * stap, *cv2.Rodrigues(r)[0].ravel(), 1.0, 1, 200, 0])
    det = ["beeld,tijd_s,soort,track_id,team,x1,y1,x2,y2,zekerheid,rugnummer,speler"]
    bezit = ["beeld,tijd_s,bal_zichtbaar,bal_x,bal_y,bezitter_track,bezit_team,seconden_weg"]
    for nr, r in rots.items():
        for track, speler, plek, team in ((1, 1, (12.0, 8.0), "A"), (2, 2, (25.0, 23.5), "B")):
            u, v = veld_naar_pixel(r, plek)
            det.append(f"{nr},{nr / 25:.2f},speler,{track},{team},{u - 20:.1f},{v - 120:.1f},{u + 20:.1f},{v:.1f},0.9,,{speler}")
        bezit.append(f"{nr},{nr / 25:.2f},0,,,,?,0")
    (map_ / "detecties.csv").write_text("\n".join(det) + "\n")
    (map_ / "balbezit.csv").write_text("\n".join(bezit) + "\n")
    return rots, veld_naar_pixel


def test_kalibratie_over_twee_beelden_en_publiek_buiten(tmp_path):
    map_ = tmp_path / "1"
    rots, naar_pixel = _nep_analyse(map_, pans=[-12, -6, 0, 6, 12])
    model = V.VeldModel()
    p = model.punten()
    # Linkerhelft in beeld 0, rechterhelft in beeld 8: geen enkel beeld heeft alle punten.
    punten = []
    for nr, namen in ((0, ["hoek_lv", "hoek_ld", "paal_l", "midden_v"]), (8, ["hoek_rv", "hoek_rd", "paal_r"])):
        for naam in namen:
            u, v = naar_pixel(rots[nr], (p[naam]["x"], p[naam]["y"]))
            punten.append({"beeld": nr, "naam": naam, "x": u, "y": v})
    V.schrijf_kalibratie(map_, {"lengte": 40, "breedte": 20, "marge": 1.0, "punten": punten})
    uit = V.schrijf_posities(map_)
    assert uit["gemiddelde_fout_m"] < 0.05
    assert uit["buiten_tracks"] == [2] and uit["buiten_spelers"] == [2]

    with open(map_ / V.POSITIES) as fh:
        rijen = [r for r in csv.DictReader(fh) if r["track_id"] == "1"]
    for r in rijen:  # de speler staat op (12, 8): in élk beeld, ook waar geen punten zijn gezet
        assert float(r["veld_x"]) == pytest.approx(12.0, abs=0.05)
        assert float(r["veld_y"]) == pytest.approx(8.0, abs=0.05)
        assert r["in_veld"] == "1"

    kijker = V.VeldKijker(map_)
    stukken = kijker.lijnen_in_beeld(4)
    assert stukken and all(len(s) >= 2 for s in stukken)
    # De hoek linksboven landt waar hij hoort.
    g = kijker.veld_naar_beeld(4)
    u, v, w = g @ np.array([0.0, 0.0, 1.0])
    assert w > 0 and np.allclose([u / w, v / w], naar_pixel(rots[4], (0, 0)), atol=0.5)


def test_identiteit_verbergt_buiten_veld_tenzij_gecorrigeerd():
    c = {"spelers": {"5": {"team": "A"}}, "tracks": {}}
    ident = Identiteit(c, buiten_tracks=[9], buiten_spelers=[5, 6])
    assert ident(9, None, "B", 4) == ("x", None)
    assert ident(10, 6, "B", 4) == ("x", None)
    assert ident(11, 5, "B", 4) == ("A", 4)      # jij zei: dit is wél een speler
    spelers = [{"speler": 5, "team": "B", "rugnummer": 4}, {"speler": 6, "team": "A", "rugnummer": 2}]
    uit = pas_toe_op_spelers(spelers, c, buiten_spelers=[5, 6])
    assert [s["team"] for s in uit] == ["A", "x"] and all(s["buiten_veld"] for s in uit)


# ---------- webapp ----------

@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg nodig")
def test_veld_api_kalibreren_volgen_en_tijdlijn(tmp_path):
    cfg = Config(data_map=tmp_path / "data", worker_token="t")
    app = maak_app(cfg, wek_functie=lambda *a: None, start_planner=False)
    client = TestClient(app)
    db = app.state.db

    # Bronvideo: de nep-zaal, camera draait langzaam.
    zaal = _zaal()
    cfg.video_map.mkdir(parents=True, exist_ok=True)
    pad = cfg.video_map / "zaal.mp4"
    schrijver = cv2.VideoWriter(str(pad), cv2.VideoWriter_fourcc(*"mp4v"), 25, (B, H))
    pans = np.concatenate([np.linspace(0, 15, 40), np.linspace(15, 0, 40)])
    for p in pans:
        schrijver.write(cv2.cvtColor(_render(zaal, _draai(p)), cv2.COLOR_GRAY2BGR))
    schrijver.release()
    vid = db.nieuwe_video("zaal", "upload", "zaal.mp4", "klaar")
    job_id = db.nieuwe_job(vid, {"stap": 2})
    map_ = cfg.resultaat_map / str(job_id)
    map_.mkdir(parents=True)
    det = ["beeld,tijd_s,soort,track_id,team,x1,y1,x2,y2,zekerheid,rugnummer,speler"]
    bezit = ["beeld,tijd_s,bal_zichtbaar,bal_x,bal_y,bezitter_track,bezit_team,seconden_weg"]
    for nr in range(0, len(pans), 2):
        det.append(f"{nr},{nr / 25:.2f},speler,1,A,300,150,330,250,0.9,7,1")
        bezit.append(f"{nr},{nr / 25:.2f},0,,,,?,0")
    (map_ / "detecties.csv").write_text("\n".join(det) + "\n")
    (map_ / "balbezit.csv").write_text("\n".join(bezit) + "\n")

    assert client.get("/veld").status_code == 200
    info = client.get(f"/api/jobs/{job_id}/veld").json()
    assert info["beelden"] == {"eerste": 0, "laatste": 78, "stap": 2, "aantal": 40}
    assert info["veld"] is None and "hoek_lv" in info["model"]["punten"]
    assert client.get(f"/api/jobs/{job_id}/veld/beeld/10.jpg").headers["content-type"] == "image/jpeg"

    assert client.post(f"/api/jobs/{job_id}/veld/volgen").status_code == 409  # nog geen punten
    punten = [{"beeld": 0, "naam": n, "x": x, "y": y} for n, (x, y) in
              {"hoek_lv": (100, 100), "hoek_rv": (540, 100), "hoek_rd": (600, 330), "hoek_ld": (40, 330)}.items()]
    assert client.put(f"/api/jobs/{job_id}/veld/kalibratie",
                      json={"punten": [{**punten[0], "naam": "bestaat_niet"}]}).status_code == 400
    r = client.put(f"/api/jobs/{job_id}/veld/kalibratie", json={"punten": punten}).json()
    assert max(r["voorbeeld"]["0"]["fouten"]) < 1e-6

    client.post(f"/api/jobs/{job_id}/veld/volgen")
    for _ in range(300):
        st = client.get(f"/api/jobs/{job_id}/veld").json()["status"]
        if st["status"] in ("klaar", "fout"):
            break
        time.sleep(0.1)
    assert st["status"] == "klaar", st
    info = client.get(f"/api/jobs/{job_id}/veld").json()
    assert info["veld"]["gemiddelde_fout_m"] < 0.2 and info["camera"]["gemeten"] > 10
    stand = client.get(f"/api/jobs/{job_id}/veld/stand/40").json()
    assert stand["segment"] == 0 and len(stand["veld_naar_beeld"]) == 9
    t = client.get(f"/api/jobs/{job_id}/veld/tijdlijn", params={"van": 0, "tot": 20}).json()
    assert [b["nr"] for b in t["beelden"]] == list(range(0, 21, 2))
    speler = t["beelden"][0]["s"][0]
    assert speler[:4] == [1, 1, "A", 7] and len(speler) == 7
    assert client.get(f"/resultaten/{job_id}/veldposities.csv").status_code == 200
    jobs = {j["id"]: j for j in client.get("/api/jobs").json()}
    assert jobs[job_id]["heeft_veld"]

    # Video opnieuw maken tekent nu ook de veldlijnen (en verbergt publiek).
    client.post(f"/api/jobs/{job_id}/video-opnieuw")
    for _ in range(300):
        st = app.state.overlay.openbaar(job_id)
        if st["status"] in ("klaar", "fout"):
            break
        time.sleep(0.1)
    assert st["status"] == "klaar", st
    assert (map_ / "analyse.mp4").stat().st_size > 1000
