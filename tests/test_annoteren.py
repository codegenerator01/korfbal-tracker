"""Annoteren op de Pi, COCO-export en het eigen model op de GPU-pc."""

import io
import json
import zipfile

import cv2
import numpy as np
import pytest
import supervision as sv
from fastapi.testclient import TestClient

from korfbal_tracker.server.annotaties import exporteer_coco, kies_beelden, voorinvulling
from korfbal_tracker.server.app import maak_app
from korfbal_tracker.server.config import Config


def test_kies_beelden_op_raster():
    b = kies_beelden(1000, 10, start=100, raster=2, seed=1)
    assert len(b) == 10 and all(x % 2 == 0 and 100 <= x < 1000 for x in b)
    assert kies_beelden(10, 0) == [] and kies_beelden(5, 3, start=10) == []


def test_voorinvulling_uit_detecties(tmp_path):
    pad = tmp_path / "d.csv"
    pad.write_text("beeld,tijd_s,soort,track_id,team,x1,y1,x2,y2,zekerheid,rugnummer\n"
                   "4,0.1,speler,1,A,1,2,3,4,0.9,\n4,0.1,bal,,,5,5,6,6,0.5,\n6,0.2,speler,1,A,1,2,3,4,0.9,\n")
    v = voorinvulling(pad, {4, 8})
    assert [k["klasse"] for k in v[4]] == ["speler", "bal"] and v[8] == []


def maak_video(pad, n=30):
    w = cv2.VideoWriter(str(pad), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for t in range(n):
        f = np.full((120, 160, 3), t * 8, np.uint8)
        w.write(f)
    w.release()


def test_annoteren_van_begin_tot_dataset(tmp_path):
    cfg = Config(data_map=tmp_path / "ssd", worker_token="x", gpu_mac="")
    client = TestClient(maak_app(cfg, wek_functie=lambda *a: None, start_planner=False))
    video = tmp_path / "w.mp4"
    maak_video(video)
    v = client.post("/api/videos/upload", files={"bestand": ("w.mp4", video.read_bytes(), "video/mp4")}).json()
    assert client.get("/annoteren").status_code == 200

    r = client.post("/api/annotaties", json={"video_id": v["id"], "aantal": 12}).json()
    assert r["nieuw"] >= 10
    assert client.post("/api/annotaties", json={"video_id": v["id"], "aantal": 12}).json()["nieuw"] < 12  # geen dubbelen
    lijst = client.get("/api/annotaties").json()["lijst"]
    eerste = lijst[0]["id"]
    assert client.get(f"/annotaties/beeld/{eerste}").headers["content-type"] == "image/jpeg"
    assert client.get("/api/annotaties-export.zip").status_code == 409  # nog niets klaar

    for a in lijst:
        kaders = [{"klasse": "korf", "x1": 10, "y1": 10, "x2": 40, "y2": 50},
                  {"klasse": "speler", "x1": 60, "y1": 20, "x2": 90, "y2": 110}]
        client.put(f"/api/annotaties/{a['id']}", json={"kaders": kaders, "status": "klaar"})
    assert client.put(f"/api/annotaties/{eerste}", json={"kaders": [{"klasse": "scheids", "x1": 0, "y1": 0, "x2": 1,
                                                                    "y2": 1}]}).status_code == 422
    d = client.get("/api/annotaties").json()
    assert d["tellingen"]["klaar"] == len(lijst) and d["kaders"]["korf"] == len(lijst)

    z = zipfile.ZipFile(io.BytesIO(client.get("/api/annotaties-export.zip").content))
    namen = z.namelist()
    for deel in ("train", "valid", "test"):
        coco = json.loads(z.read(f"{deel}/_annotations.coco.json"))
        assert coco["images"], deel
        assert [c["name"] for c in coco["categories"]] == ["korf", "bal", "speler"]
        assert all(f"{deel}/{im['file_name']}" in namen for im in coco["images"])
        assert all(a["bbox"] == [10, 10, 30, 40] for a in coco["annotations"] if a["category_id"] == 0)


def test_export_is_leesbaar_voor_rfdetr(tmp_path):
    rfdetr_coco = pytest.importorskip("rfdetr.datasets.coco")
    beelden = tmp_path / "b"
    beelden.mkdir()
    rijen = []
    for i in range(1, 13):
        cv2.imwrite(str(beelden / f"{i}.jpg"), np.zeros((50, 60, 3), np.uint8))
        rijen.append({"id": i, "bestand": f"{i}.jpg", "breedte": 60, "hoogte": 50,
                      "kaders": [{"klasse": "bal", "x1": 5, "y1": 5, "x2": 15, "y2": 15}]})
    t = exporteer_coco(rijen, beelden, tmp_path / "ds.zip")
    assert t["kaders"]["bal"] == 12
    zipfile.ZipFile(tmp_path / "ds.zip").extractall(tmp_path / "ds")
    from korfbal_tracker.train import pak_uit

    assert pak_uit(tmp_path / "ds.zip", tmp_path / "uitgepakt").exists()
    if hasattr(rfdetr_coco, "is_valid_coco_dataset"):
        assert rfdetr_coco.is_valid_coco_dataset(str(tmp_path / "ds"))


def test_eigen_model_met_korf(monkeypatch, tmp_path):
    from korfbal_tracker.detect import RFDETRDetector

    class NepModel:
        class_names = ["korf", "bal", "speler"]

        def predict(self, beelden, threshold, include_source_image=True):
            uit = []
            for _ in beelden:
                d = sv.Detections(xyxy=np.array([[0, 0, 10, 20], [5, 5, 8, 8], [30, 1, 40, 12], [50, 1, 60, 12],
                                                 [70, 1, 80, 12]], float),
                                  confidence=np.array([0.9, 0.5, 0.8, 0.6, 0.45]), class_id=np.array([2, 1, 0, 0, 0]))
                d.data["class_name"] = np.array(["speler", "bal", "korf", "korf", "korf"])
                uit.append(d)
            return uit

    det = object.__new__(RFDETRDetector)
    det.model, det.drempel_speler, det.drempel_bal, det.fp16 = NepModel(), 0.4, 0.25, False
    det.gpu_voorbewerking, det.drempel_korf, det.kent_korf = False, 0.4, True
    r = det.batch([np.zeros((20, 20, 3), np.uint8)])[0]
    assert len(r.spelers) == 1 and len(r.bal) == 1
    assert r.korven.confidence.tolist() == [0.8, 0.6]  # hooguit twee, de zekerste

    from korfbal_tracker import train

    monkeypatch.delenv("KORFBAL_CHECKPOINT", raising=False)
    monkeypatch.setattr(train, "MODEL_MAP", tmp_path)
    assert train.eigen_model() is None
    (tmp_path / "korfbal.pth").write_bytes(b"x")
    (tmp_path / "korfbal.json").write_text('{"model": "small"}')
    assert train.eigen_model() == (tmp_path / "korfbal.pth", "small")


def test_onveilige_zip_wordt_geweigerd(tmp_path):
    from korfbal_tracker.train import pak_uit

    with zipfile.ZipFile(tmp_path / "slecht.zip", "w") as z:
        z.writestr("../buiten.txt", "x")
    with pytest.raises(ValueError):
        pak_uit(tmp_path / "slecht.zip", tmp_path / "doel")


def test_training_via_de_knop(tmp_path):
    """Start training in de webapp → worker haalt de dataset, traint (nep) en meldt het resultaat."""
    from korfbal_tracker.worker.worker import Worker

    cfg = Config(data_map=tmp_path / "ssd", worker_token="geheim", gpu_mac="")
    client = TestClient(maak_app(cfg, wek_functie=lambda *a: None, start_planner=False))
    video = tmp_path / "w.mp4"
    maak_video(video)
    v = client.post("/api/videos/upload", files={"bestand": ("w.mp4", video.read_bytes(), "video/mp4")}).json()
    client.post("/api/annotaties", json={"video_id": v["id"], "aantal": 12})
    lijst = client.get("/api/annotaties").json()["lijst"]
    assert client.post("/api/training", json={"epochs": 15}).status_code == 409  # nog niets klaar
    for a in lijst:
        client.put(f"/api/annotaties/{a['id']}", json={"kaders": [{"klasse": "korf", "x1": 10, "y1": 10, "x2": 40, "y2": 50}],
                                                       "status": "klaar"})
    job = client.post("/api/training", json={"epochs": 15, "model": "small"}).json()
    assert job["instellingen"] == {"soort": "training", "model": "small", "epochs": 15, "beelden": len(lijst)}
    assert client.post("/api/training", json={}).status_code == 409  # er loopt er al een

    gezien = {}

    def nep_training(dataset, uit_map, inst, voortgang):
        gezien["namen"] = zipfile.ZipFile(dataset).namelist()
        voortgang(0.5, "trainen: epoch 8 van 15")
        return {"soort": "training", "epochs": inst["epochs"], "beelden": inst["beelden"], "map50": 0.42, "duur_s": 5}

    worker = Worker("http://test", "geheim", tmp_path / "gpu", busy_bestand=tmp_path / "busy",
                    analyse=lambda *a: pytest.fail("geen analyse verwacht"), training=nep_training,
                    client=client, voortgang_interval_s=0)
    worker.http.headers["Authorization"] = "Bearer geheim"
    assert worker.ronde() is True
    assert "train/_annotations.coco.json" in gezien["namen"]
    klaar = client.get(f"/api/jobs").json()[0]
    assert klaar["status"] == "klaar" and klaar["samenvatting"]["map50"] == 0.42
    assert not (tmp_path / "gpu" / "training" / f"dataset-{job['id']}.zip").exists()


def test_voortgang_per_epoch_via_lightning_callback(monkeypatch):
    rt = pytest.importorskip("rfdetr.training")
    pytest.importorskip("pytorch_lightning")
    from types import SimpleNamespace

    from korfbal_tracker.train import _volg_training

    ontvangen = {}
    monkeypatch.setattr(rt, "build_trainer", lambda *a, **k: ontvangen.setdefault("cb", k["extra_callbacks"]))
    meldingen, info = [], {}
    with _volg_training(10, lambda f, t: meldingen.append((f, t)), info):
        rt.build_trainer("config", extra_callbacks=())
    (cb,) = ontvangen["cb"]
    import torch

    cb.on_train_epoch_end(SimpleNamespace(current_epoch=4, callback_metrics={"val/mAP_50": torch.tensor(0.61)}), None)
    assert meldingen == [(0.5, "trainen: epoch 5 van 10 · mAP50 0.61")] and info["map50"] == 0.61


def test_spelers_vooraf_invullen_via_gpu(tmp_path):
    from korfbal_tracker.worker.worker import Worker

    cfg = Config(data_map=tmp_path / "ssd", worker_token="geheim", gpu_mac="")
    client = TestClient(maak_app(cfg, wek_functie=lambda *a: None, start_planner=False))
    video = tmp_path / "w.mp4"
    maak_video(video)
    v = client.post("/api/videos/upload", files={"bestand": ("w.mp4", video.read_bytes(), "video/mp4")}).json()
    client.post("/api/annotaties", json={"video_id": v["id"], "aantal": 4})
    lijst = client.get("/api/annotaties").json()["lijst"]
    a, b = lijst[0]["id"], lijst[1]["id"]
    # a: alleen een korf (klaar); b: heeft al een speler; de rest: leeg
    client.put(f"/api/annotaties/{a}", json={"kaders": [{"klasse": "korf", "x1": 1, "y1": 1, "x2": 9, "y2": 9}], "status": "klaar"})
    client.put(f"/api/annotaties/{b}", json={"kaders": [{"klasse": "speler", "x1": 1, "y1": 1, "x2": 9, "y2": 9}], "status": "klaar"})
    job = client.post("/api/annotaties/spelers-invullen").json()
    assert b not in job["instellingen"]["ids"] and a in job["instellingen"]["ids"]

    def nep(zip_pad, uit_map, inst, voortgang):
        namen = zipfile.ZipFile(zip_pad).namelist()
        assert f"{a}.jpg" in namen
        return {"soort": "voorannoteren", "kaders": {str(a): [[10, 20, 30, 60, 0.9], [0, 0, 5, 5, 0.3]]}}

    worker = Worker("http://test", "geheim", tmp_path / "gpu", busy_bestand=None, voorannoteren=nep, client=client,
                    voortgang_interval_s=0)
    worker.http.headers["Authorization"] = "Bearer geheim"
    assert worker.ronde() is True
    na = client.get(f"/api/annotaties/{a}").json()
    assert [k["klasse"] for k in na["kaders"]] == ["korf", "speler"]  # alleen de zekere speler erbij
    assert na["status"] == "nieuw"  # even nakijken
    assert client.get("/api/jobs").json()[0]["samenvatting"]["aangevuld"] == 1


def test_gecombineerde_detector_neemt_spelers_van_standaardmodel():
    from korfbal_tracker.detect import FrameDetecties, GecombineerdeDetector

    leeg = sv.Detections.empty()
    speler = sv.Detections(xyxy=np.array([[0, 0, 10, 30]], float), confidence=np.array([0.9]))
    bal = sv.Detections(xyxy=np.array([[5, 5, 8, 8]], float), confidence=np.array([0.5]))
    eigen = lambda f: FrameDetecties(spelers=leeg, bal=leeg, korven=bal)  # noqa: E731
    eigen.kent_korf = True
    standaard = lambda f: FrameDetecties(spelers=speler, bal=bal)  # noqa: E731
    d = GecombineerdeDetector(eigen, standaard)
    uit = d(np.zeros((40, 40, 3), np.uint8))
    assert d.kent_korf and len(uit.spelers) == 1 and len(uit.bal) == 1 and len(uit.korven) == 1
