"""Draait de hele pijplijn op een kunstmatige video met een nep-detector (geen modelgewichten nodig)."""

import csv
import json

import cv2
import numpy as np
import supervision as sv

from korfbal_tracker.detect import FrameDetecties
from korfbal_tracker.pipeline import Instellingen, analyseer

B, H, FPS, N = 320, 240, 10, 40
SPELERS = [  # (start-x, y, kleur BGR, snelheid)
    (20, 60, (40, 40, 210), 2),
    (80, 140, (40, 40, 210), 1),
    (200, 60, (200, 80, 30), -2),
    (260, 140, (200, 80, 30), -1),
]


def kaders(t):
    return [(x + v * t, y, x + v * t + 24, y + 60) for x, y, _, v in SPELERS]


def maak_video(pad):
    schrijver = cv2.VideoWriter(str(pad), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (B, H))
    for t in range(N):
        frame = np.full((H, B, 3), (60, 140, 60), dtype=np.uint8)
        for (x1, y1, x2, y2), (_, _, kleur, _) in zip(kaders(t), SPELERS):
            cv2.rectangle(frame, (x1, y1), (x2, y2), kleur, -1)
        cv2.circle(frame, (160, 30 + t), 4, (255, 255, 255), -1)
        schrijver.write(frame)
    schrijver.release()


class NepDetector:
    """Geeft de echte posities terug, afgeleid uit de tijd in de video."""

    def __init__(self):
        self.t = 0

    def __call__(self, frame):
        # Bepaal t uit de balpositie (wit rondje), zodat volgorde van aanroepen niet uitmaakt.
        wit = np.argwhere(frame.min(axis=2) > 200)
        t = int(round(wit[:, 0].mean())) - 30 if len(wit) else 0
        xyxy = np.array(kaders(t), dtype=float)
        spelers = sv.Detections(xyxy=xyxy, confidence=np.full(len(xyxy), 0.9), class_id=np.zeros(len(xyxy), int))
        bal = sv.Detections(xyxy=np.array([[156, 26 + t, 164, 34 + t]], float), confidence=np.array([0.8]),
                            class_id=np.array([1]))
        return FrameDetecties(spelers=spelers, bal=bal)


def test_pijplijn_eind_tot_eind(tmp_path):
    video = tmp_path / "wedstrijd.mp4"
    maak_video(video)
    uit = tmp_path / "uit"

    s = analyseer(video, uit, NepDetector(), Instellingen(team_leer_beelden=10))

    assert (uit / "analyse.mp4").stat().st_size > 0
    assert (uit / "balbezit.csv").exists()
    assert set(s.balbezit["procent_van_tijd"]) == {"A", "B", "onbekend"}
    assert "gpu_thread_detectie" in s.tijden and "tracking_teams" in s.tijden
    assert s.beelden_geanalyseerd == N
    assert s.beelden_met_bal == N

    with open(uit / "detecties.csv", encoding="utf-8") as f:
        rijen = list(csv.DictReader(f))
    spelers = [r for r in rijen if r["soort"] == "speler"]
    # Vier spelers, vier vaste tracks.
    assert len({r["track_id"] for r in spelers}) == 4
    # Elke track zit (na genoeg stemmen) in één team, en beide teams hebben twee spelers.
    team_per_track = {}
    for r in spelers:
        if r["team"] != "?":
            team_per_track.setdefault(r["track_id"], set()).add(r["team"])
    assert all(len(t) == 1 for t in team_per_track.values())
    assert sorted(json.loads((uit / "samenvatting.json").read_text())["tracks_per_team"].items()) == [
        ("?", 0), ("A", 2), ("B", 2)
    ]


class BatchNepDetector(NepDetector):
    def __init__(self):
        super().__init__()
        self.groepen = []

    def batch(self, frames):
        self.groepen.append(len(frames))
        return [self(f) for f in frames]


def test_pijplijn_stuurt_beelden_in_batches(tmp_path):
    video = tmp_path / "wedstrijd.mp4"
    maak_video(video)
    det = BatchNepDetector()
    s = analyseer(video, tmp_path / "uit", det, Instellingen(team_leer_beelden=10, batch_grootte=8))
    assert s.beelden_geanalyseerd == N
    assert max(det.groepen) == 8
    assert s.beelden_per_seconde > 0
    assert s.tracks_per_team == {"A": 2, "B": 2, "?": 0}


def test_rfdetr_batch_splitst_spelers_en_bal():
    from korfbal_tracker.detect import RFDETRDetector

    class NepModel:
        def predict(self, beelden, threshold, include_source_image=True):
            assert isinstance(beelden, list)
            assert include_source_image is False  # anders kopieert RF-DETR elk beeld nog een keer
            uit = []
            for _ in beelden:
                d = sv.Detections(xyxy=np.array([[0, 0, 10, 20], [5, 5, 8, 8], [1, 1, 4, 4]], float),
                                  confidence=np.array([0.9, 0.5, 0.3]), class_id=np.array([1, 37, 37]))
                d.data["class_name"] = np.array(["person", "sports ball", "sports ball"])
                uit.append(d)
            return uit

    det = object.__new__(RFDETRDetector)
    det.model, det.drempel_speler, det.drempel_bal, det.fp16 = NepModel(), 0.4, 0.25, False
    det.gpu_voorbewerking = True  # zonder CUDA valt hij vanzelf terug op de processor
    resultaat = det.batch([np.zeros((20, 20, 3), np.uint8)] * 3)
    assert len(resultaat) == 3
    assert len(resultaat[0].spelers) == 1
    assert len(resultaat[0].bal) == 1 and resultaat[0].bal.confidence[0] == 0.5


def test_pijplijn_met_korf(tmp_path):
    from korfbal_tracker.korf import Korf

    video = tmp_path / "wedstrijd.mp4"
    maak_video(video)
    aanroepen = []

    def korf_det(frames):
        aanroepen.append(len(frames))
        return [[Korf((150, 20, 170, 40), 0.8)] for _ in frames]

    s = analyseer(video, tmp_path / "uit", NepDetector(), Instellingen(team_leer_beelden=10), korf_detector=korf_det)
    assert sum(aanroepen) == s.korf["zoekbeurten"] == 8  # 4 s video, 2 keer per seconde
    assert s.korf["procent_beelden_met_korf"] == 100.0
    assert s.korf["beelden_bal_bij_korf"] > 0  # de bal start bij de korf
    assert (tmp_path / "uit" / "korven.csv").read_text().count("\n") == N + 1


def test_pijplijn_met_rugnummers(tmp_path, monkeypatch):
    import korfbal_tracker.rugnummer as rugnummer

    monkeypatch.setattr(rugnummer, "MIN_HOOGTE_PX", 30)  # nep-spelers zijn maar 60 px hoog
    video = tmp_path / "wedstrijd.mp4"
    maak_video(video)

    def lezer(uitsnedes):
        breed, uitsnede = uitsnedes  # (brede rugzone, rug-uitsnede)
        rood = uitsnede[..., 2].mean() > uitsnede[..., 0].mean()
        return (7, 0.9) if rood else (12, 0.9)

    s = analyseer(video, tmp_path / "uit", NepDetector(), Instellingen(team_leer_beelden=10), nummer_lezer=lezer)
    r = s.rugnummers
    assert r["tracks_gelezen"] == 4 and r["tracks_met_nummer"] == 4
    alle = sorted(r["nummers_per_team"]["A"] + r["nummers_per_team"]["B"])
    assert alle == [7, 12]
    rijen = list(csv.DictReader(open(tmp_path / "uit" / "rugnummers.csv")))
    assert {int(x["rugnummer"]) for x in rijen} == {7, 12}
    # Beide rode spelers lezen we als 7, tegelijk in beeld: dat kan niet, dus maar één houdt het nummer.
    assert r["spelers_met_nummer"] == 2 and r["spelers"] == 4
    assert r["procent_detecties_met_nummer"] == 50.0
    spelers = [x for x in csv.DictReader(open(tmp_path / "uit" / "detecties.csv")) if x["soort"] == "speler"]
    assert {x["rugnummer"] for x in spelers} == {"7", "12", ""}
    assert all(x["speler"] for x in spelers)
    assert (tmp_path / "uit" / "spelers.csv").read_text().count("\n") == 5
    assert "bezitter_rugnummer" in (tmp_path / "uit" / "balbezit.csv").read_text().splitlines()[0]


def test_rugnummers_buiten_de_selectie_tellen_niet(tmp_path, monkeypatch):
    import korfbal_tracker.rugnummer as rugnummer

    monkeypatch.setattr(rugnummer, "MIN_HOOGTE_PX", 30)
    video = tmp_path / "wedstrijd.mp4"
    maak_video(video)

    def lezer(uitsnedes):
        breed, uitsnede = uitsnedes  # (brede rugzone, rug-uitsnede)
        rood = uitsnede[..., 2].mean() > uitsnede[..., 0].mean()
        return (7, 0.9) if rood else (12, 0.9)

    s = analyseer(video, tmp_path / "uit", NepDetector(), Instellingen(team_leer_beelden=10, toegestane_nummers=[7]),
                  nummer_lezer=lezer)
    alle = s.rugnummers["nummers_per_team"]["A"] + s.rugnummers["nummers_per_team"]["B"]
    assert alle == [7] and s.fps == FPS


def test_verklein_schaalt_alles_mee():
    from korfbal_tracker.balbezit import BalStatus
    from korfbal_tracker.korf import Korf
    from korfbal_tracker.pipeline import _verklein

    frame = np.zeros((1080, 1920, 3), np.uint8)
    spelers = sv.Detections(xyxy=np.array([[100.0, 200, 300, 400]]), tracker_id=np.array([3]))
    bal = sv.Detections.empty()
    status = BalStatus(zichtbaar=False, positie=(1000.0, 500.0), bezitter=3, team=0, seconden_weg=1.0)
    uit = _verklein((frame, spelers, np.array([0]), bal, status, {}, [Korf((10, 20, 30, 40), 0.9)], [7]),
                    0.5, (960, 540))
    assert uit[0].shape == (540, 960, 3)
    assert uit[1].xyxy.tolist() == [[50, 100, 150, 200]] and spelers.xyxy[0, 0] == 100  # origineel onaangetast
    assert uit[4].positie == (500.0, 250.0) and uit[6][0].xyxy == (5, 10, 15, 20)


def test_gpu_voorloper_geeft_fouten_door(tmp_path):
    import pytest

    from korfbal_tracker.pipeline import Tijden, _GpuVoorloper

    class Kapot:
        def __call__(self, frame):
            raise ValueError("GPU stuk")

    gpu = _GpuVoorloper(iter([[np.zeros((4, 4, 3), np.uint8)]]), Kapot(), None, 1, Tijden())
    with pytest.raises(ValueError, match="GPU stuk"):
        list(gpu)
    gpu.stop()


def test_korf_uit_eigen_model(tmp_path):
    video = tmp_path / "wedstrijd.mp4"
    maak_video(video)

    class MetKorf(NepDetector):
        kent_korf = True

        def __call__(self, frame):
            d = super().__call__(frame)
            d.korven = sv.Detections(xyxy=np.array([[150.0, 20, 170, 40]]), confidence=np.array([0.9]))
            return d

    s = analyseer(video, tmp_path / "uit", MetKorf(), Instellingen(team_leer_beelden=10))
    assert s.korf["procent_beelden_met_korf"] == 100.0 and s.korf["beelden_bal_bij_korf"] > 0


def test_nieuw_volgnummer_neemt_rugnummer_over():
    from korfbal_tracker.pipeline import _NummerErfenis
    from korfbal_tracker.rugnummer import RugnummerStemmer
    from korfbal_tracker.teams import TrackTeamStemmer

    nummers, teams = RugnummerStemmer(), TrackTeamStemmer(min_stemmen=1)
    for tid, team in ((1, 0), (3, 0), (4, 1)):
        teams.stem(tid, team)
    for b in (0, 1, 2):
        nummers.gelezen(1, b, 7)
    erf = _NummerErfenis(fps=10)

    def beeld(nr, ids, kaders, team_lijst):
        d = sv.Detections(xyxy=np.array(kaders, float), tracker_id=np.array(ids))
        erf.tik(nr, d, np.array(team_lijst), nummers, teams)

    beeld(10, [1], [[100, 100, 140, 200]], [0])
    # Track 1 verdwijnt; 0,5 s later verschijnen vlakbij track 3 (zelfde team) en track 4 (ander team).
    beeld(15, [3, 4], [[110, 100, 150, 200], [100, 100, 140, 200]], [0, 1])
    assert nummers.nummer(3) == 7 and nummers.nummer(4) is None
    # Ver weg of te laat: geen erfenis.
    beeld(40, [5], [[900, 100, 940, 200]], [0])
    assert nummers.nummer(5) is None


def test_camerapad_rekent_terug_naar_eerste_beeld(tmp_path):
    from korfbal_tracker.pipeline import CameraPad

    pad = CameraPad(tmp_path / "camera.csv")
    schuif = np.array([[1, 0, -10], [0, 1, 0]], dtype=float)  # elk beeld schuift alles 10 px naar links
    for b in range(1, 4):
        pad.stap(b, schuif)
    pad.sluit()
    laatste = list(csv.DictReader(open(tmp_path / "camera.csv")))[-1]
    # x=0 in beeld 3 was x=30 in het eerste beeld.
    assert float(laatste["c"]) == 30.0 and float(laatste["a"]) == 1.0


def test_pijplijn_met_botsort_en_zonder_camera(tmp_path):
    video = tmp_path / "wedstrijd.mp4"
    maak_video(video)
    s = analyseer(video, tmp_path / "a", NepDetector(), Instellingen(team_leer_beelden=10, tracker="botsort"))
    assert s.beelden_geanalyseerd == N and (tmp_path / "a" / "camera.csv").exists()
    s = analyseer(video, tmp_path / "b", NepDetector(), Instellingen(team_leer_beelden=10))
    assert s.beelden_geanalyseerd == N and not (tmp_path / "b" / "camera.csv").exists()  # standaard uit
    s = analyseer(video, tmp_path / "c", NepDetector(), Instellingen(team_leer_beelden=10, camerabeweging=True))
    assert (tmp_path / "c" / "camera.csv").exists()
