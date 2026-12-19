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
