"""Een wedstrijdvideo analyseren: detecteren, volgen, teams indelen en het resultaat wegschrijven.

Uitvoer in de map die je opgeeft:
- ``analyse.mp4``: de video met kaders, track-ID en teamkleur per speler en de bal.
- ``detecties.csv``: per beeld elke speler en de bal, met positie, track-ID en team.
- ``samenvatting.json``: instellingen, aantal tracks per team en hoe vaak de bal gezien is.
"""

from __future__ import annotations

import csv
import json
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import supervision as sv
from tqdm import tqdm

from .detect import Detector
from .teams import ONBEKEND, TeamIndeler, TrackTeamStemmer, romp_uitsnede

TEAM_NAMEN = {0: "A", 1: "B", ONBEKEND: "?"}
GRIJS = sv.Color(r=160, g=160, b=160)
BAL_KLEUR = sv.Color(r=255, g=215, b=0)


@dataclass
class Instellingen:
    start_s: float = 0.0
    eind_s: float | None = None
    stap: int = 1
    """Analyseer elk n-de beeld (2 = twee keer zo snel, maar minder vloeiend volgen)."""
    team_leer_beelden: int = 40
    """Aantal beelden, gelijk verspreid over het fragment, om de shirtkleuren uit te leren."""
    schrijf_video: bool = True


@dataclass
class Samenvatting:
    video: str
    beelden_geanalyseerd: int = 0
    beelden_met_bal: int = 0
    tracks_per_team: dict[str, int] = field(default_factory=dict)
    instellingen: dict = field(default_factory=dict)


def _beeld_bereik(info: sv.VideoInfo, inst: Instellingen) -> tuple[int, int]:
    start = int(inst.start_s * info.fps)
    eind = info.total_frames if inst.eind_s is None else min(int(inst.eind_s * info.fps), info.total_frames)
    if start >= eind:
        raise ValueError("Het gekozen fragment is leeg: controleer start en eind.")
    return start, eind


Voortgang = Callable[[float, str], None]
"""Wordt aangeroepen met (fractie 0..1, omschrijving), bijvoorbeeld om de Pi op de hoogte te houden."""


def _geen_voortgang(fractie: float, stap: str) -> None:
    pass


def leer_teams(video: Path, detector: Detector, inst: Instellingen, voortgang: Voortgang = _geen_voortgang) -> TeamIndeler:
    """Leert de twee shirtkleuren uit een steekproef van beelden verspreid over het fragment."""
    info = sv.VideoInfo.from_video_path(str(video))
    start, eind = _beeld_bereik(info, inst)
    stap = max((eind - start) // max(inst.team_leer_beelden, 1), 1)
    uitsnedes = []
    beelden = sv.get_video_frames_generator(str(video), stride=stap, start=start, end=eind)
    totaal = max((eind - start) // stap, 1)
    for i, frame in enumerate(tqdm(beelden, desc="Shirtkleuren leren", total=totaal)):
        voortgang(0.05 * i / totaal, "shirtkleuren leren")
        det = detector(frame).spelers
        for xyxy in det.xyxy:
            u = romp_uitsnede(frame, xyxy)
            if u is not None:
                uitsnedes.append(u)
    indeler = TeamIndeler()
    indeler.train(uitsnedes)
    return indeler


def analyseer(
    video: Path,
    uitvoer_map: Path,
    detector: Detector,
    inst: Instellingen | None = None,
    voortgang: Voortgang = _geen_voortgang,
) -> Samenvatting:
    inst = inst or Instellingen()
    video = Path(video)
    uitvoer_map = Path(uitvoer_map)
    uitvoer_map.mkdir(parents=True, exist_ok=True)

    info = sv.VideoInfo.from_video_path(str(video))
    start, eind = _beeld_bereik(info, inst)

    indeler = leer_teams(video, detector, inst, voortgang)
    team_kleuren = [sv.Color(r=r, g=g, b=b) for (b, g, r) in indeler.team_kleuren_bgr()]

    from trackers import ByteTrackTracker

    tracker = ByteTrackTracker(frame_rate=info.fps / inst.stap)
    stemmer = TrackTeamStemmer()

    uit_info = sv.VideoInfo(width=info.width, height=info.height, fps=max(round(info.fps / inst.stap), 1))
    kader = sv.BoxAnnotator(thickness=2)
    label = sv.LabelAnnotator(text_scale=0.5, text_padding=3)
    bal_teken = sv.TriangleAnnotator(base=18, height=16, color=BAL_KLEUR)

    samenvatting = Samenvatting(video=str(video), instellingen=asdict(inst))
    csv_pad = uitvoer_map / "detecties.csv"
    video_pad = uitvoer_map / "analyse.mp4"

    with open(csv_pad, "w", newline="", encoding="utf-8") as f:
        schrijver = csv.writer(f)
        schrijver.writerow(["beeld", "tijd_s", "soort", "track_id", "team", "x1", "y1", "x2", "y2", "zekerheid"])

        sink_ctx = sv.VideoSink(str(video_pad), uit_info) if inst.schrijf_video else nullcontext()
        with sink_ctx as sink:
            beelden = sv.get_video_frames_generator(str(video), stride=inst.stap, start=start, end=eind)
            totaal = max((eind - start) // inst.stap, 1)
            for i, frame in enumerate(tqdm(beelden, desc="Analyseren", total=totaal)):
                voortgang(0.05 + 0.95 * i / totaal, "analyseren")
                nr = start + i * inst.stap
                tijd = nr / info.fps
                det = detector(frame)

                spelers = tracker.update(det.spelers)
                spelers = spelers[spelers.tracker_id >= 0]  # alleen bevestigde tracks
                uitsnedes, geldig = [], []
                for xyxy in spelers.xyxy:
                    u = romp_uitsnede(frame, xyxy)
                    geldig.append(u is not None)
                    if u is not None:
                        uitsnedes.append(u)
                voorspeld = iter(indeler.voorspel(uitsnedes))
                for tid, ok in zip(spelers.tracker_id, geldig):
                    if ok:
                        stemmer.stem(int(tid), int(next(voorspeld)))
                teams = np.array([stemmer.team(int(t)) for t in spelers.tracker_id], dtype=int)

                for xyxy, tid, team, conf in zip(spelers.xyxy, spelers.tracker_id, teams, spelers.confidence):
                    schrijver.writerow([nr, f"{tijd:.2f}", "speler", int(tid), TEAM_NAMEN[int(team)],
                                        *(f"{v:.1f}" for v in xyxy), f"{conf:.3f}"])
                if len(det.bal):
                    samenvatting.beelden_met_bal += 1
                    schrijver.writerow([nr, f"{tijd:.2f}", "bal", "", "",
                                        *(f"{v:.1f}" for v in det.bal.xyxy[0]), f"{det.bal.confidence[0]:.3f}"])
                samenvatting.beelden_geanalyseerd += 1

                if sink is not None:
                    sink.write_frame(_teken(frame, spelers, teams, det.bal, team_kleuren, kader, label, bal_teken))

    telling = {"A": 0, "B": 0, "?": 0}
    for team in stemmer.alle().values():
        telling[TEAM_NAMEN[team]] += 1
    samenvatting.tracks_per_team = telling
    (uitvoer_map / "samenvatting.json").write_text(
        json.dumps(asdict(samenvatting), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return samenvatting


def _teken(frame, spelers, teams, bal, team_kleuren, kader, label, bal_teken):
    beeld = frame.copy()
    for team_nr, kleur in [(0, team_kleuren[0]), (1, team_kleuren[1]), (ONBEKEND, GRIJS)]:
        deel = spelers[teams == team_nr]
        if len(deel) == 0:
            continue
        kader.color = kleur
        label.color = kleur
        teksten = [f"#{int(t)} {TEAM_NAMEN[team_nr]}" for t in deel.tracker_id]
        beeld = kader.annotate(beeld, deel)
        beeld = label.annotate(beeld, deel, labels=teksten)
    if len(bal):
        beeld = bal_teken.annotate(beeld, bal)
    return beeld
