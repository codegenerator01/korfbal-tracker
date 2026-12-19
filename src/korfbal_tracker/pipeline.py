"""Een wedstrijdvideo analyseren: detecteren, volgen, teams indelen en het resultaat wegschrijven.

Uitvoer in de map die je opgeeft:
- ``analyse.mp4``: de video met kaders, track-ID en teamkleur per speler en de bal.
- ``detecties.csv``: per beeld elke speler en de bal, met positie, track-ID en team.
- ``samenvatting.json``: instellingen, aantal tracks per team en hoe vaak de bal gezien is.
"""

from __future__ import annotations

import csv
import queue
import threading
import time
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm

from .balbezit import Balbezit, BalStatus
from .detect import Detector, detecteer_batch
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
    batch_grootte: int = 8
    """Zoveel beelden tegelijk naar de GPU. Hoger = sneller, tot het GPU-geheugen vol is."""
    voorlees_beelden: int = 64
    """Zoveel beelden pakt een aparte thread alvast uit, zodat de GPU niet op de processor wacht."""


@dataclass
class Samenvatting:
    video: str
    beelden_geanalyseerd: int = 0
    beelden_met_bal: int = 0
    duur_s: float = 0.0
    beelden_per_seconde: float = 0.0
    tracks_per_team: dict[str, int] = field(default_factory=dict)
    balbezit: dict = field(default_factory=dict)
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
    beelden = sv.get_video_frames_generator(str(video), stride=stap, start=start, end=eind,
                                            prefetch=inst.voorlees_beelden)
    totaal = max((eind - start) // stap, 1)
    gedaan = 0
    for groep in _in_groepen(tqdm(beelden, desc="Shirtkleuren leren", total=totaal), inst.batch_grootte):
        voortgang(0.05 * gedaan / totaal, "shirtkleuren leren")
        for frame, det in zip(groep, detecteer_batch(detector, groep)):
            for xyxy in det.spelers.xyxy:
                u = romp_uitsnede(frame, xyxy)
                if u is not None:
                    uitsnedes.append(u)
        gedaan += len(groep)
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
    samenvatting = Samenvatting(video=str(video), instellingen=asdict(inst))
    csv_pad = uitvoer_map / "detecties.csv"
    bezit = Balbezit(fps=info.fps / inst.stap)
    bezit_csv = open(uitvoer_map / "balbezit.csv", "w", newline="", encoding="utf-8")
    bezit_schrijver = csv.writer(bezit_csv)
    bezit_schrijver.writerow(["beeld", "tijd_s", "bal_zichtbaar", "bal_x", "bal_y", "bezitter_track", "bezit_team",
                              "seconden_weg"])
    video_pad = uitvoer_map / "analyse.mp4"

    with open(csv_pad, "w", newline="", encoding="utf-8") as f:
        schrijver = csv.writer(f)
        schrijver.writerow(["beeld", "tijd_s", "soort", "track_id", "team", "x1", "y1", "x2", "y2", "zekerheid"])

        schrijver_thread = _VideoSchrijver(video_pad, uit_info, team_kleuren) if inst.schrijf_video else None
        begin = time.monotonic()
        try:
            beelden = sv.get_video_frames_generator(str(video), stride=inst.stap, start=start, end=eind,
                                                    prefetch=inst.voorlees_beelden)
            totaal = max((eind - start) // inst.stap, 1)
            i = 0
            for groep in _in_groepen(tqdm(beelden, desc="Analyseren", total=totaal), inst.batch_grootte):
                voortgang(0.05 + 0.95 * i / totaal, "analyseren")
                for frame, det in zip(groep, detecteer_batch(detector, groep)):
                    nr = start + i * inst.stap
                    i += 1
                    tijd = nr / info.fps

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
                    status = bezit.update(det.bal.xyxy if len(det.bal) else None, spelers.xyxy,
                                          spelers.tracker_id, teams)
                    bezit_schrijver.writerow([
                        nr, f"{tijd:.2f}", int(status.zichtbaar),
                        *([f"{v:.1f}" for v in status.positie] if status.positie else ["", ""]),
                        "" if status.bezitter is None else status.bezitter, TEAM_NAMEN[status.team],
                        f"{status.seconden_weg:.2f}",
                    ])
                    if len(det.bal):
                        samenvatting.beelden_met_bal += 1
                        schrijver.writerow([nr, f"{tijd:.2f}", "bal", "", "",
                                            *(f"{v:.1f}" for v in det.bal.xyxy[0]), f"{det.bal.confidence[0]:.3f}"])
                    samenvatting.beelden_geanalyseerd += 1

                    if schrijver_thread:
                        schrijver_thread.schrijf(frame, spelers, teams, det.bal, status, bezit.samenvatting()["procent_van_bekend"])
        finally:
            bezit_csv.close()
            if schrijver_thread:
                schrijver_thread.sluit()
        samenvatting.duur_s = round(time.monotonic() - begin, 1)
        if samenvatting.duur_s:
            samenvatting.beelden_per_seconde = round(samenvatting.beelden_geanalyseerd / samenvatting.duur_s, 1)

    telling = {"A": 0, "B": 0, "?": 0}
    for team in stemmer.alle().values():
        telling[TEAM_NAMEN[team]] += 1
    samenvatting.tracks_per_team = telling
    samenvatting.balbezit = bezit.samenvatting()
    (uitvoer_map / "samenvatting.json").write_text(
        json.dumps(asdict(samenvatting), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return samenvatting


def _in_groepen(iterator, grootte: int):
    groep = []
    for item in iterator:
        groep.append(item)
        if len(groep) >= grootte:
            yield groep
            groep = []
    if groep:
        yield groep


class _VideoSchrijver:
    """Tekent en schrijft de analysevideo in een aparte thread, zodat de GPU daar niet op wacht."""

    def __init__(self, pad: Path, info: sv.VideoInfo, team_kleuren, wachtrij: int = 64) -> None:
        self._rij: queue.Queue = queue.Queue(maxsize=wachtrij)
        self._fout: BaseException | None = None
        self._kleuren = team_kleuren
        self._thread = threading.Thread(target=self._werk, args=(pad, info), daemon=True)
        self._thread.start()

    def _werk(self, pad: Path, info: sv.VideoInfo) -> None:
        kader = sv.BoxAnnotator(thickness=2)
        label = sv.LabelAnnotator(text_scale=0.5, text_padding=3)
        bal_teken = sv.TriangleAnnotator(base=18, height=16, color=BAL_KLEUR)
        try:
            with sv.VideoSink(str(pad), info) as sink:
                while (item := self._rij.get()) is not None:
                    sink.write_frame(_teken(*item, self._kleuren, kader, label, bal_teken))
        except BaseException as e:  # pragma: no cover - doorgeven aan de hoofdthread
            self._fout = e
            while self._rij.get() is not None:  # leeglopen zodat de hoofdthread niet blijft hangen
                pass

    def schrijf(self, frame, spelers, teams, bal, status: BalStatus | None = None, bezit: dict | None = None) -> None:
        if self._fout:
            raise self._fout
        self._rij.put((frame, spelers, teams, bal, status, bezit))

    def sluit(self) -> None:
        self._rij.put(None)
        self._thread.join()
        if self._fout:
            raise self._fout


def _teken(frame, spelers, teams, bal, status, bezit, team_kleuren, kader, label, bal_teken):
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
    elif status is not None and status.positie is not None:
        # Bal niet te zien: laatste bekende plek gestippeld, met de laatste bezitter erbij.
        x, y = (int(v) for v in status.positie)
        for hoek in range(0, 360, 30):
            cv2.ellipse(beeld, (x, y), (12, 12), 0, hoek, hoek + 15, (0, 215, 255), 2)
        tekst = f"laatst bij #{status.bezitter}" if status.bezitter is not None else "laatst gezien"
        cv2.putText(beeld, tekst, (x + 16, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 215, 255), 1, cv2.LINE_AA)
    if bezit:
        tekst = f"Balbezit  A {bezit.get('A', 0):.0f}%   B {bezit.get('B', 0):.0f}%"
        cv2.rectangle(beeld, (10, 10), (310, 42), (0, 0, 0), -1)
        cv2.putText(beeld, tekst, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return beeld
