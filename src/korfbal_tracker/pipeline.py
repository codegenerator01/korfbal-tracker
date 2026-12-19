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
from .korf import Korf, KorfGeheugen, bal_bij_korf
from .spelers import SpelersGeheugen
from .rugnummer import RugnummerStemmer, rug_uitsnede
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
    toegestane_nummers: list[int] | None = None
    """Rugnummers uit de ingevoerde selecties; andere gelezen nummers tellen dan niet mee."""
    nummer_per_seconde: float = 2.0
    """Hoe vaak per seconde een speler hooguit gelezen wordt (alleen als er een nummer-lezer is)."""
    max_nummers_per_beeld: int = 6
    korf_per_seconde: float = 2.0
    """Hoe vaak per seconde video de korf gezocht wordt (alleen als er een korf-detector is)."""


@dataclass
class Samenvatting:
    video: str
    fps: float = 0.0
    beelden_geanalyseerd: int = 0
    beelden_met_bal: int = 0
    duur_s: float = 0.0
    beelden_per_seconde: float = 0.0
    tracks_per_team: dict[str, int] = field(default_factory=dict)
    balbezit: dict = field(default_factory=dict)
    korf: dict = field(default_factory=dict)
    rugnummers: dict = field(default_factory=dict)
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
    korf_detector=None,
    nummer_lezer=None,
) -> Samenvatting:
    """Analyseert een video. ``korf_detector`` (optioneel) krijgt een lijst beelden en geeft per beeld korven."""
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
    samenvatting = Samenvatting(video=str(video), fps=float(info.fps), instellingen=asdict(inst))
    toegestaan = set(inst.toegestane_nummers) if inst.toegestane_nummers else None
    csv_pad = uitvoer_map / "detecties.csv"
    bezit = Balbezit(fps=info.fps / inst.stap)
    korf_geheugen = KorfGeheugen(fps=info.fps / inst.stap)
    nummers = RugnummerStemmer()
    nummer_interval = max(int(round(info.fps / max(inst.nummer_per_seconde, 0.01))), 1)
    korf_elk = max(int(round(info.fps / inst.stap / max(inst.korf_per_seconde, 0.01))), 1)
    korf_tellers = {"beelden_met_korf": 0, "beelden_bal_bij_korf": 0, "zoekbeurten": 0}
    korf_csv = open(uitvoer_map / "korven.csv", "w", newline="", encoding="utf-8")
    korf_schrijver = csv.writer(korf_csv)
    korf_schrijver.writerow(["beeld", "tijd_s", "korf", "x1", "y1", "x2", "y2", "zekerheid", "vers", "bal_bij_korf"])
    bezit_csv = open(uitvoer_map / "balbezit.csv", "w", newline="", encoding="utf-8")
    bezit_schrijver = csv.writer(bezit_csv)
    bezit_schrijver.writerow(["beeld", "tijd_s", "bal_zichtbaar", "bal_x", "bal_y", "bezitter_track", "bezit_team",
                              "seconden_weg"])
    video_pad = uitvoer_map / "analyse.mp4"

    with open(csv_pad, "w", newline="", encoding="utf-8") as f:
        schrijver = csv.writer(f)
        schrijver.writerow(["beeld", "tijd_s", "soort", "track_id", "team", "x1", "y1", "x2", "y2", "zekerheid",
                            "rugnummer"])

        schrijver_thread = _VideoSchrijver(video_pad, uit_info, team_kleuren) if inst.schrijf_video else None
        begin = time.monotonic()
        try:
            beelden = sv.get_video_frames_generator(str(video), stride=inst.stap, start=start, end=eind,
                                                    prefetch=inst.voorlees_beelden)
            totaal = max((eind - start) // inst.stap, 1)
            i = 0
            for groep in _in_groepen(tqdm(beelden, desc="Analyseren", total=totaal), inst.batch_grootte):
                voortgang(0.05 + 0.95 * i / totaal, "analyseren")
                korf_vondsten: dict[int, list[Korf]] = {}
                if korf_detector is not None:
                    te_zoeken = [j for j in range(len(groep)) if (i + j) % korf_elk == 0]
                    if te_zoeken:
                        for j, korven in zip(te_zoeken, korf_detector([groep[j] for j in te_zoeken])):
                            korf_vondsten[j] = korven
                        korf_tellers["zoekbeurten"] += len(te_zoeken)
                for j, (frame, det) in enumerate(zip(groep, detecteer_batch(detector, groep))):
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

                    if nummer_lezer is not None:
                        gelezen = 0
                        # Grootste spelers eerst: die zijn het best leesbaar.
                        hoogtes = spelers.xyxy[:, 3] - spelers.xyxy[:, 1] if len(spelers) else np.zeros(0)
                        for k in np.argsort(-hoogtes):
                            tid = int(spelers.tracker_id[k])
                            if gelezen >= inst.max_nummers_per_beeld or not nummers.moet_lezen(tid, nr, nummer_interval):
                                continue
                            uitsnede = rug_uitsnede(frame, spelers.xyxy[k])
                            if uitsnede is None:
                                continue
                            lezing = nummer_lezer(uitsnede)
                            if lezing and toegestaan is not None and lezing[0] not in toegestaan:
                                lezing = None  # staat in geen enkele selectie: vrijwel zeker fout gelezen
                            nummers.gelezen(tid, nr, lezing[0] if lezing else None)
                            gelezen += 1
                    rugnrs = [nummers.nummer(int(t)) for t in spelers.tracker_id]

                    for xyxy, tid, team, conf, rugnr in zip(spelers.xyxy, spelers.tracker_id, teams,
                                                            spelers.confidence, rugnrs):
                        schrijver.writerow([nr, f"{tijd:.2f}", "speler", int(tid), TEAM_NAMEN[int(team)],
                                            *(f"{v:.1f}" for v in xyxy), f"{conf:.3f}",
                                            "" if rugnr is None else rugnr])
                    status = bezit.update(det.bal.xyxy if len(det.bal) else None, spelers.xyxy,
                                          spelers.tracker_id, teams)
                    bezit_schrijver.writerow([
                        nr, f"{tijd:.2f}", int(status.zichtbaar),
                        *([f"{v:.1f}" for v in status.positie] if status.positie else ["", ""]),
                        "" if status.bezitter is None else status.bezitter, TEAM_NAMEN[status.team],
                        f"{status.seconden_weg:.2f}",
                    ])
                    if j in korf_vondsten:
                        korf_geheugen.gezien(korf_vondsten[j])
                    korven = korf_geheugen.tik() if korf_detector is not None else []
                    bij_korf = bal_bij_korf(status.positie if status.zichtbaar else None, korven)
                    if korven:
                        korf_tellers["beelden_met_korf"] += 1
                    if bij_korf:
                        korf_tellers["beelden_bal_bij_korf"] += 1
                    for k_nr, k in enumerate(korven):
                        korf_schrijver.writerow([nr, f"{tijd:.2f}", k_nr, *(f"{v:.1f}" for v in k.xyxy),
                                                 f"{k.zekerheid:.3f}", int(korf_geheugen.vers), int(bij_korf)])
                    if len(det.bal):
                        samenvatting.beelden_met_bal += 1
                        schrijver.writerow([nr, f"{tijd:.2f}", "bal", "", "",
                                            *(f"{v:.1f}" for v in det.bal.xyxy[0]), f"{det.bal.confidence[0]:.3f}", ""])
                    samenvatting.beelden_geanalyseerd += 1

                    if schrijver_thread:
                        schrijver_thread.schrijf(frame, spelers, teams, det.bal, status, bezit.samenvatting()["procent_van_bekend"],
                                                korven, rugnrs)
        finally:
            bezit_csv.close()
            korf_csv.close()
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
    if nummer_lezer is not None:
        overzicht = nummers.overzicht()
        team_per_track = stemmer.alle()
        with open(uitvoer_map / "rugnummers.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["track_id", "team", "rugnummer", "meest_gelezen", "stemmen", "lezingen"])
            for r in overzicht:
                w.writerow([r["track_id"], TEAM_NAMEN[team_per_track.get(r["track_id"], ONBEKEND)],
                            "" if r["nummer"] is None else r["nummer"], r["meest_gelezen"], r["stemmen"], r["lezingen"]])
        per_team: dict[str, set] = {"A": set(), "B": set(), "?": set()}
        for r in overzicht:
            if r["nummer"] is not None:
                per_team[TEAM_NAMEN[team_per_track.get(r["track_id"], ONBEKEND)]].add(r["nummer"])
        samenvatting.rugnummers = {
            "tracks_met_nummer": sum(r["nummer"] is not None for r in overzicht),
            "tracks_gelezen": len(overzicht),
            "nummers_per_team": {t: sorted(n) for t, n in per_team.items()},
        }
        samenvatting.rugnummers.update(_spelersgeheugen(csv_pad, uitvoer_map, nummers, team_per_track,
                                                        info.fps / inst.stap))
    if korf_detector is not None:
        n = max(samenvatting.beelden_geanalyseerd, 1)
        samenvatting.korf = {
            "procent_beelden_met_korf": round(100 * korf_tellers["beelden_met_korf"] / n, 1),
            "beelden_bal_bij_korf": korf_tellers["beelden_bal_bij_korf"],
            "zoekbeurten": korf_tellers["zoekbeurten"],
        }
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

    def schrijf(self, frame, spelers, teams, bal, status: BalStatus | None = None, bezit: dict | None = None,
                korven: list[Korf] | None = None, rugnummers: list | None = None) -> None:
        if self._fout:
            raise self._fout
        self._rij.put((frame, spelers, teams, bal, status, bezit, korven or [],
                       rugnummers if rugnummers is not None else [None] * len(spelers)))

    def sluit(self) -> None:
        self._rij.put(None)
        self._thread.join()
        if self._fout:
            raise self._fout


def _spelersgeheugen(csv_pad: Path, uitvoer_map: Path, nummers: RugnummerStemmer, teams: dict[int, int],
                     fps: float) -> dict:
    """Koppelt tracks tot spelers, rekent nummers terug in detecties.csv en schrijft spelers.csv."""
    geheugen = SpelersGeheugen(fps=fps)
    geheugen.maak_stukken(csv_pad, nummers.lezingen(), teams)
    geheugen.koppel()
    tellingen = geheugen.herschrijf(csv_pad)
    if (uitvoer_map / "balbezit.csv").exists():
        geheugen.vul_bezitter_aan(uitvoer_map / "balbezit.csv")
    spelers = geheugen.spelers()
    with open(uitvoer_map / "spelers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["speler", "team", "rugnummer", "tracks", "eerste_beeld", "laatste_beeld", "beelden"])
        for p in spelers:
            w.writerow([p["speler"], TEAM_NAMEN[p["team"]], "" if p["rugnummer"] is None else p["rugnummer"],
                        " ".join(map(str, p["tracks"])), p["eerste_beeld"], p["laatste_beeld"], p["beelden"]])
    per_team: dict[str, list] = {"A": [], "B": [], "?": []}
    for p in spelers:
        if p["rugnummer"] is not None:
            per_team[TEAM_NAMEN[p["team"]]].append(p["rugnummer"])
    return {
        "spelers": len(spelers),
        "spelers_met_nummer": sum(p["rugnummer"] is not None for p in spelers),
        "nummers_per_team": {t: sorted(set(n)) for t, n in per_team.items()},
        "knippen": geheugen.aantal_knippen(),
        **tellingen,
    }


def _teken(frame, spelers, teams, bal, status, bezit, korven, rugnummers, team_kleuren, kader, label, bal_teken):
    beeld = frame.copy()
    for k in korven:
        x1, y1, x2, y2 = (int(v) for v in k.xyxy)
        cv2.rectangle(beeld, (x1, y1), (x2, y2), (0, 140, 255), 2)
        cv2.putText(beeld, "korf", (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 1, cv2.LINE_AA)
    for team_nr, kleur in [(0, team_kleuren[0]), (1, team_kleuren[1]), (ONBEKEND, GRIJS)]:
        deel = spelers[teams == team_nr]
        if len(deel) == 0:
            continue
        kader.color = kleur
        label.color = kleur
        nummers_deel = [n for n, t in zip(rugnummers, teams) if t == team_nr]
        teksten = [f"#{int(t)} {TEAM_NAMEN[team_nr]}" + (f" nr {n}" if n is not None else "")
                   for t, n in zip(deel.tracker_id, nummers_deel)]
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
