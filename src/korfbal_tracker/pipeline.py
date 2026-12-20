"""Een wedstrijdvideo analyseren: detecteren, volgen, teams indelen en het resultaat wegschrijven.

Uitvoer in de map die je opgeeft:
- ``analyse.mp4``: de video met kaders, track-ID en teamkleur per speler en de bal.
- ``detecties.csv``: per beeld elke speler en de bal, met positie, track-ID en team.
- ``samenvatting.json``: instellingen, aantal tracks per team en hoe vaak de bal gezien is.
"""

from __future__ import annotations

import csv
import logging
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

from .acties import schrijf_acties
from .balbezit import Balbezit, BalStatus
from .detect import Detector, detecteer_batch
from .korf import Korf, KorfGeheugen, bal_bij_korf
from .spelers import SpelersGeheugen
from .rugnummer import RugnummerStemmer, rug_uitsnedes
from .teams import ONBEKEND, TeamIndeler, TrackTeamStemmer, romp_uitsnede

log = logging.getLogger("korfbal.pipeline")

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
    tracker: str = "bytetrack"
    """"bytetrack" of "botsort". BoT-SORT gaf op #15/#17 juist méér en kortere tracks, en is trager."""
    camerabeweging: bool = False
    """Camerabeweging per beeld schatten (camera.csv), zodat het spelersgeheugen op plek op het veld koppelt.
    Staat uit: op #15/#17 gaf het iets méér spelers-id's (44,6 tegen 41,6 per minuut). Wel de basis voor
    het latere bovenaanzicht."""
    vasthouden_s: float = 3.0
    """Zo lang houdt de tracker een kwijtgeraakte speler vast voordat hij een nieuw volgnummer krijgt."""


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
    acties: dict = field(default_factory=dict)
    """Schoten en goals (geschat uit bal en korf, zie acties.py)."""
    rugnummers: dict = field(default_factory=dict)
    tijden: dict = field(default_factory=dict)
    team_kleuren: dict = field(default_factory=dict)
    """Benaderde shirtkleur per team als #rrggbb, om de teams in de webapp te herkennen."""
    """Seconden per stap (en de GPU-thread apart), om te zien waar de tijd heen gaat."""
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
    if len(uitsnedes) < 4:
        raise ValueError(
            f"Te weinig spelers gevonden om de shirtkleuren te leren ({len(uitsnedes)}). "
            + ("Het eigen getrainde model vindt hier (bijna) geen spelers: teken ook spelers in de "
               "annotaties van deze video en train opnieuw, of zet het standaardmodel terug."
               if getattr(detector, "kent_korf", False) else "Staan er spelers in dit stuk van de video?"))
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

    tijden = Tijden()
    korf_aan = korf_detector is not None or getattr(detector, "kent_korf", False)
    with tijden.meet("teams_leren"):
        indeler = leer_teams(video, detector, inst, voortgang)
    team_kleuren = [sv.Color(r=r, g=g, b=b) for (b, g, r) in indeler.team_kleuren_bgr()]

    fps_analyse = info.fps / inst.stap
    tracker, cmc = maak_tracker(inst, fps_analyse)
    stemmer = TrackTeamStemmer()

    uit_info = sv.VideoInfo(width=info.width, height=info.height, fps=max(round(info.fps / inst.stap), 1))
    samenvatting = Samenvatting(video=str(video), fps=float(info.fps), instellingen=asdict(inst))
    samenvatting.team_kleuren = {TEAM_NAMEN[t]: "#{:02x}{:02x}{:02x}".format(r, g, b)
                                 for t, (b, g, r) in enumerate(indeler.team_kleuren_bgr())}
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
    camera = CameraPad(uitvoer_map / "camera.csv") if cmc is not None else None

    with open(csv_pad, "w", newline="", encoding="utf-8") as f:
        schrijver = csv.writer(f)
        schrijver.writerow(["beeld", "tijd_s", "soort", "track_id", "team", "x1", "y1", "x2", "y2", "zekerheid",
                            "rugnummer"])

        schrijver_thread = _VideoSchrijver(video_pad, uit_info, team_kleuren) if inst.schrijf_video else None
        begin = time.monotonic()
        gpu = None
        ocr = _OcrWerker(nummer_lezer) if nummer_lezer is not None else None
        erfgenaam = _NummerErfenis(info.fps)
        try:
            beelden = sv.get_video_frames_generator(str(video), stride=inst.stap, start=start, end=eind,
                                                    prefetch=inst.voorlees_beelden)
            totaal = max((eind - start) // inst.stap, 1)
            i = 0
            # De GPU-stappen draaien in een eigen thread, een batch vooruit: terwijl de processor
            # hieronder tracking, teams en rugnummers doet, rekent de GPU al aan de volgende beelden.
            gpu = _GpuVoorloper(_in_groepen(tqdm(beelden, desc="Analyseren", total=totaal), inst.batch_grootte),
                                detector, korf_detector, korf_elk, tijden, cmc=cmc)
            for groep, detecties, korf_vondsten, bewegingen in gpu:
                voortgang(0.05 + 0.95 * i / totaal, "analyseren")
                tijden.misschien_loggen()
                korf_tellers["zoekbeurten"] += len(korf_vondsten)
                for j, (frame, det) in enumerate(zip(groep, detecties)):
                    nr = start + i * inst.stap
                    i += 1
                    tijd = nr / info.fps
                    stopwatch = tijden.start("tracking_teams")

                    if bewegingen is not None and inst.tracker == "botsort":
                        spelers = tracker.update(det.spelers, cmc_transform=bewegingen[j])
                    else:
                        spelers = tracker.update(det.spelers)
                    if camera is not None:
                        camera.stap(nr, bewegingen[j])
                    spelers = spelers[spelers.tracker_id >= 0]  # alleen bevestigde tracks
                    uitsnedes, geldig = [], []
                    for xyxy, tid in zip(spelers.xyxy, spelers.tracker_id):
                        u = romp_uitsnede(frame, xyxy) if stemmer.moet_stemmen(int(tid), i) else None
                        geldig.append(u is not None)
                        if u is not None:
                            uitsnedes.append(u)
                    voorspeld = iter(indeler.voorspel(uitsnedes))
                    for tid, ok in zip(spelers.tracker_id, geldig):
                        if ok:
                            stemmer.stem(int(tid), int(next(voorspeld)), nr)
                    teams = np.array([stemmer.team(int(t)) for t in spelers.tracker_id], dtype=int)

                    stopwatch = tijden.wissel(stopwatch, "rugnummers")
                    if ocr is not None:
                        _verwerk_lezingen(ocr.oogst(), nummers, toegestaan)
                        gelezen = 0
                        # Grootste spelers eerst: die zijn het best leesbaar.
                        hoogtes = spelers.xyxy[:, 3] - spelers.xyxy[:, 1] if len(spelers) else np.zeros(0)
                        for k in np.argsort(-hoogtes):
                            tid = int(spelers.tracker_id[k])
                            # Geen team (scheidsrechter, publiek): geen rugnummer lezen.
                            if teams[k] == ONBEKEND:
                                continue
                            if gelezen >= inst.max_nummers_per_beeld or not nummers.moet_lezen(tid, nr, nummer_interval):
                                continue
                            uitsnede = rug_uitsnedes(frame, spelers.xyxy[k])
                            if uitsnede is None:
                                continue
                            # Lezen gebeurt in een eigen thread; is die nog bezig, dan slaan we
                            # deze lezing over in plaats van de hele analyse te laten wachten.
                            if ocr.vraag(tid, nr, uitsnede):
                                nummers.aangevraagd(tid, nr)
                                gelezen += 1
                    if ocr is not None:
                        erfgenaam.tik(nr, spelers, teams, nummers, stemmer)
                    rugnrs = [nummers.nummer(int(t)) for t in spelers.tracker_id]
                    stopwatch = tijden.wissel(stopwatch, "balbezit_csv")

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
                    korven = korf_geheugen.tik() if korf_aan else []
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

                    stopwatch = tijden.wissel(stopwatch, "video_doorgeven")
                    if schrijver_thread:
                        schrijver_thread.schrijf(frame, spelers, teams, det.bal, status, bezit.samenvatting()["procent_van_bekend"],
                                                korven, rugnrs)
                    tijden.stop(stopwatch)
        finally:
            if gpu is not None:
                gpu.stop()
            if ocr is not None:
                with tijden.meet("rugnummers_afronden"):
                    _verwerk_lezingen(ocr.sluit(), nummers, toegestaan)
            bezit_csv.close()
            korf_csv.close()
            if camera is not None:
                camera.sluit()
            if schrijver_thread:
                with tijden.meet("video_afronden"):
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
        with tijden.meet("spelersgeheugen"):
            # Let op: "beeld" in detecties.csv is het beeldnummer in de vídeo, dus video-fps.
            samenvatting.rugnummers.update(_spelersgeheugen(csv_pad, uitvoer_map, nummers, team_per_track,
                                                            info.fps, stemmer.geschiedenis()))
    if korf_aan:
        n = max(samenvatting.beelden_geanalyseerd, 1)
        samenvatting.korf = {
            "procent_beelden_met_korf": round(100 * korf_tellers["beelden_met_korf"] / n, 1),
            "beelden_bal_bij_korf": korf_tellers["beelden_bal_bij_korf"],
            "zoekbeurten": korf_tellers["zoekbeurten"],
        }
        with tijden.meet("acties"):
            samenvatting.acties = schrijf_acties(uitvoer_map, info.fps)
    samenvatting.tijden = tijden.overzicht()
    (uitvoer_map / "samenvatting.json").write_text(
        json.dumps(asdict(samenvatting), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log.info("Klaar in %.0f s. Tijd per stap: %s", samenvatting.duur_s, samenvatting.tijden)
    return samenvatting


class _NummerErfenis:
    """Geeft een nieuw volgnummer meteen het rugnummer van de speler die daar net verdween.

    De tracker raakt spelers kwijt (camera draait, speler achter een ander) en geeft ze dan een
    nieuw volgnummer. Verschijnt binnen 1,5 s een nieuwe track van hetzelfde team op ongeveer
    dezelfde plek, dan is dat vrijwel zeker dezelfde speler en neemt hij het nummer over.
    """

    def __init__(self, fps: float, max_gat_s: float = 1.5, max_afstand: float = 3.0, jong_s: float = 2.0) -> None:
        self.max_gat = fps * max_gat_s
        self.jong = fps * jong_s
        self.max_afstand = max_afstand
        self._eerste: dict[int, int] = {}
        self._laatst: dict[int, tuple[int, np.ndarray]] = {}
        self._geerfd_van: set[int] = set()

    def tik(self, nr: int, spelers: sv.Detections, teams: np.ndarray, nummers: RugnummerStemmer,
            stemmer: TrackTeamStemmer) -> None:
        zichtbaar = {int(t) for t in spelers.tracker_id}
        for tid, xyxy in zip(spelers.tracker_id, spelers.xyxy):
            self._eerste.setdefault(int(tid), nr)
            self._laatst[int(tid)] = (nr, xyxy)
        # Verdwenen tracks met een vast nummer, kort geleden voor het laatst gezien.
        verdwenen = {t: v for t, v in self._laatst.items()
                     if t not in zichtbaar and nr - v[0] <= self.max_gat and nummers.is_vast(t)
                     and t not in self._geerfd_van}
        for t in [t for t, v in self._laatst.items() if nr - v[0] > self.max_gat and t not in zichtbaar]:
            del self._laatst[t]  # geheugen klein houden
        if not verdwenen:
            return
        in_beeld = {(int(team), nummers.nummer(int(t))) for t, team in zip(spelers.tracker_id, teams)}
        for tid, xyxy, team in zip(spelers.tracker_id, spelers.xyxy, teams):
            tid = int(tid)
            if nummers.is_vast(tid) or team == ONBEKEND or nr - self._eerste[tid] > self.jong:
                continue
            hoogte = max(xyxy[3] - xyxy[1], 1.0)
            midden = np.array([(xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2])
            beste = None
            for t2, (laatst_nr, kader) in verdwenen.items():
                n2 = nummers.nummer(t2)
                if stemmer.team(t2) != team or (int(team), n2) in in_beeld:
                    continue
                gat = self._eerste[tid] - laatst_nr
                if gat < 0 or gat > self.max_gat:
                    continue
                afstand = np.linalg.norm(midden - [(kader[0] + kader[2]) / 2, (kader[1] + kader[3]) / 2]) / hoogte
                if afstand <= self.max_afstand and (beste is None or (gat, afstand) < beste[0]):
                    beste = ((gat, afstand), t2, n2)
            if beste is not None:
                nummers.erf(tid, beste[2])
                self._geerfd_van.add(beste[1])
                in_beeld.add((int(team), beste[2]))


def _verwerk_lezingen(lezingen, nummers: RugnummerStemmer, toegestaan: set | None) -> None:
    for tid, beeld, lezing in lezingen:
        if lezing and toegestaan is not None and lezing[0] not in toegestaan:
            lezing = None  # staat in geen enkele selectie: vrijwel zeker fout gelezen
        nummers.gelezen(tid, beeld, lezing[0] if lezing else None)


class _OcrWerker:
    """Leest rugnummers in een eigen thread, zodat de hoofdloop niet op de OCR wacht.

    ``vraag`` zet een uitsnede in de rij (en weigert als de rij vol is); ``oogst`` geeft de
    lezingen die inmiddels klaar zijn; ``sluit`` wacht de rest af en geeft die terug.
    """

    def __init__(self, lezer, max_rij: int = 32) -> None:
        self._lezer = lezer
        self._in: queue.Queue = queue.Queue(maxsize=max_rij)
        self._uit: queue.SimpleQueue = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._werk, daemon=True)
        self._thread.start()

    def _werk(self) -> None:
        while (item := self._in.get()) is not None:
            tid, beeld, uitsnede = item
            try:
                lezing = self._lezer(uitsnede)
            except Exception:  # één mislukte lezing mag de analyse niet stoppen
                log.exception("Rugnummer lezen mislukt")
                lezing = None
            self._uit.put((tid, beeld, lezing))

    def vraag(self, tid: int, beeld: int, uitsnede) -> bool:
        try:
            self._in.put_nowait((tid, beeld, uitsnede))
            return True
        except queue.Full:
            return False

    def oogst(self) -> list:
        uit = []
        while True:
            try:
                uit.append(self._uit.get_nowait())
            except queue.Empty:
                return uit

    def sluit(self) -> list:
        self._in.put(None)
        self._thread.join()
        return self.oogst()


class Tijden:
    """Telt per stap hoeveel seconden erin gaan, ook vanuit andere threads, en logt dat af en toe."""

    def __init__(self, log_elke_s: float = 60.0) -> None:
        self.totaal: dict[str, float] = {}
        self._log_elke_s = log_elke_s
        self._volgende_log = time.monotonic() + log_elke_s
        self._begin = time.monotonic()

    def start(self, stap: str) -> tuple[str, float]:
        return stap, time.perf_counter()

    def stop(self, stopwatch: tuple[str, float]) -> None:
        stap, begin = stopwatch
        self.totaal[stap] = self.totaal.get(stap, 0.0) + time.perf_counter() - begin

    def wissel(self, stopwatch: tuple[str, float], nieuwe_stap: str) -> tuple[str, float]:
        self.stop(stopwatch)
        return self.start(nieuwe_stap)

    def meet(self, stap: str):
        tijden = self

        class _Meter:
            def __enter__(self):
                self.sw = tijden.start(stap)

            def __exit__(self, *_):
                tijden.stop(self.sw)

        return _Meter()

    def overzicht(self) -> dict:
        return {k: round(v, 1) for k, v in sorted(self.totaal.items(), key=lambda kv: -kv[1])}

    def misschien_loggen(self) -> None:
        if time.monotonic() >= self._volgende_log:
            self._volgende_log = time.monotonic() + self._log_elke_s
            log.info("Tijd per stap na %.0f s: %s", time.monotonic() - self._begin, self.overzicht())


class CameraPad:
    """Schrijft per beeld de opgetelde camerabeweging naar camera.csv: de 2x3-matrix die een punt
    in dit beeld terugrekent naar het eerste beeld. Zo kan het spelersgeheugen plekken van vóór en
    na een camerazwaai met elkaar vergelijken (en later: basis voor het bovenaanzicht)."""

    def __init__(self, pad: Path) -> None:
        self._f = open(pad, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(["beeld", "a", "b", "c", "d", "e", "f"])
        self._naar_eerste = np.eye(3)

    def stap(self, beeld: int, h: np.ndarray) -> None:
        # h: vorig beeld -> dit beeld. Naar het eerste beeld = (naar_eerste_vorig) @ inverse(h).
        m = np.vstack([np.asarray(h, dtype=float), [0.0, 0.0, 1.0]])
        try:
            self._naar_eerste = self._naar_eerste @ np.linalg.inv(m)
        except np.linalg.LinAlgError:
            pass
        a = self._naar_eerste
        self._w.writerow([beeld, *(f"{v:.5g}" for v in (a[0, 0], a[0, 1], a[0, 2], a[1, 0], a[1, 1], a[1, 2]))])

    def sluit(self) -> None:
        self._f.close()


def maak_tracker(inst: Instellingen, fps_analyse: float):
    """Geeft (tracker, camerabeweging-schatter of None).

    Ruimer dan de standaard: spelers met zekerheid 0,5-0,7 (gedraaid, half bedekt) mogen ook een
    track beginnen, en een kwijtgeraakte speler wordt ``vasthouden_s`` vastgehouden. BoT-SORT
    schuift ook de verwachte plek mee met de camera, maar gaf op echte wedstrijden (#15, #17)
    meer en kortere tracks dan ByteTrack; daarom blijft ByteTrack de standaard. De
    camerabeweging gebruiken we wel in het spelersgeheugen (camera.csv).
    """
    from trackers import CMC, CMCConfig

    buffer = max(int(round(inst.vasthouden_s * fps_analyse)), 1)
    cmc = CMC(CMCConfig(method="sparseOptFlow", downscale=4)) if inst.camerabeweging or inst.tracker == "botsort" else None
    if inst.tracker == "botsort":
        from trackers import BoTSORTTracker

        return BoTSORTTracker(frame_rate=fps_analyse, lost_track_buffer=buffer, track_activation_threshold=0.5,
                              high_conf_det_threshold=0.5, enable_cmc=False), cmc
    from trackers import ByteTrackTracker

    return ByteTrackTracker(frame_rate=fps_analyse, lost_track_buffer=buffer,
                            track_activation_threshold=0.5, high_conf_det_threshold=0.5), cmc


class _GpuVoorloper:
    """Draait detectie (en korf zoeken) in een eigen thread, een paar batches vooruit.

    Geeft per batch (beelden, detecties, korf_vondsten) terug. Zo hoeft de GPU niet te
    wachten terwijl de processor tracking, teams, rugnummers en de video doet.
    """

    def __init__(self, groepen, detector, korf_detector, korf_elk: int, tijden: Tijden, vooruit: int = 2,
                 cmc=None) -> None:
        self._groepen = groepen
        self._cmc = cmc
        self._detector = detector
        self._korf = korf_detector
        self._korf_elk = korf_elk
        self._tijden = tijden
        self._rij: queue.Queue = queue.Queue(maxsize=vooruit)
        self._stoppen = threading.Event()
        self._thread = threading.Thread(target=self._werk, daemon=True)
        self._thread.start()

    def _werk(self) -> None:
        t = self._tijden
        i = 0
        try:
            groepen = iter(self._groepen)
            while not self._stoppen.is_set():
                sw = t.start("gpu_thread_beelden_lezen")
                groep = next(groepen, None)
                t.stop(sw)
                if groep is None:
                    break
                korf_vondsten: dict[int, list] = {}
                if self._korf is not None:
                    te_zoeken = [j for j in range(len(groep)) if (i + j) % self._korf_elk == 0]
                    if te_zoeken:
                        with t.meet("gpu_thread_korf"):
                            for j, korven in zip(te_zoeken, self._korf([groep[j] for j in te_zoeken])):
                                korf_vondsten[j] = korven
                with t.meet("gpu_thread_detectie"):
                    detecties = detecteer_batch(self._detector, groep)
                if self._korf is None:
                    # Eigen getraind model: de korf komt uit dezelfde detectie, bij elk beeld.
                    for j, det in enumerate(detecties):
                        if det.korven is not None:
                            korf_vondsten[j] = [Korf(tuple(float(v) for v in xyxy), float(c))
                                                for xyxy, c in zip(det.korven.xyxy, det.korven.confidence)]
                bewegingen = None
                if self._cmc is not None:
                    # Camerabeweging tussen opeenvolgende beelden, hier in deze thread zodat de
                    # hoofdthread er niet op hoeft te wachten (OpenCV laat de GIL los).
                    with t.meet("gpu_thread_camerabeweging"):
                        bewegingen = [self._cmc.estimate(f, d.spelers.xyxy) for f, d in zip(groep, detecties)]
                i += len(groep)
                with t.meet("gpu_thread_wacht_op_processor"):
                    self._zet((groep, detecties, korf_vondsten, bewegingen))
        except BaseException as e:  # doorgeven aan de hoofdthread
            self._zet(e)
            return
        self._zet(None)

    def _zet(self, item) -> None:
        while not self._stoppen.is_set():
            try:
                self._rij.put(item, timeout=0.5)
                return
            except queue.Full:
                continue

    def __iter__(self):
        while True:
            with self._tijden.meet("wacht_op_gpu"):
                item = self._rij.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    def stop(self) -> None:
        self._stoppen.set()
        self._thread.join(timeout=10)


def _in_groepen(iterator, grootte: int):
    groep = []
    for item in iterator:
        groep.append(item)
        if len(groep) >= grootte:
            yield groep
            groep = []
    if groep:
        yield groep


MAX_VIDEO_BREEDTE = 1280
"""De analysevideo wordt hooguit zo breed: tekenen en coderen van 1080p kost veel processortijd."""


def _verklein(item: tuple, factor: float, maat: tuple[int, int]) -> tuple:
    """Verkleint een beeld met alles wat erop getekend wordt (kaders, bal, korven)."""
    from dataclasses import replace

    frame, spelers, teams, bal, status, bezit, korven, rugnummers = item
    frame = cv2.resize(frame, maat, interpolation=cv2.INTER_AREA)

    def schaal(det: sv.Detections) -> sv.Detections:
        if len(det) == 0:
            return det
        kopie = det[np.arange(len(det))]
        kopie.xyxy = det.xyxy * factor
        return kopie

    if status is not None and status.positie is not None:
        status = replace(status, positie=tuple(v * factor for v in status.positie))
    korven = [replace(k, xyxy=tuple(v * factor for v in k.xyxy)) for k in korven]
    return frame, schaal(spelers), teams, schaal(bal), status, bezit, korven, rugnummers


_ENCODER: list = []


def _ffmpeg_encoder() -> str | None:
    """Kiest de H.264-encoder: NVENC op de videokaart als dat werkt, anders libx264 op de processor."""
    if not _ENCODER:
        import shutil
        import subprocess

        keuze = None
        if shutil.which("ffmpeg"):
            for enc in ("h264_nvenc", "libx264"):
                r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                                    "color=s=256x256:d=0.1", "-frames:v", "1", "-c:v", enc, "-f", "null", "-"],
                                   capture_output=True)
                if r.returncode == 0:
                    keuze = enc
                    break
        log.info("Video-encoder: %s", keuze or "OpenCV (mp4v)")
        _ENCODER.append(keuze)
    return _ENCODER[0]


class _FfmpegSink:
    """Schrijft beelden via een FFmpeg-proces (eigen processorkernen of NVENC) direct als H.264."""

    def __init__(self, pad: Path, breedte: int, hoogte: int, fps: float) -> None:
        self._pad, self._maat, self._fps = pad, (breedte, hoogte), fps
        self._proc = None

    def __enter__(self):
        import subprocess

        enc = _ffmpeg_encoder()
        snelheid = ["-preset", "p4", "-cq", "26"] if enc == "h264_nvenc" else ["-preset", "veryfast", "-crf", "23"]
        self._proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{self._maat[0]}x{self._maat[1]}", "-r", f"{self._fps:.3f}", "-i", "-",
             "-c:v", enc, *snelheid, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self._pad)],
            stdin=subprocess.PIPE,
        )
        return self

    def write_frame(self, frame: np.ndarray) -> None:
        self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def __exit__(self, *_):
        self._proc.stdin.close()
        if self._proc.wait() != 0:
            raise RuntimeError("FFmpeg kon de analysevideo niet schrijven")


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
        factor = min(1.0, MAX_VIDEO_BREEDTE / info.width)
        breedte, hoogte = (int(info.width * factor) // 2 * 2, int(info.height * factor) // 2 * 2)
        try:
            if _ffmpeg_encoder():
                sink_ctx = _FfmpegSink(pad, breedte, hoogte, info.fps)
            else:
                sink_ctx = sv.VideoSink(str(pad), sv.VideoInfo(width=breedte, height=hoogte, fps=info.fps))
            with sink_ctx as sink:
                while (item := self._rij.get()) is not None:
                    if factor < 1.0:
                        item = _verklein(item, factor, (breedte, hoogte))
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
                     fps: float, team_stemmen: dict[int, list[tuple[int, int]]] | None = None) -> dict:
    """Koppelt tracks tot spelers, rekent nummers terug in detecties.csv en schrijft spelers.csv."""
    geheugen = SpelersGeheugen(fps=fps)
    camera_csv = uitvoer_map / "camera.csv"
    if camera_csv.exists():
        geheugen.lees_camera(camera_csv)
    geheugen.maak_stukken(csv_pad, nummers.lezingen(), teams, team_stemmen)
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
