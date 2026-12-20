"""Handmatige correcties en de analysevideo opnieuw maken, op de Pi zelf (zonder GPU).

Correcties staan per analyse in ``correcties.json`` in de resultatenmap:

    {"spelers": {"8": {"team": "B", "rugnummer": 12}},
     "tracks":  {"57": {"team": "A", "rugnummer": 4}}}

- ``spelers`` gaat over een speler uit spelers.csv (alle tracks die het spelersgeheugen aan
  elkaar heeft geknoopt);
- ``tracks`` gaat over één volgnummer (het ``#57`` in de video) en wint van de speler.

Team is ``A``, ``B``, ``?`` (geen team: scheidsrechter, coach) of ``x`` (geen speler: publiek,
verbergen). Een rugnummer ``None`` betekent "geen nummer".

De video opnieuw maken leest de bronvideo en detecties.csv/balbezit.csv/korven.csv en tekent
alles met OpenCV; FFmpeg maakt er H.264 van. De originele analysevideo blijft bewaard als
``analyse_origineel.mp4``.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import queue
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger("korfbal.overlay")

CORRECTIES = "correcties.json"
TEAMS = ("A", "B", "?", "x")
SOORTEN = ("spelers", "tracks")
MAX_BREEDTE = 1280
GRIJS = (160, 160, 160)
BAL_KLEUR = (0, 215, 255)


# ---------- correcties ----------------------------------------------------------------------

def lees_correcties(map_: Path) -> dict:
    pad = Path(map_) / CORRECTIES
    try:
        c = json.loads(pad.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        c = {}
    return {s: dict(c.get(s) or {}) for s in SOORTEN}


def schrijf_correcties(map_: Path, c: dict) -> None:
    pad = Path(map_) / CORRECTIES
    tijdelijk = pad.with_suffix(".tmp")
    tijdelijk.write_text(json.dumps(c, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tijdelijk, pad)


def zet_correctie(c: dict, soort: str, sleutel: int, team: str | None, rugnummer: int | None,
                  wis_nummer: bool = False) -> dict:
    """Zet (of wist, als er niets meer overblijft) één correctie. ``wis_nummer`` zet expliciet
    "geen nummer"; anders laat ``rugnummer=None`` het nummer zoals de analyse het las."""
    if soort not in SOORTEN:
        raise ValueError("soort moet spelers of tracks zijn")
    if team is not None and team not in TEAMS:
        raise ValueError("team moet A, B, ? of x zijn")
    regel = {}
    if team is not None:
        regel["team"] = team
    if rugnummer is not None or wis_nummer:
        regel["rugnummer"] = rugnummer
    if regel:
        c[soort][str(sleutel)] = regel
    else:
        c[soort].pop(str(sleutel), None)
    return c


class Identiteit:
    """Past correcties toe: (track, speler, team, nummer) uit de analyse → (team, nummer).

    ``buiten_tracks`` / ``buiten_spelers`` (uit de veldkalibratie) staan (bijna) steeds buiten het
    veld: publiek, bank, coach. Die worden "x" (verborgen), tenzij je hun team zelf hebt gezet.
    """

    def __init__(self, c: dict, buiten_tracks=(), buiten_spelers=()) -> None:
        self.spelers = {int(k): v for k, v in c.get("spelers", {}).items()}
        self.tracks = {int(k): v for k, v in c.get("tracks", {}).items()}
        self.buiten_tracks = {int(t) for t in buiten_tracks}
        self.buiten_spelers = {int(s) for s in buiten_spelers}

    def __call__(self, track_id: int | None, speler: int | None, team: str, nummer: int | None):
        team_gezet = False
        for regel in (self.spelers.get(speler) if speler is not None else None,
                      self.tracks.get(track_id) if track_id is not None else None):
            if regel:
                team = regel.get("team", team)
                team_gezet = team_gezet or "team" in regel
                if "rugnummer" in regel:
                    nummer = regel["rugnummer"]
        if not team_gezet and (track_id in self.buiten_tracks or speler in self.buiten_spelers):
            team = "x"
        if team in ("?", "x"):
            nummer = None  # scheidsrechter, coach of publiek: geen rugnummer tonen of tellen
        return team, nummer


def pas_toe_op_spelers(spelers: list[dict], c: dict, buiten_spelers=()) -> list[dict]:
    """Spelers uit spelers.csv met de correcties per speler erin; markeert wat is aangepast.

    Spelers in ``buiten_spelers`` (buiten het veld volgens de kalibratie) worden "x", tenzij je hun
    team zelf hebt gezet; ze krijgen ``buiten_veld=True``."""
    buiten = {int(b) for b in buiten_spelers}
    uit = []
    for s in spelers:
        regel = c.get("spelers", {}).get(str(s["speler"]))
        n = dict(s, gecorrigeerd=bool(regel), team_analyse=s["team"], rugnummer_analyse=s["rugnummer"],
                 buiten_veld=s["speler"] in buiten)
        if n["buiten_veld"] and not (regel and "team" in regel):
            n["team"] = "x"
        if regel:
            n["team"] = regel.get("team", s["team"])
            if "rugnummer" in regel:
                n["rugnummer"] = regel["rugnummer"]
        uit.append(n)
    return uit


# ---------- foto's van spelers ---------------------------------------------------------------

def _int(v: str) -> int | None:
    return int(v) if v not in ("", None) else None


def foto_index(map_: Path) -> dict:
    """Per speler en per track het grootste kader (best herkenbaar). Eén keer berekend en bewaard."""
    map_ = Path(map_)
    pad = map_ / "fotos" / "index.json"
    detecties = map_ / "detecties.csv"
    if pad.exists() and pad.stat().st_mtime >= detecties.stat().st_mtime:
        return json.loads(pad.read_text(encoding="utf-8"))
    beste: dict[str, dict[str, tuple]] = {"spelers": {}, "tracks": {}}
    with open(detecties, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["soort"] != "speler":
                continue
            kader = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
            hoogte = kader[3] - kader[1]
            item = (hoogte, int(r["beeld"]), *kader)
            for soort, sleutel in (("tracks", r["track_id"]), ("spelers", r.get("speler", ""))):
                if sleutel and (sleutel not in beste[soort] or hoogte > beste[soort][sleutel][0]):
                    beste[soort][sleutel] = item
    index = {s: {k: list(v[1:]) for k, v in d.items()} for s, d in beste.items()}
    pad.parent.mkdir(exist_ok=True)
    pad.write_text(json.dumps(index), encoding="utf-8")
    return index


_FOTO_SLOT = threading.Semaphore(2)  # de Pi niet volleggen met tien video's tegelijk openen


def foto(video: Path, map_: Path, soort: str, sleutel: int) -> Path | None:
    """JPEG-uitsnede van een speler of track (gecachet in fotos/)."""
    map_ = Path(map_)
    doel = map_ / "fotos" / f"{soort[0]}{int(sleutel)}.jpg"
    if doel.exists():
        return doel
    plek = foto_index(map_).get(soort, {}).get(str(int(sleutel)))
    if not plek:
        return None
    beeld, x1, y1, x2, y2 = plek
    with _FOTO_SLOT:
        cap = cv2.VideoCapture(str(video))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(beeld))
            ok, frame = cap.read()
        finally:
            cap.release()
    if not ok:
        return None
    h, w = frame.shape[:2]
    rand_x, rand_y = 0.15 * (x2 - x1), 0.08 * (y2 - y1)
    ux1, uy1 = max(int(x1 - rand_x), 0), max(int(y1 - rand_y), 0)
    ux2, uy2 = min(int(x2 + rand_x), w), min(int(y2 + rand_y), h)
    if ux2 - ux1 < 2 or uy2 - uy1 < 2:
        return None
    uitsnede = frame[uy1:uy2, ux1:ux2]
    schaal = 140 / uitsnede.shape[0]
    uitsnede = cv2.resize(uitsnede, (max(int(uitsnede.shape[1] * schaal), 1), 140),
                          interpolation=cv2.INTER_AREA if schaal < 1 else cv2.INTER_CUBIC)
    doel.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(doel), uitsnede, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return doel


# ---------- video opnieuw maken --------------------------------------------------------------

def hex_naar_bgr(kleur: str | None, standaard=GRIJS) -> tuple[int, int, int]:
    try:
        k = kleur.lstrip("#")
        return int(k[4:6], 16), int(k[2:4], 16), int(k[0:2], 16)
    except (AttributeError, ValueError, IndexError):
        return standaard


def _per_beeld(pad: Path):
    """Leest een CSV (gesorteerd op beeld) en geeft per beeldnummer de regels."""
    if not pad.exists():
        return
    with open(pad, newline="", encoding="utf-8") as f:
        huidig, rijen = None, []
        for r in csv.DictReader(f):
            b = int(r["beeld"])
            if b != huidig and rijen:
                yield huidig, rijen
                rijen = []
            huidig = b
            rijen.append(r)
        if rijen:
            yield huidig, rijen


class _Volger:
    """Loopt mee met een _per_beeld-generator: geeft de regels van beeld ``nr`` (of [])."""

    def __init__(self, gen) -> None:
        self._gen = gen if gen is not None else iter(())
        self._volgende = next(self._gen, None)

    def regels(self, nr: int) -> list[dict]:
        while self._volgende is not None and self._volgende[0] < nr:
            self._volgende = next(self._gen, None)
        if self._volgende is not None and self._volgende[0] == nr:
            return self._volgende[1]
        return []


def _label(beeld, tekst: str, x: int, y: int, kleur) -> None:
    schaal, dikte = 0.45, 1
    (tw, th), basis = cv2.getTextSize(tekst, cv2.FONT_HERSHEY_SIMPLEX, schaal, dikte)
    y = max(y, th + 6)
    cv2.rectangle(beeld, (x, y - th - 6), (x + tw + 6, y), kleur, -1)
    licht = sum(kleur) / 3 > 140
    cv2.putText(beeld, tekst, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, schaal,
                (0, 0, 0) if licht else (255, 255, 255), dikte, cv2.LINE_AA)


def _ffmpeg(pad: Path, breedte: int, hoogte: int, fps: float) -> subprocess.Popen:
    return subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{breedte}x{hoogte}", "-r", f"{fps:.3f}", "-i", "-",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(pad)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE,
    )


def _veld_kijker(map_: Path):
    """De veldkalibratie van deze analyse (lijnen tekenen, publiek verbergen), of None."""
    if not (Path(map_) / "veld.json").exists():
        return None
    try:
        from ..veld import VeldKijker

        return VeldKijker(map_)
    except Exception:  # een kapotte kalibratie mag de video niet tegenhouden
        log.exception("Veldkalibratie lezen mislukt; video zonder veldlijnen")
        return None


def maak_video(video: Path, map_: Path, team_kleuren: dict[str, str], namen: dict[tuple[str, int], str],
               ploeg_namen: dict[str, str] | None = None,
               voortgang: Callable[[float], None] = lambda f: None,
               stop: Callable[[], bool] = lambda: False) -> dict:
    """Tekent de analysevideo opnieuw met de correcties. Geeft het nieuwe balbezit terug."""
    map_ = Path(map_)
    veld = _veld_kijker(map_)
    ident = Identiteit(lees_correcties(map_), *((veld.buiten_tracks, veld.buiten_spelers) if veld else ()))
    kleuren = {"A": hex_naar_bgr(team_kleuren.get("A"), (60, 60, 220)),
               "B": hex_naar_bgr(team_kleuren.get("B"), (220, 120, 40)), "?": GRIJS}
    ploeg_namen = ploeg_namen or {}

    # Welke beelden zijn er geanalyseerd? balbezit.csv heeft er voor elk beeld één regel.
    bezit_regels: dict[int, dict] = {}
    with open(map_ / "balbezit.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            bezit_regels[int(r["beeld"])] = r
    beelden = sorted(bezit_regels)
    if not beelden:
        raise ValueError("Geen beelden in balbezit.csv")
    stap = min((b - a for a, b in zip(beelden, beelden[1:]) if b > a), default=1)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Kan de bronvideo niet openen: {video.name}")
    bron_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    factor = min(1.0, MAX_BREEDTE / w) if w else 1.0
    breedte, hoogte = int(w * factor) // 2 * 2, int(h * factor) // 2 * 2

    tijdelijk = map_ / "analyse.nieuw.mp4"
    proc = _ffmpeg(tijdelijk, breedte, hoogte, bron_fps / stap)
    detecties = _Volger(_per_beeld(map_ / "detecties.csv"))
    korven = _Volger(_per_beeld(map_ / "korven.csv"))
    seconden = defaultdict(float)
    pos = beelden[0]
    cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
    afgebroken = False
    try:
        for i, nr in enumerate(beelden):
            if stop():
                afgebroken = True
                break
            while pos < nr:
                if not cap.grab():
                    break
                pos += 1
            ok, frame = cap.read()
            pos += 1
            if not ok:
                break
            if factor < 1.0:
                frame = cv2.resize(frame, (breedte, hoogte), interpolation=cv2.INTER_AREA)
            if frame.shape[1] != breedte or frame.shape[0] != hoogte:
                frame = cv2.resize(frame, (breedte, hoogte))

            def s(v: str) -> int:
                return int(float(v) * factor)

            if veld is not None:
                veld.teken(frame, nr, factor)

            for k in korven.regels(nr):
                cv2.rectangle(frame, (s(k["x1"]), s(k["y1"])), (s(k["x2"]), s(k["y2"])), (0, 140, 255), 2)
                _label(frame, "korf", s(k["x1"]), s(k["y1"]) - 2, (0, 140, 255))

            for r in detecties.regels(nr):
                x1, y1, x2, y2 = s(r["x1"]), s(r["y1"]), s(r["x2"]), s(r["y2"])
                if r["soort"] == "bal":
                    cx = (x1 + x2) // 2
                    punt = np.array([[cx - 9, y1 - 18], [cx + 9, y1 - 18], [cx, y1 - 3]], dtype=np.int32)
                    cv2.fillPoly(frame, [punt], BAL_KLEUR)
                    continue
                team, nummer = ident(_int(r["track_id"]), _int(r.get("speler", "")), r["team"],
                                     _int(r.get("rugnummer", "")))
                if team == "x":
                    continue
                kleur = kleuren.get(team, GRIJS)
                cv2.rectangle(frame, (x1, y1), (x2, y2), kleur, 2)
                tekst = f"#{r['track_id']}"
                if team in ("A", "B"):
                    tekst += f" {team}"
                if nummer is not None:
                    naam = namen.get((team, nummer))
                    tekst += f" {nummer}" + (f" {naam}" if naam else "")
                _label(frame, tekst, x1, y1 - 2, kleur)

            b = bezit_regels[nr]
            if b.get("bal_zichtbaar") == "0" and b.get("bal_x"):
                x, y = s(b["bal_x"]), s(b["bal_y"])
                for hoek in range(0, 360, 30):
                    cv2.ellipse(frame, (x, y), (12, 12), 0, hoek, hoek + 15, BAL_KLEUR, 2)
                wie = ""
                if b.get("bezitter_track"):
                    t, n = ident(_int(b["bezitter_track"]), _int(b.get("bezitter_speler", "")),
                                 b.get("bezit_team", "?"), _int(b.get("bezitter_rugnummer", "")))
                    wie = (namen.get((t, n)) or (f"nr {n}" if n is not None else f"#{b['bezitter_track']}"))
                cv2.putText(frame, f"laatst bij {wie}" if wie else "laatst gezien", (x + 16, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, BAL_KLEUR, 1, cv2.LINE_AA)

            # Balbezit opnieuw tellen met de gecorrigeerde teams.
            team = b.get("bezit_team", "?")
            if team in ("A", "B") and b.get("bezitter_track"):
                # Gecorrigeerd naar "geen team" (scheidsrechter, publiek): dan is het bezit onbekend.
                team, _ = ident(_int(b["bezitter_track"]), _int(b.get("bezitter_speler", "")), team, None)
            seconden[team if team in ("A", "B") else "onbekend"] += stap / bron_fps
            bekend = seconden["A"] + seconden["B"]
            if bekend:
                na, nb = ploeg_namen.get("A") or "A", ploeg_namen.get("B") or "B"
                tekst = f"Balbezit  {na[:18]} {100 * seconden['A'] / bekend:.0f}%   {nb[:18]} {100 * seconden['B'] / bekend:.0f}%"
                (tw, _), _ = cv2.getTextSize(tekst, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(frame, (10, 10), (30 + tw, 42), (0, 0, 0), -1)
                cv2.putText(frame, tekst, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            if i % 50 == 0:
                voortgang(i / len(beelden))
    finally:
        cap.release()
        try:
            proc.stdin.close()
        except OSError:
            pass
        fout = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
        code = proc.wait()
    if afgebroken:
        tijdelijk.unlink(missing_ok=True)
        raise RuntimeError("gestopt")
    if code != 0:
        tijdelijk.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg mislukt: {fout.strip()[:300]}")
    origineel = map_ / "analyse_origineel.mp4"
    if (map_ / "analyse.mp4").exists() and not origineel.exists():
        os.replace(map_ / "analyse.mp4", origineel)
    os.replace(tijdelijk, map_ / "analyse.mp4")
    bekend = seconden["A"] + seconden["B"]
    return {"procent_van_bekend": {t: round(100 * seconden[t] / bekend, 1) if bekend else 0.0 for t in ("A", "B")},
            "seconden": {k: round(v, 1) for k, v in seconden.items()}}


class OverlayMaker:
    """Eén video tegelijk opnieuw maken, in een achtergrondthread (de Pi heeft maar 4 kernen)."""

    def __init__(self) -> None:
        self.status: dict[int, dict] = {}
        self._rij: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._slot = threading.Lock()

    def start(self, job_id: int, taak: Callable[[Callable[[float], None], Callable[[], bool]], dict]) -> dict:
        with self._slot:
            huidig = self.status.get(job_id)
            if huidig and huidig["status"] in ("wachtrij", "bezig"):
                return huidig
            self.status[job_id] = {"status": "wachtrij", "voortgang": 0.0, "fout": None, "klaar_op": None,
                                   "stop": False}
            self._rij.put((job_id, taak))
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._werk, daemon=True)
                self._thread.start()
            return self.status[job_id]

    def stop(self, job_id: int) -> None:
        if job_id in self.status:
            self.status[job_id]["stop"] = True

    def openbaar(self, job_id: int) -> dict | None:
        s = self.status.get(job_id)
        return {k: v for k, v in s.items() if k != "stop"} if s else None

    def _werk(self) -> None:
        while True:
            try:
                job_id, taak = self._rij.get(timeout=5)
            except queue.Empty:
                return
            st = self.status[job_id]
            if st["stop"]:
                st.update(status="fout", fout="gestopt")
                continue
            st["status"] = "bezig"
            begin = time.time()
            try:
                st["resultaat"] = taak(lambda f: st.update(voortgang=round(f, 3)), lambda: st["stop"])
                st.update(status="klaar", voortgang=1.0, klaar_op=time.time(), duur_s=round(time.time() - begin))
            except Exception as e:  # noqa: BLE001 - de fout tonen in de webapp
                log.exception("Video opnieuw maken mislukt (analyse %s)", job_id)
                st.update(status="fout", fout=str(e)[:300])
