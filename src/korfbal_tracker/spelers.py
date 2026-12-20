"""Spelersgeheugen: van losse tracks naar spelers met één rugnummer.

De tracker raakt spelers regelmatig kwijt (camera draait, speler loopt achter een ander) en
geeft ze dan een nieuw volgnummer. Soms wisselt hij ook twee spelers om. Na de analyse
ruimt dit geheugen dat op:

1. **Knippen**: wisselt de meerderheid van de rugnummerlezingen binnen één track (eerst 7,
   later 12), dan knippen we de track in twee stukken.
2. **Terugrekenen**: elk stuk krijgt het nummer van zijn meerderheid, op álle beelden,
   ook die van vóór de eerste geslaagde lezing.
3. **Koppelen**: stukken van hetzelfde team met hetzelfde nummer zijn één speler. Een stuk
   zonder leesbaar nummer wordt gekoppeld aan het stuk dat er kort vóór of na op dezelfde plek
   was (zelfde team), en erft zo het nummer. "Dezelfde plek" rekenen we om met de
   camerabeweging (camera.csv) als die er is: na een camerazwaai staat iedereen elders in beeld,
   maar niet elders op het veld. Hoe langer het gat, hoe verder de speler mag zijn gelopen.

Alles werkt op detecties.csv, regel voor regel, zodat ook een wedstrijd van anderhalf uur
weinig geheugen kost.
"""

from __future__ import annotations

import csv
import os
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ONBEKEND = -1
TEAM_LETTER = {0: "A", 1: "B", ONBEKEND: "?"}


@dataclass
class Stuk:
    track_id: int
    deel: int
    team: int = ONBEKEND
    nummer: int | None = None
    stemmen: int = 0
    begin: int = -1
    eind: int = -1
    begin_kader: tuple = ()
    eind_kader: tuple = ()
    beelden: int = 0
    speler: int = 0
    voorganger: Stuk | None = field(default=None, repr=False)
    opvolger: Stuk | None = field(default=None, repr=False)


def meerderheid(nummers: list[int], min_stemmen: int = 3, min_aandeel: float = 0.6) -> tuple[int | None, int]:
    if not nummers:
        return None, 0
    nummer, stemmen = Counter(nummers).most_common(1)[0]
    if stemmen >= min_stemmen and stemmen / len(nummers) >= min_aandeel:
        return nummer, stemmen
    return None, stemmen


def knippunten(lezingen: list[tuple[int, int]], min_stemmen: int = 3, min_aandeel: float = 0.6) -> list[int]:
    """Beeldnummers waar een track van speler wisselt, afgeleid uit de lezingen (beeld, nummer).

    Een knip telt alleen als vóór én na de knip een ander nummer een duidelijke meerderheid heeft.
    Na een knip zoeken we verder in het tweede deel, zodat ook meerdere wissels gevonden worden.
    """
    lezingen = sorted(lezingen)
    beste: tuple[int, int] | None = None  # (stemmen, index)
    for k in range(min_stemmen, len(lezingen) - min_stemmen + 1):
        links, ls = meerderheid([n for _, n in lezingen[:k]], min_stemmen, min_aandeel)
        rechts, rs = meerderheid([n for _, n in lezingen[k:]], min_stemmen, min_aandeel)
        if links is not None and rechts is not None and links != rechts:
            # Kies de knip waar beide kanten samen de meeste stemmen voor hun nummer hebben.
            if beste is None or ls + rs > beste[0]:
                beste = (ls + rs, k)
    if beste is None:
        return []
    k = beste[1]
    knip = (lezingen[k - 1][0] + lezingen[k][0]) // 2 + 1
    return [knip] + knippunten(lezingen[k:], min_stemmen, min_aandeel)


def _midden(kader: tuple) -> tuple[float, float]:
    return (kader[0] + kader[2]) / 2, (kader[1] + kader[3]) / 2


def _hoogte(kader: tuple) -> float:
    return max(kader[3] - kader[1], 1.0)


class SpelersGeheugen:
    """Koppelt tracks tot spelers. Gebruik: ``maak_stukken`` → ``koppel`` → ``herschrijf``."""

    def __init__(self, fps: float, max_gat_s: float = 3.0, max_afstand: float = 2.0,
                 afstand_per_s: float = 1.5, min_stemmen: int = 3, min_aandeel: float = 0.6,
                 team_min_s: float = 2.0) -> None:
        """``fps`` is die van de beeldnummers in detecties.csv (de video). Een stuk mag aan een
        ander gekoppeld worden als het gat hooguit ``max_gat_s`` is en de afstand hooguit
        ``max_afstand + afstand_per_s × gat`` spelerhoogtes."""
        self.fps = fps
        self.max_gat = max(int(round(fps * max_gat_s)), 1)
        self.max_afstand = max_afstand
        self.afstand_per_s = afstand_per_s
        self.team_min_beelden = int(round(fps * team_min_s))
        self._camera_beelden: list[int] = []
        self._camera: list[tuple] = []
        self.min_stemmen = min_stemmen
        self.min_aandeel = min_aandeel
        self._knippen: dict[int, list[int]] = {}
        self._lezingen: dict[int, list[tuple[int, int]]] = {}
        self._teams: dict[int, int] = {}
        self._team_stemmen: dict[int, list[tuple[int, int]]] = {}
        self.stukken: dict[tuple[int, int], Stuk] = {}

    # -- 1. stukken maken ---------------------------------------------------------------------

    def maak_stukken(self, detecties_csv: Path, lezingen: dict[int, list[tuple[int, int]]],
                     teams: dict[int, int], team_stemmen: dict[int, list[tuple[int, int]]] | None = None) -> None:
        """``team_stemmen`` (beeld, team) per track: wisselt het team halverwege (de tracker
        verwisselde een speler met een tegenstander), dan knippen we daar ook."""
        from .teams import team_knippen

        self._lezingen = {tid: sorted(l) for tid, l in lezingen.items()}
        self._teams = teams
        self._team_stemmen = {tid: sorted(l) for tid, l in (team_stemmen or {}).items()}
        self._knippen = {tid: knippunten(l, self.min_stemmen, self.min_aandeel) for tid, l in self._lezingen.items()}
        for tid, stemmen in self._team_stemmen.items():
            extra = team_knippen(stemmen, min_beelden=self.team_min_beelden)
            if extra:
                self._knippen[tid] = sorted(set(self._knippen.get(tid, [])) | set(extra))
        with open(detecties_csv, newline="", encoding="utf-8") as f:
            for rij in csv.DictReader(f):
                if rij["soort"] != "speler":
                    continue
                tid, beeld = int(rij["track_id"]), int(rij["beeld"])
                kader = tuple(float(rij[k]) for k in ("x1", "y1", "x2", "y2"))
                stuk = self._stuk(tid, beeld)
                if stuk.begin < 0:
                    stuk.begin, stuk.begin_kader = beeld, kader
                stuk.eind, stuk.eind_kader = beeld, kader
                stuk.beelden += 1
        for stuk in self.stukken.values():
            grens = [-(10**12), *self._knippen.get(stuk.track_id, []), 10**12]
            nummers = [n for b, n in self._lezingen.get(stuk.track_id, [])
                       if grens[stuk.deel] <= b < grens[stuk.deel + 1]]
            stuk.nummer, stuk.stemmen = meerderheid(nummers, self.min_stemmen, self.min_aandeel)
            team_deel = [t for b, t in self._team_stemmen.get(stuk.track_id, [])
                         if grens[stuk.deel] <= b < grens[stuk.deel + 1]]
            if team_deel:
                stuk.team = Counter(team_deel).most_common(1)[0][0]

    def lees_camera(self, camera_csv: Path) -> None:
        """Opgetelde camerabeweging per beeld (zie pipeline.CameraPad)."""
        with open(camera_csv, newline="", encoding="utf-8") as f:
            for rij in csv.DictReader(f):
                self._camera_beelden.append(int(rij["beeld"]))
                self._camera.append(tuple(float(rij[k]) for k in "abcdef"))

    def _op_veld(self, beeld: int, x: float, y: float) -> tuple[float, float]:
        """Punt in beeld ``beeld`` omgerekend naar de stand van de camera in het eerste beeld."""
        if not self._camera:
            return x, y
        i = max(bisect_right(self._camera_beelden, beeld) - 1, 0)
        a, b, c, d, e, f = self._camera[i]
        return a * x + b * y + c, d * x + e * y + f

    def _stuk(self, tid: int, beeld: int) -> Stuk:
        deel = bisect_right(self._knippen.get(tid, []), beeld)
        sleutel = (tid, deel)
        if sleutel not in self.stukken:
            self.stukken[sleutel] = Stuk(tid, deel, team=self._teams.get(tid, ONBEKEND))
        return self.stukken[sleutel]

    # -- 2. koppelen --------------------------------------------------------------------------

    def koppel(self) -> None:
        stukken = [s for s in self.stukken.values() if s.begin >= 0]
        self._los_dubbele_nummers_op(stukken)

        # Kandidaat-overgangen: stuk A houdt op, stuk B begint kort daarna dichtbij, zelfde team.
        overgangen = []
        op_begin = sorted(stukken, key=lambda s: s.begin)
        begins = [s.begin for s in op_begin]
        for a in stukken:
            if a.team == ONBEKEND:
                continue
            for b in op_begin[bisect_right(begins, a.eind):bisect_right(begins, a.eind + self.max_gat)]:
                if b.team != a.team or b is a:
                    continue
                if a.nummer is not None and b.nummer is not None:
                    continue  # beide gelezen: dat regelt het nummer al
                ax, ay = self._op_veld(a.eind, *_midden(a.eind_kader))
                bx, by = self._op_veld(b.begin, *_midden(b.begin_kader))
                afstand = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 / _hoogte(a.eind_kader)
                gat_s = max(b.begin - a.eind, 0) / max(self.fps, 1e-6)
                if afstand <= self.max_afstand + self.afstand_per_s * gat_s:
                    overgangen.append((b.begin - a.eind, afstand, a, b))

        # Kortste en dichtste overgangen eerst; elk stuk hooguit één voorganger en één opvolger.
        for _, _, a, b in sorted(overgangen, key=lambda o: (o[0], o[1])):
            if a.opvolger is not None or b.voorganger is not None:
                continue
            na, nb = self._ketting_nummer(a), self._ketting_nummer(b)
            if na is not None and nb is not None and na != nb:
                continue
            a.opvolger, b.voorganger = b, a

        # Spelers: elke ketting, en alle kettingen met hetzelfde team en nummer samen.
        sleutel_naar_speler: dict = {}
        volgende = 1
        for s in sorted(stukken, key=lambda s: (s.begin, s.track_id)):
            if s.voorganger is not None:
                continue
            ketting = self._ketting(s)
            nummer = next((k.nummer for k in ketting if k.nummer is not None), None)
            sleutel = (s.team, nummer) if nummer is not None else ("los", id(s))
            if sleutel not in sleutel_naar_speler:
                sleutel_naar_speler[sleutel] = volgende
                volgende += 1
            for k in ketting:
                k.speler = sleutel_naar_speler[sleutel]
                k.nummer = nummer

    def _los_dubbele_nummers_op(self, stukken: list[Stuk]) -> None:
        """Eén nummer kan niet twee keer tegelijk in een team staan: het zwakste stuk verliest het."""
        per_nummer: dict = defaultdict(list)
        for s in stukken:
            if s.nummer is not None:
                per_nummer[(s.team, s.nummer)].append(s)
        for groep in per_nummer.values():
            groep.sort(key=lambda s: -s.stemmen)
            gehouden: list[Stuk] = []
            for s in groep:
                if any(s.begin <= g.eind and g.begin <= s.eind for g in gehouden):
                    s.nummer = None
                else:
                    gehouden.append(s)

    @staticmethod
    def _ketting(s: Stuk) -> list[Stuk]:
        uit = [s]
        while uit[-1].opvolger is not None:
            uit.append(uit[-1].opvolger)
        return uit

    def _ketting_nummer(self, s: Stuk) -> int | None:
        while s.voorganger is not None:
            s = s.voorganger
        return next((k.nummer for k in self._ketting(s) if k.nummer is not None), None)

    # -- 3. terugschrijven --------------------------------------------------------------------

    def herschrijf(self, detecties_csv: Path) -> dict:
        """Zet speler en (teruggerekend) rugnummer in detecties.csv. Geeft tellingen terug."""
        tijdelijk = detecties_csv.with_suffix(".tmp")
        voor = na = totaal = 0
        with open(detecties_csv, newline="", encoding="utf-8") as f, \
                open(tijdelijk, "w", newline="", encoding="utf-8") as g:
            lezer = csv.DictReader(f)
            velden = list(lezer.fieldnames or [])
            if "speler" not in velden:
                velden.append("speler")
            w = csv.DictWriter(g, fieldnames=velden)
            w.writeheader()
            for rij in lezer:
                if rij["soort"] == "speler":
                    totaal += 1
                    voor += rij.get("rugnummer", "") != ""
                    stuk = self._stuk(int(rij["track_id"]), int(rij["beeld"]))
                    rij["speler"] = stuk.speler or ""
                    if self._team_stemmen:
                        rij["team"] = TEAM_LETTER.get(stuk.team, "?")
                    rij["rugnummer"] = "" if stuk.nummer is None else stuk.nummer
                    na += stuk.nummer is not None
                else:
                    rij["speler"] = ""
                w.writerow(rij)
        os.replace(tijdelijk, detecties_csv)
        n = max(totaal, 1)
        return {"procent_detecties_met_nummer_voor": round(100 * voor / n, 1),
                "procent_detecties_met_nummer": round(100 * na / n, 1)}

    def vul_bezitter_aan(self, balbezit_csv: Path) -> None:
        """Zet bij elke regel van balbezit.csv ook de speler en het rugnummer van de bezitter."""
        tijdelijk = balbezit_csv.with_suffix(".tmp")
        with open(balbezit_csv, newline="", encoding="utf-8") as f, \
                open(tijdelijk, "w", newline="", encoding="utf-8") as g:
            lezer = csv.DictReader(f)
            velden = [v for v in (lezer.fieldnames or []) if v not in ("bezitter_speler", "bezitter_rugnummer")]
            w = csv.DictWriter(g, fieldnames=velden + ["bezitter_speler", "bezitter_rugnummer"])
            w.writeheader()
            for rij in lezer:
                rij["bezitter_speler"] = rij["bezitter_rugnummer"] = ""
                if rij.get("bezitter_track"):
                    stuk = self.stukken.get((int(rij["bezitter_track"]),
                                             bisect_right(self._knippen.get(int(rij["bezitter_track"]), []),
                                                          int(rij["beeld"]))))
                    if stuk is not None:
                        rij["bezitter_speler"] = stuk.speler or ""
                        rij["bezitter_rugnummer"] = "" if stuk.nummer is None else stuk.nummer
                w.writerow(rij)
        os.replace(tijdelijk, balbezit_csv)

    def spelers(self) -> list[dict]:
        per: dict[int, dict] = {}
        for s in self.stukken.values():
            if s.begin < 0 or not s.speler:
                continue
            p = per.setdefault(s.speler, {"speler": s.speler, "team": s.team, "rugnummer": s.nummer,
                                          "tracks": set(), "eerste_beeld": s.begin, "laatste_beeld": s.eind,
                                          "beelden": 0})
            p["tracks"].add(s.track_id)
            p["eerste_beeld"] = min(p["eerste_beeld"], s.begin)
            p["laatste_beeld"] = max(p["laatste_beeld"], s.eind)
            p["beelden"] += s.beelden
        return [dict(p, tracks=sorted(p["tracks"])) for _, p in sorted(per.items())]

    def aantal_knippen(self) -> int:
        return sum(len(k) for k in self._knippen.values())
