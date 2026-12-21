"""Schoten, goals en assists uit de bestanden van een analyse.

Werkt achteraf op balbezit.csv en korven.csv (en detecties.csv voor team en rugnummer van de
bezitter), dus zonder GPU: de Pi kan het voor elke analyse uitrekenen, ook voor oude, en
opnieuw als je spelers hebt gecorrigeerd.

Hoe we het herkennen (alles in beeldpixels; korf en bal draaien samen mee met de camera):

- **Schot**: de bal is te zien bóven de korf (hoger dan de bovenrand) en horizontaal dichtbij,
  binnen één korfbreedte van het midden. Een speler kan de bal niet zo hoog vasthouden, dus de
  bal is dan in de lucht richting korf. Beelden die dicht op elkaar liggen zijn één schot.
- **Goal**: de bal hangt vlak boven de korf (binnen ``goal_breedte`` korfbreedtes van het
  midden), verdwijnt kort achter de korf en de eerstvolgende keer dat we hem zien (binnen
  ``goal_gat_s``) is hij recht onder de korf, nog vallend. Getoetst tegen het scorebord van
  #15/#17/#22/#23: alle echte goals gevonden, ongeveer 1 op 3 meldingen fout (een ruimere
  regel gaf 3x zoveel meldingen). Lastig blijven een bal die vlak langs of op de rand en er
  dan achter af valt, en een afgekeurde goal (uit de bal alleen niet te zien). Daarom kun je
  elk schot in de webapp aanklikken en zelf nakijken.
- **Schutter**: wie de bal het laatst had voordat hij boven de korf kwam.
- **Assist**: wie de bal daarvoor had, als dat een ploeggenoot was en de schutter de bal pas
  kort (``assist_binnen_s``) voor het schot kreeg.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable


@dataclass
class Balcontact:
    beeld: int
    track: int
    speler: int | None
    team: str
    nummer: int | None


@dataclass
class Schot:
    beeld: int
    tijd_s: float
    korf: int
    goal: bool
    schutter: dict | None = None
    assist: dict | None = None
    eind_beeld: int = 0


@dataclass
class Instellingen:
    schot_breedte: float = 1.0
    """Bal boven de korf telt als schot binnen zoveel korfbreedtes van het midden."""
    schot_hoogte: float = 4.0
    """...en hooguit zoveel korfhoogtes boven de korf (hoger is iets anders, bijv. een lamp)."""
    goal_breedte: float = 0.3
    """Voor een goal moet de bal boven én onder de korf binnen zoveel korfbreedtes van het midden zijn."""
    goal_gat_s: float = 0.4
    """De eerstvolgende waarneming na 'boven de korf' moet binnen deze tijd vallen."""
    goal_samenvoegen_s: float = 3.0
    uitschieter_dx: float = 1.5
    """Baldetecties verder dan dit (korfbreedtes) van de korf tellen niet als 'eerstvolgende waarneming'."""
    samenvoegen_s: float = 1.0
    """Beelden boven de korf die minder dan dit uit elkaar liggen zijn één schot."""
    assist_binnen_s: float = 5.0
    bezit_herberekenen: bool = True


def _getal(v: str | None) -> float | None:
    return float(v) if v not in (None, "") else None


def _int(v: str | None) -> int | None:
    return int(float(v)) if v not in (None, "") else None


def lees_korven(pad: Path) -> dict[int, list[tuple[int, tuple[float, float, float, float]]]]:
    korven: dict[int, list] = defaultdict(list)
    if not pad.exists():
        return korven
    with open(pad, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            korven[int(r["beeld"])].append((int(r["korf"]), tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))))
    return korven


def herbereken_bezit(detecties: Path) -> dict[int, int]:
    """Bezitter (track) per beeld, opnieuw uitgerekend uit detecties.csv met de huidige regels van
    balbezit.py. Zo profiteren ook oude analyses van verbeteringen, zonder de GPU-pc."""
    import numpy as np

    from .balbezit import Balbezit
    from .teams import ONBEKEND

    nr_van = {"A": 0, "B": 1}
    per_beeld: dict[int, dict] = defaultdict(lambda: {"spelers": [], "tracks": [], "teams": [], "bal": None})
    with open(detecties, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            b = per_beeld[int(r["beeld"])]
            kader = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
            if r["soort"] == "speler":
                b["spelers"].append(kader)
                b["tracks"].append(int(r["track_id"]))
                b["teams"].append(nr_van.get(r["team"], ONBEKEND))
            elif r["soort"] == "bal" and b["bal"] is None:
                b["bal"] = kader
    beelden = sorted(per_beeld)
    if len(beelden) < 2 or not any(b["bal"] for b in per_beeld.values()):
        return {}
    stap = max(min(b2 - b1 for b1, b2 in zip(beelden, beelden[1:])), 1)
    bezit = Balbezit(fps=25.0 / stap)  # fps doet hier alleen iets voor de tijd 'weg'; die gebruiken we niet
    uit = {}
    for nr in beelden:
        b = per_beeld[nr]
        status = bezit.update(np.array([b["bal"]]) if b["bal"] else None,
                              np.array(b["spelers"], dtype=float).reshape(-1, 4),
                              np.array(b["tracks"], dtype=int), np.array(b["teams"], dtype=int))
        if status.bezitter is not None:
            uit[nr] = status.bezitter
    return uit


def lees_teams(detecties: Path) -> dict[tuple[int, int], tuple[str, int | None, int | None]]:
    """(beeld, track) → (team, rugnummer, speler) voor elke spelerdetectie."""
    uit = {}
    if not detecties.exists():
        return uit
    with open(detecties, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["soort"] == "speler":
                uit[(int(r["beeld"]), int(r["track_id"]))] = (r["team"], _int(r.get("rugnummer")),
                                                               _int(r.get("speler")))
    return uit


def _plek(bal: tuple[float, float], korven: list) -> tuple[float, float, int]:
    """(dx, dy, korf) t.o.v. de dichtstbijzijnde korf. dx = afstand tot het midden in
    korfbreedtes; dy = afstand tot de bovenrand in korfhoogtes (negatief = erboven, 1 = onderrand)."""
    beste = None
    for k_nr, (x1, y1, x2, y2) in korven:
        dx = (bal[0] - (x1 + x2) / 2) / max(x2 - x1, 1.0)
        dy = (bal[1] - y1) / max(y2 - y1, 1.0)
        if beste is None or abs(dx) < abs(beste[0]):
            beste = (dx, dy, k_nr)
    return beste


Identiteit = Callable[[int | None, int | None, str, int | None], tuple[str, int | None]]


def vind_acties(map_: Path, fps: float, identiteit: Identiteit | None = None,
                inst: Instellingen | None = None) -> dict:
    """Leest de analyse in ``map_`` en geeft {"schoten": [...], "per_team": {...}, "per_speler": [...]}.

    ``fps`` is die van de video (beeldnummers in de csv's zijn videobeelden). ``identiteit``
    past correcties toe (zie server.overlay.Identiteit)."""
    inst = inst or Instellingen()
    map_ = Path(map_)
    korven = lees_korven(map_ / "korven.csv")
    teams = lees_teams(map_ / "detecties.csv")
    # Bezitter opnieuw uitrekenen (betere regels voor verdediger-tegen-aanvaller); lukt dat niet,
    # dan wat er in balbezit.csv staat.
    try:
        nieuw_bezit = herbereken_bezit(map_ / "detecties.csv") if inst.bezit_herberekenen else {}
    except Exception:  # pragma: no cover - oude of onvolledige bestanden
        nieuw_bezit = {}

    contacten: list[Balcontact] = []
    punten: list[tuple[int, float, float, int]] = []  # (beeld, dx, dy, korf)
    with open(map_ / "balbezit.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            beeld = int(r["beeld"])
            track = nieuw_bezit.get(beeld) if nieuw_bezit else _int(r.get("bezitter_track"))
            if track is not None and (not contacten or contacten[-1].track != track):
                team, nummer, speler = teams.get((beeld, track), (r.get("bezit_team") or "?", None, None))
                if not nieuw_bezit:  # deze kolommen horen bij de bezitter uit balbezit.csv
                    if speler is None:
                        speler = _int(r.get("bezitter_speler"))
                    if nummer is None:
                        nummer = _int(r.get("bezitter_rugnummer"))
                if identiteit is not None:
                    team, nummer = identiteit(track, speler, team, nummer)
                contacten.append(Balcontact(beeld, track, speler, team, nummer))
            if r.get("bal_zichtbaar") != "1" or beeld not in korven:
                continue
            bal = (_getal(r["bal_x"]), _getal(r["bal_y"]))
            if bal[0] is None or bal[1] is None:
                continue
            punten.append((beeld, *_plek(bal, korven[beeld])))

    schoten = _schoten(punten, fps, inst)
    _markeer_goals(schoten, _goals(punten, fps, inst), fps, inst)
    for s in schoten:
        _wie(s, contacten, fps, inst)
    return {"schoten": [asdict(s) for s in schoten], **_tellingen(schoten)}


def _schoten(punten: list, fps: float, inst: Instellingen) -> list[Schot]:
    schoten: list[Schot] = []
    for beeld, dx, dy, korf in punten:
        if not (-inst.schot_hoogte <= dy < 0 and abs(dx) <= inst.schot_breedte):
            continue
        if schoten and (beeld - schoten[-1].eind_beeld) / fps <= inst.samenvoegen_s:
            schoten[-1].eind_beeld = beeld
        else:
            schoten.append(Schot(beeld, round(beeld / fps, 2), korf, False, eind_beeld=beeld))
    return schoten


def _goals(punten: list, fps: float, inst: Instellingen) -> list[int]:
    """Beeldnummers (bal boven de korf) van waarschijnlijke goals."""
    bx = inst.goal_breedte
    goals: list[int] = []
    for i, (b, dx, dy, _) in enumerate(punten[:-1]):
        if not (abs(dx) <= bx and -1.0 <= dy <= 0.2):
            continue
        # Eerstvolgende keer dat we de bal weer bij de korf zien. Losse foute baldetecties ver
        # weg (in #22/#23 één beeld op 3,6 korfbreedtes, midden in het gat) slaan we over.
        rest = [p for p in punten[i + 1:i + 30] if abs(p[1]) <= inst.uitschieter_dx]
        if not rest:
            continue
        b2, dx2, dy2, _ = rest[0]
        if (b2 - b) / fps > inst.goal_gat_s or not (0.7 <= dy2 <= 2.5 and abs(dx2) <= bx):
            continue
        # Daarna nog verder vallend, recht onder de korf.
        daarna = [p for p in rest[1:6] if (p[0] - b2) / fps <= 0.15]
        if daarna and daarna[-1][2] > dy2 and all(abs(p[1]) <= bx + 0.2 for p in daarna):
            if not goals or (b - goals[-1]) / fps > inst.goal_samenvoegen_s:
                goals.append(b)
    return goals


def _markeer_goals(schoten: list[Schot], goals: list[int], fps: float, inst: Instellingen) -> None:
    """Zet goal=True op het schot waar de goal bij hoort; een goal zonder schot wordt een schot."""
    marge = int(round(fps * 1.0))
    for g in goals:
        bij = [s for s in schoten if s.beeld - marge <= g <= s.eind_beeld + marge]
        if bij:
            bij[0].goal = True
        else:
            schoten.append(Schot(g, round(g / fps, 2), 0, True, eind_beeld=g))
    schoten.sort(key=lambda s: s.beeld)


def _persoon(c: Balcontact) -> dict:
    return {"track": c.track, "speler": c.speler, "team": c.team, "rugnummer": c.nummer}


def _zelfde(a: Balcontact, b: Balcontact) -> bool:
    if a.speler is not None and a.speler == b.speler:
        return True
    return a.team == b.team and a.nummer is not None and a.nummer == b.nummer


def _wie(s: Schot, contacten: list[Balcontact], fps: float, inst: Instellingen) -> None:
    voor = [c for c in contacten if c.beeld < s.beeld]
    if not voor:
        return
    schutter = voor[-1]
    s.schutter = _persoon(schutter)
    # Begin van het balbezit van de schutter: zijn eerste contact in de reeks (dezelfde speler
    # kan in balbezit.csv als twee tracks voorkomen als de tracker hem kwijtraakte).
    i = len(voor) - 1
    while i > 0 and _zelfde(voor[i - 1], schutter):
        i -= 1
    if i == 0:
        return
    gever = voor[i - 1]
    if gever.team != schutter.team or schutter.team not in ("A", "B"):
        return
    if (s.beeld - voor[i].beeld) / fps > inst.assist_binnen_s:
        return
    s.assist = _persoon(gever)


def _sleutel(p: dict) -> tuple:
    return (p["team"], "nr", p["rugnummer"]) if p["rugnummer"] is not None else (p["team"], "speler", p["speler"])


def _tellingen(schoten: list[Schot]) -> dict:
    per_team: dict[str, dict] = {t: {"schoten": 0, "goals": 0} for t in ("A", "B")}
    per_speler: dict[tuple, dict] = {}

    def regel(p: dict) -> dict:
        k = _sleutel(p)
        if k not in per_speler:
            per_speler[k] = {"team": p["team"], "rugnummer": p["rugnummer"], "speler": p["speler"],
                             "schoten": 0, "goals": 0, "assists": 0}
        return per_speler[k]

    for s in schoten:
        if s.schutter:
            t = s.schutter["team"]
            if t in per_team:
                per_team[t]["schoten"] += 1
                per_team[t]["goals"] += s.goal
            r = regel(s.schutter)
            r["schoten"] += 1
            r["goals"] += s.goal
        if s.assist and s.goal:
            regel(s.assist)["assists"] += 1
    spelers = sorted(per_speler.values(), key=lambda r: (r["team"], -r["goals"], -r["schoten"]))
    return {"per_team": per_team, "per_speler": spelers}


def schrijf_acties(map_: Path, fps: float) -> dict:
    """Voor de pijplijn: rekent uit en schrijft acties.csv; geeft de tellingen voor de samenvatting."""
    uit = vind_acties(map_, fps)
    with open(Path(map_) / "acties.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["beeld", "tijd_s", "soort", "korf", "schutter_team", "schutter_rugnummer", "schutter_speler",
                    "assist_rugnummer", "assist_speler"])
        for s in uit["schoten"]:
            sch, a = s["schutter"] or {}, s["assist"] or {}
            w.writerow([s["beeld"], s["tijd_s"], "goal" if s["goal"] else "schot", s["korf"], sch.get("team", ""),
                        _leeg(sch.get("rugnummer")), _leeg(sch.get("speler")), _leeg(a.get("rugnummer")),
                        _leeg(a.get("speler"))])
    return {"schoten": len(uit["schoten"]), "goals": sum(s["goal"] for s in uit["schoten"]),
            "per_team": uit["per_team"]}


def _leeg(v) -> str:
    return "" if v is None else str(v)
