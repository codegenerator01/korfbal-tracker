"""Schoten, goals en assists uit de bestanden van een analyse.

Werkt achteraf op balbezit.csv en korven.csv (en detecties.csv voor team en rugnummer van de
bezitter), dus zonder GPU: de Pi kan het voor elke analyse uitrekenen, ook voor oude, en
opnieuw als je spelers hebt gecorrigeerd.

Hoe we het herkennen (alles in beeldpixels; korf en bal draaien samen mee met de camera):

- **Schot**: de bal is te zien bóven de korf (hoger dan de bovenrand) en horizontaal dichtbij,
  binnen één korfbreedte van het midden. Een speler kan de bal niet zo hoog vasthouden, dus de
  bal is dan in de lucht richting korf. Beelden die dicht op elkaar liggen zijn één schot.
- **Goal**: na zo'n beeld boven de korf zien we de bal binnen ``goal_binnen_s`` ónder de korf,
  recht eronder (binnen ``goal_breedte`` korfbreedtes van het midden). Dit is een schatting:
  een bal die vlak vóór of achter de korf langs valt, kan er vanaf de zijkant hetzelfde
  uitzien. Daarom kun je elk schot in de webapp aanklikken en zelf nakijken.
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
    goal_breedte: float = 0.6
    goal_diepte: float = 4.0
    """Bal onder de korf: hooguit zoveel korfhoogtes onder de onderrand."""
    goal_binnen_s: float = 1.2
    samenvoegen_s: float = 1.0
    """Beelden boven de korf die minder dan dit uit elkaar liggen zijn één schot."""
    assist_binnen_s: float = 5.0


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


def _zone(bal: tuple[float, float], korf: tuple[float, float, float, float], inst: Instellingen) -> str | None:
    """'boven' / 'onder' / None: waar de bal is ten opzichte van de korf."""
    x, y = bal
    x1, y1, x2, y2 = korf
    b, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    mx = (x1 + x2) / 2
    if y < y1 and y1 - y <= inst.schot_hoogte * h and abs(x - mx) <= inst.schot_breedte * b:
        return "boven"
    if y > y2 and y - y2 <= inst.goal_diepte * h and abs(x - mx) <= inst.goal_breedte * b:
        return "onder"
    return None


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

    contacten: list[Balcontact] = []
    momenten: list[tuple[int, str, int]] = []  # (beeld, zone, korf)
    with open(map_ / "balbezit.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            beeld = int(r["beeld"])
            track = _int(r.get("bezitter_track"))
            if track is not None and (not contacten or contacten[-1].track != track):
                team, nummer, speler = teams.get((beeld, track), (r.get("bezit_team") or "?", None, None))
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
            for k_nr, xyxy in korven[beeld]:
                zone = _zone(bal, xyxy, inst)
                if zone:
                    momenten.append((beeld, zone, k_nr))
                    break

    schoten = _groepeer(momenten, fps, inst)
    for s in schoten:
        _wie(s, contacten, fps, inst)
    return {"schoten": [asdict(s) for s in schoten], **_tellingen(schoten)}


def _groepeer(momenten: list[tuple[int, str, int]], fps: float, inst: Instellingen) -> list[Schot]:
    schoten: list[Schot] = []
    laatste_boven = None
    for beeld, zone, korf in momenten:
        if zone == "boven":
            if schoten and laatste_boven is not None and (beeld - laatste_boven) / fps <= inst.samenvoegen_s:
                schoten[-1].eind_beeld = beeld
            else:
                schoten.append(Schot(beeld, round(beeld / fps, 2), korf, False, eind_beeld=beeld))
            laatste_boven = beeld
        elif zone == "onder" and schoten and laatste_boven is not None:
            if 0 < (beeld - laatste_boven) / fps <= inst.goal_binnen_s:
                schoten[-1].goal = True
                schoten[-1].eind_beeld = beeld
    return schoten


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
