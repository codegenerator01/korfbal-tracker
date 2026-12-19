"""Koppelt de spelers uit een analyse aan de ingevoerde selecties (rugnummer → naam).

De analyse kent alleen "team A" en "team B" (op shirtkleur, volgorde willekeurig). Welke
ploeg welke kleur droeg, leiden we af uit de gelezen rugnummers: de indeling waarbij de
meeste nummers in de selectie voorkomen, wint.
"""

from __future__ import annotations

import csv
from pathlib import Path


def lees_spelers(pad: Path) -> list[dict]:
    with open(pad, newline="", encoding="utf-8") as f:
        rijen = list(csv.DictReader(f))
    for r in rijen:
        r["speler"] = int(r["speler"])
        r["rugnummer"] = int(r["rugnummer"]) if r.get("rugnummer") else None
        r["beelden"] = int(r.get("beelden") or 0)
        r["eerste_beeld"] = int(r.get("eerste_beeld") or 0)
        r["laatste_beeld"] = int(r.get("laatste_beeld") or 0)
    return rijen


def _treffers(spelers: list[dict], team: str, ploeg: dict | None) -> int:
    if ploeg is None:
        return 0
    nummers = {s["nummer"] for s in ploeg["spelers"]}
    return sum(1 for s in spelers if s["team"] == team and s["rugnummer"] in nummers)


def koppel_ploegen(spelers: list[dict], ploegen: list[dict]) -> dict[str, dict | None]:
    """Geeft {"A": ploeg of None, "B": ploeg of None}."""
    p1 = ploegen[0] if ploegen else None
    p2 = ploegen[1] if len(ploegen) > 1 else None
    recht = _treffers(spelers, "A", p1) + _treffers(spelers, "B", p2)
    om = _treffers(spelers, "A", p2) + _treffers(spelers, "B", p1)
    return {"A": p2, "B": p1} if om > recht else {"A": p1, "B": p2}


def stel_selecties_voor(spelers: list[dict], min_beelden: int = 25, max_per_team: int = 16) -> dict[str, list[int]]:
    """Rugnummers per team (A, B) die vaak genoeg gezien zijn om een echte speler te zijn.

    Losse misleesingen (een nummer dat maar heel even voorkomt) laten we weg; per team hooguit
    ``max_per_team`` nummers, de meest geziene eerst.
    """
    per_team: dict[str, dict[int, int]] = {"A": {}, "B": {}}
    for s in spelers:
        if s["team"] in per_team and s["rugnummer"] is not None:
            per_team[s["team"]][s["rugnummer"]] = per_team[s["team"]].get(s["rugnummer"], 0) + s["beelden"]
    uit = {}
    for team, nummers in per_team.items():
        goed = [n for n, b in sorted(nummers.items(), key=lambda kv: -kv[1]) if b >= min_beelden][:max_per_team]
        uit[team] = sorted(goed)
    return uit


def spelers_met_namen(spelers: list[dict], ploegen: list[dict]) -> dict:
    koppeling = koppel_ploegen(spelers, ploegen)
    uit = []
    for s in spelers:
        ploeg = koppeling.get(s["team"])
        namen = {p["nummer"]: p["naam"] for p in ploeg["spelers"]} if ploeg else {}
        uit.append({**s, "ploeg": ploeg["naam"] if ploeg else None,
                    "naam": (namen.get(s["rugnummer"]) or None) if s["rugnummer"] is not None else None})
    uit.sort(key=lambda s: (s["team"], s["rugnummer"] is None, s["rugnummer"] or 0, -s["beelden"]))
    return {"koppeling": {t: ({"id": p["id"], "naam": p["naam"]} if p else None) for t, p in koppeling.items()},
            "spelers": uit}
