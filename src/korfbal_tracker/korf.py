"""De korf herkennen zonder eigen training.

We gebruiken een zero-shot detector: een model dat objecten vindt op basis van een
tekstomschrijving ("basket"). Standaard is dat Grounding DINO tiny (Apache 2.0) via
Hugging Face transformers. Zo'n model kent het woord "korfbal" niet en is trager dan
RF-DETR, daarom:

- draaien we het niet op elk beeld, maar ongeveer twee keer per seconde;
- onthouden we de korf daartussen, en laten we hem los als hij te lang niet is gezien
  (de camera draait mee, dus een oude positie wordt snel onjuist);
- filteren we op vorm en grootte: een korf is klein en ongeveer even breed als hoog.

Wat zonder training niet goed gaat: korven die heel klein of half buiten beeld zijn,
en andere ronde dingen (lampen, basketbalringen in dezelfde zaal). In fase 1 nemen we
de korf op in het eigen getrainde model; dan wordt dit veel betrouwbaarder.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STANDAARD_MODEL = "IDEA-Research/grounding-dino-tiny"
STANDAARD_OMSCHRIJVINGEN = ("basket", "hoop basket on a pole")


@dataclass
class Korf:
    xyxy: tuple[float, float, float, float]
    zekerheid: float

    @property
    def midden(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return (x1 + x2) / 2, (y1 + y2) / 2


def filter_korven(kandidaten: list[Korf], breedte: int, hoogte: int, max_aantal: int = 2) -> list[Korf]:
    """Houdt kandidaten over die op een korf lijken: klein en ongeveer vierkant. Hoogste zekerheid eerst."""
    goed = []
    for k in kandidaten:
        x1, y1, x2, y2 = k.xyxy
        b, h = x2 - x1, y2 - y1
        if b <= 2 or h <= 2:
            continue
        if not 0.4 <= b / h <= 2.5:
            continue
        if (b * h) / (breedte * hoogte) > 0.05:  # meer dan 5% van het beeld: geen korf
            continue
        goed.append(k)
    goed.sort(key=lambda k: -k.zekerheid)
    gekozen: list[Korf] = []
    for k in goed:  # overlappende dubbele vondsten (twee omschrijvingen) samenvoegen
        if all(_iou(k.xyxy, g.xyxy) < 0.3 for g in gekozen):
            gekozen.append(k)
        if len(gekozen) >= max_aantal:
            break
    return gekozen


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    snij = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    opp = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - snij
    return snij / opp if opp > 0 else 0.0


class KorfDetector:
    """Zoekt korven met een zero-shot model uit Hugging Face (wordt de eerste keer gedownload)."""

    def __init__(self, model: str = STANDAARD_MODEL, omschrijvingen=STANDAARD_OMSCHRIJVINGEN,
                 drempel: float = 0.3, pijplijn=None) -> None:
        if pijplijn is None:
            import torch
            from transformers import pipeline

            pijplijn = pipeline("zero-shot-object-detection", model=model,
                                device=0 if torch.cuda.is_available() else -1)
        self._pijplijn = pijplijn
        self.omschrijvingen = list(omschrijvingen)
        self.drempel = drempel

    def __call__(self, frames: list[np.ndarray]) -> list[list[Korf]]:
        from PIL import Image

        beelden = [Image.fromarray(f[:, :, ::-1]) for f in frames]  # BGR → RGB
        invoer = [{"image": b, "candidate_labels": self.omschrijvingen} for b in beelden]
        uitkomsten = self._pijplijn(invoer, threshold=self.drempel)
        if beelden and uitkomsten and isinstance(uitkomsten[0], dict):
            uitkomsten = [uitkomsten]  # één beeld: de pijplijn kan dan een platte lijst geven
        resultaat = []
        for frame, vondsten in zip(frames, uitkomsten):
            kandidaten = [Korf((v["box"]["xmin"], v["box"]["ymin"], v["box"]["xmax"], v["box"]["ymax"]), float(v["score"]))
                          for v in vondsten]
            resultaat.append(filter_korven(kandidaten, frame.shape[1], frame.shape[0]))
        return resultaat


@dataclass
class KorfGeheugen:
    """Onthoudt de laatst gevonden korven tussen twee zoekbeurten door."""

    fps: float
    vergeet_na_s: float = 2.0
    korven: list[Korf] = field(default_factory=list)
    _leeftijd: int = 0

    def gezien(self, korven: list[Korf]) -> None:
        if korven:
            self.korven, self._leeftijd = korven, 0

    def tik(self) -> list[Korf]:
        """Aanroepen per geanalyseerd beeld. Geeft de korven die nu (nog) gelden."""
        self._leeftijd += 1
        if self._leeftijd / self.fps > self.vergeet_na_s:
            self.korven = []
        return self.korven

    @property
    def vers(self) -> bool:
        return self._leeftijd <= 1


def bal_bij_korf(bal: tuple[float, float] | None, korven: list[Korf], marge: float = 1.5) -> bool:
    """Is de bal binnen ``marge`` korfbreedtes van een korf? Eerste stap richting schot- en goaldetectie."""
    if bal is None:
        return False
    for k in korven:
        x1, y1, x2, y2 = k.xyxy
        mx, my = k.midden
        straal = max(x2 - x1, y2 - y1) * marge
        if abs(bal[0] - mx) <= straal and abs(bal[1] - my) <= straal:
            return True
    return False
