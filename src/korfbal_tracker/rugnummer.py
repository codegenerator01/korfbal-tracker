"""Rugnummers lezen met standaard-OCR (EasyOCR) en per speler stemmen.

Zonder eigen training gebruiken we EasyOCR (Apache 2.0), beperkt tot cijfers. Een
rugnummer is lang niet in elk beeld leesbaar (speler draait, staat achter een ander,
staat te ver weg), dus:

- lezen we alleen spelers die groot genoeg in beeld zijn;
- lezen we elke speler hooguit twee keer per seconde, en stoppen we zodra het nummer zeker is;
- stemmen we per track: een nummer telt pas als het minstens 3 keer gelezen is en
  minstens 60% van de lezingen uitmaakt.

Wat zonder training niet goed gaat: kleine of schuine nummers, nummers op de voorkant
die half bedekt zijn, en tracks die halverwege van speler wisselen. Een fout gelezen
nummer kun je later in de webapp corrigeren.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np

MIN_HOOGTE_PX = 90
"""Spelers kleiner dan dit (in pixels) zijn te ver weg om een nummer te lezen."""


def rug_uitsnede(frame: np.ndarray, xyxy: np.ndarray, doelhoogte: int = 160) -> np.ndarray | None:
    """Snijdt het rugdeel uit een spelerkader en vergroot het, zodat cijfers goed leesbaar zijn."""
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    b, h = x2 - x1, y2 - y1
    if h < MIN_HOOGTE_PX or b < 20:
        return None
    hoogte, breedte = frame.shape[:2]
    rx1, rx2 = max(int(x1 + 0.12 * b), 0), min(int(x2 - 0.12 * b), breedte)
    ry1, ry2 = max(int(y1 + 0.12 * h), 0), min(int(y1 + 0.55 * h), hoogte)
    if rx2 - rx1 < 10 or ry2 - ry1 < 10:
        return None
    uit = frame[ry1:ry2, rx1:rx2]
    schaal = doelhoogte / uit.shape[0]
    return cv2.resize(uit, None, fx=schaal, fy=schaal, interpolation=cv2.INTER_CUBIC)


def geldig_nummer(tekst: str) -> int | None:
    tekst = tekst.strip()
    if not tekst.isdigit() or not 1 <= len(tekst) <= 2:
        return None
    n = int(tekst)
    return n if 0 <= n <= 99 else None


class RugnummerLezer:
    """Leest één nummer uit een rug-uitsnede. De EasyOCR-modellen worden de eerste keer gedownload."""

    def __init__(self, min_zekerheid: float = 0.5, reader=None) -> None:
        if reader is None:
            import easyocr
            import torch

            reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
        self._reader = reader
        self.min_zekerheid = min_zekerheid

    def __call__(self, uitsnede: np.ndarray) -> tuple[int, float] | None:
        # Eerst tekst zoeken in de uitsnede; levert dat geen zeker nummer op, dan de hele
        # uitsnede als één tekstregel lezen (dat ging in onze proef vaak beter).
        beste = self._beste(self._reader.readtext(uitsnede, allowlist="0123456789", detail=1))
        if beste is None:
            beste = self._beste(self._reader.recognize(uitsnede, allowlist="0123456789", detail=1))
        return beste

    def _beste(self, resultaten) -> tuple[int, float] | None:
        beste: tuple[int, float] | None = None
        for r in resultaten:
            tekst, zekerheid = r[1], float(r[2])
            n = geldig_nummer(tekst)
            if n is not None and zekerheid >= self.min_zekerheid and (beste is None or zekerheid > beste[1]):
                beste = (n, zekerheid)
        return beste


@dataclass
class _Stemmen:
    teller: Counter
    laatst_gelezen: int = -(10**9)
    geschiedenis: list = field(default_factory=list)  # (beeld, nummer) per geslaagde lezing


class RugnummerStemmer:
    """Verzamelt lezingen per track en bepaalt het nummer."""

    def __init__(self, min_stemmen: int = 3, min_aandeel: float = 0.6, genoeg_stemmen: int = 8,
                 zeker_factor: int = 5) -> None:
        self.min_stemmen = min_stemmen
        self.min_aandeel = min_aandeel
        self.genoeg_stemmen = genoeg_stemmen
        self.zeker_factor = zeker_factor
        self._tracks: dict[int, _Stemmen] = defaultdict(lambda: _Stemmen(Counter()))

    def moet_lezen(self, track_id: int, beeld: int, interval: int) -> bool:
        s = self._tracks[track_id]
        if self.nummer(track_id) is not None and s.teller.most_common(1)[0][1] >= self.genoeg_stemmen:
            # Al zeker: minder vaak lezen om tijd te sparen, maar niet stoppen, zodat het
            # spelersgeheugen nog ziet als de tracker halverwege van speler wisselt.
            interval *= self.zeker_factor
        return beeld - s.laatst_gelezen >= interval

    def gelezen(self, track_id: int, beeld: int, nummer: int | None) -> None:
        s = self._tracks[track_id]
        s.laatst_gelezen = beeld
        if nummer is not None:
            s.teller[nummer] += 1
            s.geschiedenis.append((beeld, nummer))

    def nummer(self, track_id: int) -> int | None:
        s = self._tracks.get(track_id)
        if not s or not s.teller:
            return None
        nummer, stemmen = s.teller.most_common(1)[0]
        if stemmen >= self.min_stemmen and stemmen / sum(s.teller.values()) >= self.min_aandeel:
            return nummer
        return None

    def lezingen(self) -> dict[int, list[tuple[int, int]]]:
        """Alle geslaagde lezingen per track, op volgorde van beeld (voor het spelersgeheugen)."""
        return {tid: list(s.geschiedenis) for tid, s in self._tracks.items() if s.geschiedenis}

    def overzicht(self) -> list[dict]:
        rijen = []
        for tid, s in sorted(self._tracks.items()):
            if not s.teller:
                continue
            beste, stemmen = s.teller.most_common(1)[0]
            rijen.append({"track_id": tid, "nummer": self.nummer(tid), "meest_gelezen": beste, "stemmen": stemmen,
                          "lezingen": sum(s.teller.values())})
        return rijen
