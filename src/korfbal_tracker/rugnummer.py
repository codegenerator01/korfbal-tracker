"""Rugnummers lezen met standaard-OCR (EasyOCR) en per speler stemmen.

Zonder eigen training gebruiken we EasyOCR (Apache 2.0), beperkt tot cijfers, met de
tekstzoeker: die leest alleen waar hij echt cijfers ziet. Een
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


def rug_zone(frame: np.ndarray, xyxy: np.ndarray, factor: float = 3.0) -> np.ndarray | None:
    """Brede rugzone (breedte 15-85%, hoogte 10-55% van het kader), 3x vergroot. Hierop vindt de
    tekstzoeker het nummer het best (getest op 70 gelabelde ruggen uit een U17-wedstrijd)."""
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    b, h = x2 - x1, y2 - y1
    if h < MIN_HOOGTE_PX or b < 20:
        return None
    hoogte, breedte = frame.shape[:2]
    rx1, rx2 = max(int(x1 + 0.15 * b), 0), min(int(x2 - 0.15 * b), breedte)
    ry1, ry2 = max(int(y1 + 0.10 * h), 0), min(int(y1 + 0.55 * h), hoogte)
    if rx2 - rx1 < 10 or ry2 - ry1 < 10:
        return None
    return cv2.resize(frame[ry1:ry2, rx1:rx2], None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)


def rug_uitsnedes(frame: np.ndarray, xyxy: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Beide uitsnedes die de lezer gebruikt: (brede rugzone, rug-uitsnede)."""
    smal = rug_uitsnede(frame, xyxy)
    breed = rug_zone(frame, xyxy)
    if smal is None or breed is None:
        return None
    return breed, smal


def geldig_nummer(tekst: str) -> int | None:
    tekst = tekst.strip()
    if not tekst.isdigit() or not 1 <= len(tekst) <= 2:
        return None
    n = int(tekst)
    return n if 0 <= n <= 99 else None


class RugnummerLezer:
    """Leest één nummer van een rug. De EasyOCR-modellen worden de eerste keer gedownload.

    Werkwijze (getest op 112 gelabelde spelers uit een echte wedstrijd, waarvan 70 met een
    leesbaar nummer):

    1. de tekstzoeker (``readtext``) op de brede rugzone;
    2. niets gevonden: de tekstzoeker op de smallere rug-uitsnede, iets gevoeliger afgesteld.

    Dat gaf 50% juist, 0% fout en 0 valse nummers op ruggen zonder leesbaar nummer. De oude
    manier (``recognize`` op de hele uitsnede, zonder tekstzoeker) gaf 20% juist maar 31% fout:
    die leest altijd iets, ook strepen en armen (11 werd 1, 12 werd 72).
    """

    def __init__(self, min_zekerheid: float = 0.5, reader=None, met_tekstzoeker: bool = True) -> None:
        if reader is None:
            import easyocr
            import torch

            reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
        self._reader = reader
        self.min_zekerheid = min_zekerheid

    def __call__(self, uitsnede) -> tuple[int, float] | None:
        """``uitsnede``: (brede zone, rug-uitsnede) uit ``rug_uitsnedes``, of één beeld."""
        breed, smal = uitsnede if isinstance(uitsnede, tuple) else (uitsnede, uitsnede)
        beste = self._beste(self._reader.readtext(breed, allowlist="0123456789", detail=1))
        if beste is None:
            beste = self._beste(self._reader.readtext(smal, allowlist="0123456789", detail=1,
                                                      text_threshold=0.5, low_text=0.3))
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
    """Verzamelt lezingen per track en zet het nummer vast zodra het zeker is.

    Een vastgezet nummer blijft bij de track staan (ook als er daarna een keer iets anders
    gelezen wordt) en die track wordt daarna nog maar heel af en toe gecontroleerd: alleen om
    achteraf te zien of de tracker twee spelers verwisseld heeft. Dat scheelt veel OCR-werk.
    """

    def __init__(self, min_stemmen: int = 3, min_aandeel: float = 0.6, controle_factor: int = 6) -> None:
        self.min_stemmen = min_stemmen
        self.min_aandeel = min_aandeel
        self.controle_factor = controle_factor
        self._tracks: dict[int, _Stemmen] = defaultdict(lambda: _Stemmen(Counter()))
        self._vast: dict[int, int] = {}
        self._geerfd: set[int] = set()

    def moet_lezen(self, track_id: int, beeld: int, interval: int) -> bool:
        s = self._tracks[track_id]
        if track_id in self._vast:
            interval *= self.controle_factor  # bij 2 per seconde: nog eens per 3 s ter controle
        return beeld - s.laatst_gelezen >= interval

    def aangevraagd(self, track_id: int, beeld: int) -> None:
        """Lezing is onderweg (in de OCR-thread): niet meteen opnieuw vragen."""
        self._tracks[track_id].laatst_gelezen = beeld

    def gelezen(self, track_id: int, beeld: int, nummer: int | None) -> None:
        s = self._tracks[track_id]
        s.laatst_gelezen = max(s.laatst_gelezen, beeld)
        if nummer is not None:
            s.teller[nummer] += 1
            s.geschiedenis.append((beeld, nummer))
            if track_id not in self._vast or track_id in self._geerfd:
                gestemd = self._meerderheid(s)
                if gestemd is not None:
                    self._vast[track_id] = gestemd
                    self._geerfd.discard(track_id)
            else:
                # Controle: geven de laatste lezingen allemaal een ander nummer, dan heeft de
                # tracker spelers verwisseld en zetten we het nieuwe nummer vast.
                laatste = [n for _, n in s.geschiedenis[-self.min_stemmen:]]
                if (len(laatste) == self.min_stemmen and len(set(laatste)) == 1
                        and laatste[0] != self._vast[track_id]):
                    self._vast[track_id] = laatste[0]

    def _meerderheid(self, s: _Stemmen) -> int | None:
        if not s.teller:
            return None
        nummer, stemmen = s.teller.most_common(1)[0]
        if stemmen >= self.min_stemmen and stemmen / sum(s.teller.values()) >= self.min_aandeel:
            return nummer
        return None

    def erf(self, track_id: int, nummer: int) -> None:
        """Nieuw volgnummer van een speler die we al kenden: neem zijn nummer meteen over."""
        if track_id not in self._vast:
            self._vast[track_id] = nummer
            self._geerfd.add(track_id)

    def is_vast(self, track_id: int) -> bool:
        return track_id in self._vast

    def nummer(self, track_id: int) -> int | None:
        return self._vast.get(track_id)

    def lezingen(self) -> dict[int, list[tuple[int, int]]]:
        """Alle geslaagde lezingen per track, op volgorde van beeld (voor het spelersgeheugen)."""
        return {tid: list(s.geschiedenis) for tid, s in self._tracks.items() if s.geschiedenis}

    def overzicht(self) -> list[dict]:
        rijen = []
        for tid, s in sorted(self._tracks.items()):
            if not s.teller and tid not in self._vast:
                continue
            beste, stemmen = s.teller.most_common(1)[0] if s.teller else (None, 0)
            rijen.append({"track_id": tid, "nummer": self.nummer(tid), "meest_gelezen": beste, "stemmen": stemmen,
                          "lezingen": sum(s.teller.values()), "geerfd": tid in self._geerfd})
        return rijen
