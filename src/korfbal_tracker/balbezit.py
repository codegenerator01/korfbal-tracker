"""Balbezit bijhouden en onthouden waar de bal voor het laatst was.

Per beeld bepalen we wie de bal heeft: de speler wiens kader de bal raakt, of anders de
speler die het dichtst bij de bal staat (binnen een halve spelerslengte). Om te voorkomen
dat het bezit heen en weer springt als een pass langs een tegenstander gaat, wisselt het
teambezit pas als dezelfde speler de bal een paar beelden achter elkaar heeft.

Is de bal niet te zien (in een hand, achter een lichaam, buiten beeld), dan onthouden we
de laatste positie en de laatste bezitter. Het bezit blijft dan bij dat team, tot de bal
te lang weg is; daarna telt de tijd als "onbekend".

Let op: posities zijn in pixels van het beeld. Bij een meedraaiende camera schuift de
onthouden positie dus niet mee met de camera.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .teams import ONBEKEND


@dataclass
class BalStatus:
    zichtbaar: bool
    positie: tuple[float, float] | None
    """Midden van de bal in pixels: nu gezien, of de laatst bekende positie."""
    bezitter: int | None
    """Track-ID van de speler die de bal heeft (of het laatst had)."""
    team: int
    """Team in balbezit (0, 1) of ONBEKEND."""
    seconden_weg: float
    """Hoe lang de bal al niet gezien is (0 als hij zichtbaar is)."""


def dichtstbijzijnde_speler(bal: tuple[float, float], kaders: np.ndarray, max_factor: float = 0.5,
                           voorkeur: int | None = None, gelijk: float = 0.15) -> int | None:
    """Index van de speler die de bal heeft, of None als niemand dichtbij genoeg is.

    Afstand = afstand van het balmidden tot het spelerkader (0 als de bal erin zit), gedeeld door
    de lengte van de speler. Zo werkt het even goed voor spelers dichtbij als ver van de camera.

    In korfbal staat de verdediger tegen de aanvaller aan, dus de bal zit vaak in twee kaders
    tegelijk. Dan: blijft de bal bij wie hem al had (``voorkeur``) als die net zo dichtbij is, en
    anders bij de speler bij wie de bal het hoogst zit (in de handen boven het hoofd = schutter).
    In #22 kreeg een verdediger zo de goal van een vrije worp.
    """
    if len(kaders) == 0:
        return None
    x, y = bal
    x1, y1, x2, y2 = kaders[:, 0], kaders[:, 1], kaders[:, 2], kaders[:, 3]
    dx = np.maximum(np.maximum(x1 - x, 0), x - x2)
    dy = np.maximum(np.maximum(y1 - y, 0), y - y2)
    lengte = np.maximum(y2 - y1, 1.0)
    relatief = np.hypot(dx, dy) / lengte
    beste = float(relatief.min())
    if beste > max_factor:
        return None
    if voorkeur is not None and 0 <= voorkeur < len(kaders) and relatief[voorkeur] <= beste + gelijk:
        return int(voorkeur)
    kandidaten = np.flatnonzero(relatief <= beste + 0.05)
    if len(kandidaten) == 1:
        return int(kandidaten[0])
    hoogte_in_kader = (y - y1[kandidaten]) / lengte[kandidaten]  # 0 = bovenkant, 1 = voeten
    return int(kandidaten[int(np.argmin(hoogte_in_kader))])


@dataclass
class Balbezit:
    fps: float
    """Beelden per seconde van wat er geanalyseerd wordt (dus na overslaan van beelden)."""
    bevestig_beelden: int = 3
    """Zoveel beelden achter elkaar bij dezelfde speler voordat het teambezit wisselt."""
    max_weg_s: float = 8.0
    """Na zoveel seconden zonder bal telt het bezit als onbekend."""

    seconden: dict[int, float] = field(default_factory=lambda: {0: 0.0, 1: 0.0, ONBEKEND: 0.0})
    _positie: tuple[float, float] | None = None
    _bezitter: int | None = None
    _team: int = ONBEKEND
    _kandidaat: tuple[int, int] | None = None  # (track_id, team)
    _kandidaat_teller: int = 0
    _beelden_weg: int = 0

    def update(self, bal_xyxy: np.ndarray | None, spelers_xyxy: np.ndarray, track_ids: np.ndarray,
               teams: np.ndarray) -> BalStatus:
        zichtbaar = bal_xyxy is not None and len(bal_xyxy) > 0
        if zichtbaar:
            x1, y1, x2, y2 = (float(v) for v in np.asarray(bal_xyxy).reshape(-1, 4)[0])
            self._positie = ((x1 + x2) / 2, (y1 + y2) / 2)
            self._beelden_weg = 0
            voorkeur = next((k for k, t in enumerate(track_ids) if int(t) == self._bezitter), None)
            i = dichtstbijzijnde_speler(self._positie, spelers_xyxy, voorkeur=voorkeur)
            if i is not None:
                self._houder(int(track_ids[i]), int(teams[i]))
            else:
                # Bal in de lucht (pass of schot): bezit blijft bij het team dat hem had.
                self._kandidaat, self._kandidaat_teller = None, 0
        else:
            self._beelden_weg += 1

        seconden_weg = self._beelden_weg / self.fps
        team = self._team if seconden_weg <= self.max_weg_s else ONBEKEND
        self.seconden[team] += 1.0 / self.fps
        return BalStatus(zichtbaar, self._positie, self._bezitter, team, seconden_weg)

    def _houder(self, track_id: int, team: int) -> None:
        if self._kandidaat == (track_id, team):
            self._kandidaat_teller += 1
        else:
            self._kandidaat, self._kandidaat_teller = (track_id, team), 1
        if self._kandidaat_teller >= self.bevestig_beelden:
            self._bezitter = track_id
            if team != ONBEKEND:
                self._team = team

    def percentages(self) -> dict[str, float]:
        totaal = sum(self.seconden.values()) or 1.0
        namen = {0: "A", 1: "B", ONBEKEND: "onbekend"}
        return {namen[t]: round(100 * s / totaal, 1) for t, s in self.seconden.items()}

    def samenvatting(self) -> dict:
        bekend = self.seconden[0] + self.seconden[1]
        return {
            "procent_van_tijd": self.percentages(),
            "procent_van_bekend": {
                "A": round(100 * self.seconden[0] / bekend, 1) if bekend else 0.0,
                "B": round(100 * self.seconden[1] / bekend, 1) if bekend else 0.0,
            },
            "seconden": {k: round(v, 1) for k, v in zip(("A", "B", "onbekend"),
                                                        (self.seconden[0], self.seconden[1], self.seconden[ONBEKEND]))},
        }
