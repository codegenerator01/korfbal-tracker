"""Spelers in twee teams indelen op basis van shirtkleur.

Werkwijze:
1. Van elk spelerkader nemen we het romp-deel (waar het shirt zit).
2. Daarvan maken we een kleur-vingerafdruk: een histogram van tint (hue),
   gewogen naar verzadiging, plus de gemiddelde kleur in Lab-ruimte.
3. K-means deelt alle vingerafdrukken in twee groepen: de twee teams.
4. Wie ver van beide groepen af ligt (scheidsrechter, publiek, wissels in
   trainingspak) krijgt team ONBEKEND.

Per gevolgde speler (track) stemmen we over meerdere beelden, zodat één
verkeerd beeld het team niet omgooit.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ONBEKEND = -1
TINT_BAKJES = 12


def romp_uitsnede(frame: np.ndarray, xyxy: np.ndarray) -> np.ndarray | None:
    """Snijdt het shirtdeel uit een spelerkader: midden in de breedte, bovenste helft zonder hoofd."""
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    b, h = x2 - x1, y2 - y1
    if b < 6 or h < 12:
        return None
    rx1, rx2 = int(x1 + 0.25 * b), int(x2 - 0.25 * b)
    ry1, ry2 = int(y1 + 0.18 * h), int(y1 + 0.50 * h)
    hoogte, breedte = frame.shape[:2]
    rx1, rx2 = max(rx1, 0), min(rx2, breedte)
    ry1, ry2 = max(ry1, 0), min(ry2, hoogte)
    if rx2 - rx1 < 3 or ry2 - ry1 < 3:
        return None
    return frame[ry1:ry2, rx1:rx2]


def kleur_kenmerk(uitsnede: np.ndarray) -> np.ndarray:
    """Kleur-vingerafdruk van een shirt-uitsnede (BGR)."""
    hsv = cv2.cvtColor(uitsnede, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    tint, verz, helder = hsv[:, 0], hsv[:, 1] / 255.0, hsv[:, 2] / 255.0
    gewicht = verz * helder
    hist, _ = np.histogram(tint, bins=TINT_BAKJES, range=(0, 180), weights=gewicht)
    totaal = hist.sum()
    hist = hist / totaal if totaal > 0 else hist

    lab = cv2.cvtColor(uitsnede, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    lab_mediaan = np.median(lab, axis=0) / 255.0

    # Wit en zwart shirts hebben nauwelijks tint: helderheid en verzadiging onderscheiden ze.
    extra = np.array([verz.mean(), helder.mean()], dtype=np.float32)
    return np.concatenate([hist.astype(np.float32), lab_mediaan, extra])


class TeamIndeler:
    """Leert twee shirtkleuren uit voorbeelden en deelt daarna spelers in."""

    def __init__(self, uitschieter_factor: float = 2.0, seed: int = 0) -> None:
        self.uitschieter_factor = uitschieter_factor
        self.seed = seed
        self._schaler: StandardScaler | None = None
        self._kmeans: KMeans | None = None
        self._grens: float = np.inf

    @property
    def is_getraind(self) -> bool:
        return self._kmeans is not None

    def train(self, uitsnedes: list[np.ndarray]) -> None:
        kenmerken = np.stack([kleur_kenmerk(u) for u in uitsnedes])
        if len(kenmerken) < 4:
            raise ValueError("Te weinig spelers gevonden om teams te leren (minimaal 4 nodig).")
        self._schaler = StandardScaler().fit(kenmerken)
        x = self._schaler.transform(kenmerken)
        self._kmeans = KMeans(n_clusters=2, n_init=10, random_state=self.seed).fit(x)
        afstanden = self._kmeans.transform(x).min(axis=1)
        # Grens voor "hoort bij geen van beide teams": ruim boven de gewone spreiding.
        self._grens = float(np.percentile(afstanden, 90)) * self.uitschieter_factor

    def voorspel(self, uitsnedes: list[np.ndarray]) -> np.ndarray:
        if not self.is_getraind:
            raise RuntimeError("TeamIndeler is nog niet getraind")
        if not uitsnedes:
            return np.zeros(0, dtype=int)
        x = self._schaler.transform(np.stack([kleur_kenmerk(u) for u in uitsnedes]))
        afstanden = self._kmeans.transform(x)
        teams = afstanden.argmin(axis=1)
        teams[afstanden.min(axis=1) > self._grens] = ONBEKEND
        return teams.astype(int)

    def team_kleuren_bgr(self) -> list[tuple[int, int, int]]:
        """Benadering van de shirtkleur per team (voor tekenen), uit de Lab-mediaan van elk cluster."""
        if not self.is_getraind:
            raise RuntimeError("TeamIndeler is nog niet getraind")
        centra = self._schaler.inverse_transform(self._kmeans.cluster_centers_)
        kleuren = []
        for c in centra:
            lab = np.clip(c[TINT_BAKJES : TINT_BAKJES + 3] * 255.0, 0, 255).astype(np.uint8)
            bgr = cv2.cvtColor(lab.reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0]
            kleuren.append(tuple(int(v) for v in bgr))
        return kleuren


class TrackTeamStemmer:
    """Houdt per track bij welk team het vaakst is voorspeld."""

    def __init__(self, min_stemmen: int = 3) -> None:
        self.min_stemmen = min_stemmen
        self._stemmen: dict[int, Counter] = defaultdict(Counter)

    def stem(self, track_id: int, team: int) -> None:
        if track_id < 0 or team == ONBEKEND:
            return
        self._stemmen[track_id][team] += 1

    def moet_stemmen(self, track_id: int, beeld_nr: int, zeker_na: int = 15, elk_zeker: int = 10) -> bool:
        """Kleur bepalen kost processortijd: is een track al zeker (15 stemmen, ruime meerderheid),
        dan nog maar elk 10e beeld, zodat een wissel van speler nog wel opvalt."""
        stemmen = self._stemmen.get(track_id)
        if not stemmen:
            return True
        totaal = sum(stemmen.values())
        if totaal < zeker_na or stemmen.most_common(1)[0][1] < 0.9 * totaal:
            return True
        return beeld_nr % elk_zeker == track_id % elk_zeker

    def team(self, track_id: int) -> int:
        stemmen = self._stemmen.get(track_id)
        if not stemmen or sum(stemmen.values()) < self.min_stemmen:
            return ONBEKEND
        return stemmen.most_common(1)[0][0]

    def alle(self) -> dict[int, int]:
        return {tid: self.team(tid) for tid in self._stemmen}
