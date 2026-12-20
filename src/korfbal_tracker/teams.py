"""Spelers in twee teams indelen op basis van shirtkleur.

Werkwijze:
1. Van elk spelerkader nemen we het romp-deel (waar het shirt zit).
2. Daarvan maken we een kleur-vingerafdruk: de kleur (Lab a*/b*) van de verzadigde
   pixels, plus het aandeel donkere en witte pixels.
3. K-means deelt alle vingerafdrukken in drie groepen: de witste (scheidsrechter) of
   een kleine afwijkende groep is "geen team", de andere twee zijn de teams.
4. Wie ver van beide groepen af ligt (scheidsrechter, publiek, wissels in
   trainingspak) krijgt team ONBEKEND.

Per gevolgde speler (track) stemmen we over meerdere beelden, zodat één
verkeerd beeld het team niet omgooit.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ONBEKEND = -1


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
    """Kleur-vingerafdruk van een shirt-uitsnede (BGR).

    - a* en b* (Lab) van de verzadigde pixels: de echte shirtkleur, los van licht/donker. Zo
      liggen oranje en rood uit elkaar, ook als er zwart in het shirt zit;
    - het aandeel donkere pixels (zwarte delen van een shirt, schaduw);
    - het aandeel witte/grijze pixels (scheidsrechter, witte shirts).

    Getest op echte uitsnedes van een U17-wedstrijd (oranje tegen rood-zwart, scheidsrechter
    in grijswit): 24 van 24 tracks goed, tegen 15 van 24 met het oude kenmerk (tint-histogram).
    """
    hsv = cv2.cvtColor(uitsnede, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    verz, helder = hsv[:, 1] / 255.0, hsv[:, 2] / 255.0
    verzadigd = (verz > 0.35) & (helder > 0.25)
    lab = cv2.cvtColor(uitsnede, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    if verzadigd.sum() >= max(3, 0.05 * len(lab)):
        ab = np.median(lab[verzadigd, 1:], axis=0) / 255.0
    else:
        ab = np.array([128.0, 128.0], dtype=np.float32) / 255.0  # geen kleur: neutraal grijs
    donker = float((helder < 0.2).mean())
    wit = float(((verz < 0.15) & (helder > 0.7)).mean())
    return np.array([ab[0], ab[1], donker, wit], dtype=np.float32)


WIT = 3  # plaats van "aandeel wit" in het kenmerk


class TeamIndeler:
    """Leert twee shirtkleuren uit voorbeelden en deelt daarna spelers in."""

    def __init__(self, uitschieter_factor: float = 2.0, seed: int = 0) -> None:
        self.uitschieter_factor = uitschieter_factor
        self.seed = seed
        self._schaler: StandardScaler | None = None
        self._kmeans: KMeans | None = None
        self._grens: float = np.inf
        self._cluster_team: dict[int, int] = {}
        self._kleuren: list[tuple[int, int, int]] = []
        self._kleurloos_regel = False

    @property
    def is_getraind(self) -> bool:
        return self._kmeans is not None

    def train(self, uitsnedes: list[np.ndarray]) -> None:
        if len(uitsnedes) < 4:
            raise ValueError("Te weinig spelers gevonden om teams te leren (minimaal 4 nodig).")
        kenmerken = np.stack([kleur_kenmerk(u) for u in uitsnedes])
        if len(kenmerken) < 4:
            raise ValueError("Te weinig spelers gevonden om teams te leren (minimaal 4 nodig).")
        self._schaler = StandardScaler().fit(kenmerken)
        x = self._schaler.transform(kenmerken)
        # Drie groepen: twee teams en "de rest" (scheidsrechter, publiek). Welke groep de rest is,
        # bepalen we op kleur, niet op grootte: de scheidsrechter staat vaak langer in beeld dan
        # welke speler ook. Lukt dat niet overtuigend, dan twee groepen.
        self._kmeans = KMeans(n_clusters=2, n_init=10, random_state=self.seed).fit(x)
        self._cluster_team = {0: 0, 1: 1}
        if len(x) >= 9:
            drie = KMeans(n_clusters=3, n_init=10, random_state=self.seed).fit(x)
            rest = self._kies_rest(drie, kenmerken)
            if rest is not None:
                teams = [c for c in range(3) if c != rest]
                groottes = np.bincount(drie.labels_, minlength=3)
                teams.sort(key=lambda c: -groottes[c])
                self._kmeans = drie
                self._cluster_team = {teams[0]: 0, teams[1]: 1, rest: ONBEKEND}
            else:
                # Geen witte groep (geen scheidsrechter in beeld): drie groepen houden, maar de
                # kleinste hoort bij het team waar hij het dichtst bij ligt. Een losse derde
                # groep kostte anders zo'n 10% van de uitsnedes van een donker team.
                groottes = np.bincount(drie.labels_, minlength=3)
                groot, middel, klein = (int(c) for c in np.argsort(-groottes))
                c = drie.cluster_centers_
                dichtst = groot if np.linalg.norm(c[klein] - c[groot]) <= np.linalg.norm(c[klein] - c[middel]) else middel
                self._kmeans = drie
                self._cluster_team = {groot: 0, middel: 1, klein: 0 if dichtst == groot else 1}
        # De kleurloos-regel per uitsnede alleen als beide teams echt een kleur hebben (geen
        # team in wit of grijs speelt).
        team_kleur = [np.linalg.norm(np.median(kenmerken[np.isin(self._kmeans.labels_, [c for c, t in
                      self._cluster_team.items() if t == team]), :2], axis=0) - 128.0 / 255.0) for team in (0, 1)]
        self._kleurloos_regel = min(team_kleur) > 0.08
        afstand = self._kmeans.transform(x)
        clusters = [c for c, t in self._cluster_team.items() if t != ONBEKEND]
        bij_team = np.isin(afstand.argmin(axis=1), clusters)
        afstanden = afstand[:, clusters].min(axis=1)[bij_team]
        # Grens voor "hoort bij geen van beide teams": ruim boven de gewone spreiding.
        self._grens = float(np.percentile(afstanden, 90)) * self.uitschieter_factor
        # Teamkleur om te tekenen: de shirtkleur (a*/b*) van elk team met vaste helderheid, zodat
        # oranje oranje en rood-zwart rood wordt (de gemiddelde kleur van een uitsnede is bruin).
        self._kleuren = []
        for team in (0, 1):
            ab = np.median(kenmerken[np.isin(self._kmeans.labels_, [c for c, t in self._cluster_team.items()
                                                                       if t == team]), :2], axis=0)
            # Kleur versterken: een rood-zwart shirt heeft gemiddeld maar weinig kleur (zalm).
            ab = 128.0 / 255.0 + 1.8 * (ab - 128.0 / 255.0)
            lab = np.array([[[130, *np.clip(ab * 255.0, 0, 255)]]], dtype=np.uint8)
            self._kleuren.append(tuple(int(v) for v in cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0]))

    def _kies_rest(self, drie: KMeans, kenmerken: np.ndarray) -> int | None:
        """Welke van de drie groepen is geen team? De groep zonder shirtkleur (grijs/wit/zwart:
        scheidsrechter), als die duidelijk kleurlozer of witter is dan de andere twee.

        Gemeten op echte beelden: scheidsrechter a*/b* 14-15 Lab-eenheden van neutraal en 12-15%
        wit; rood-zwart 24-27 en hooguit 1% wit; oranje 48.
        None: geen duidelijke groep zonder kleur.
        """
        labels = drie.labels_
        groottes = np.bincount(labels, minlength=3)
        neutraal = 128.0 / 255.0
        kleur = np.array([np.linalg.norm(np.median(kenmerken[labels == c, :2], axis=0) - neutraal)
                          if groottes[c] else 1.0 for c in range(3)])
        wit = np.array([kenmerken[labels == c, WIT].mean() if groottes[c] else 0.0 for c in range(3)])
        kleurloos = int(kleur.argmin())
        andere = [c for c in range(3) if c != kleurloos]
        if kleur[kleurloos] < 0.65 * min(kleur[andere]) and kleur[kleurloos] < 0.075:
            return kleurloos
        witste = int(wit.argmax())
        andere = [c for c in range(3) if c != witste]
        if wit[witste] >= 0.1 and wit[witste] > 2 * max(wit[andere]) + 0.03:
            return witste
        return None

    def voorspel(self, uitsnedes: list[np.ndarray]) -> np.ndarray:
        if not self.is_getraind:
            raise RuntimeError("TeamIndeler is nog niet getraind")
        if not uitsnedes:
            return np.zeros(0, dtype=int)
        x = self._schaler.transform(np.stack([kleur_kenmerk(u) for u in uitsnedes]))
        afstanden = self._kmeans.transform(x)
        dichtstbij = afstanden.argmin(axis=1)
        teams = np.full(len(x), ONBEKEND, dtype=int)
        for cluster, team in self._cluster_team.items():
            teams[dichtstbij == cluster] = team
        teams[afstanden.min(axis=1) > self._grens] = ONBEKEND
        if self._kleurloos_regel:
            # Los van de groepen: een uitsnede met wit en bijna zonder kleur is geen speler van
            # een gekleurd team. K-means legde de grens soms dwars door de scheidsrechter heen.
            ruw = self._schaler.inverse_transform(x)
            kleur = np.linalg.norm(ruw[:, :2] - 128.0 / 255.0, axis=1)
            teams[(ruw[:, WIT] > 0.08) & (kleur < 0.07)] = ONBEKEND
        return teams

    def team_kleuren_bgr(self) -> list[tuple[int, int, int]]:
        """Benadering van de shirtkleur per team (voor tekenen)."""
        if not self.is_getraind:
            raise RuntimeError("TeamIndeler is nog niet getraind")
        return list(self._kleuren)


class TrackTeamStemmer:
    """Houdt per track bij welk team het vaakst is voorspeld.

    Het team van een track is de meerderheid van de laatste ``venster`` stemmen: verwisselt de
    tracker twee spelers van verschillende teams (gebeurt bij kluitjes en camerabewegingen), dan
    draait het team na een paar seconden mee. Met ``beeld`` erbij bewaren we ook alle stemmen,
    zodat het spelersgeheugen de track achteraf op de wissel kan knippen.
    """

    def __init__(self, min_stemmen: int = 3, venster: int = 20) -> None:
        self.min_stemmen = min_stemmen
        self.venster = venster
        self._stemmen: dict[int, Counter] = defaultdict(Counter)
        self._recent: dict[int, deque] = defaultdict(lambda: deque(maxlen=self.venster))
        self._geschiedenis: dict[int, list[tuple[int, int]]] = defaultdict(list)

    def stem(self, track_id: int, team: int, beeld: int | None = None) -> None:
        # ONBEKEND telt ook mee: wie meestal "geen team" is (scheidsrechter, publiek) blijft dat,
        # ook als hij een paar keer per ongeluk op een teamkleur lijkt.
        if track_id < 0:
            return
        self._stemmen[track_id][team] += 1
        self._recent[track_id].append(team)
        if beeld is not None:
            self._geschiedenis[track_id].append((beeld, team))

    def moet_stemmen(self, track_id: int, beeld_nr: int, zeker_na: int = 15, elk_zeker: int = 10) -> bool:
        """Kleur bepalen kost processortijd: is een track al zeker (15 stemmen, ruime meerderheid
        in het venster), dan nog maar elk 10e beeld, zodat een wissel van speler nog wel opvalt."""
        recent = self._recent.get(track_id)
        if not recent or sum(self._stemmen[track_id].values()) < zeker_na:
            return True
        if Counter(recent).most_common(1)[0][1] < 0.9 * len(recent):
            return True
        return beeld_nr % elk_zeker == track_id % elk_zeker

    def team(self, track_id: int) -> int:
        recent = self._recent.get(track_id)
        if not recent or len(recent) < self.min_stemmen:
            return ONBEKEND
        return Counter(recent).most_common(1)[0][0]

    def alle(self) -> dict[int, int]:
        """Team per track over de hele track (meerderheid van alle stemmen)."""
        return {tid: (c.most_common(1)[0][0] if sum(c.values()) >= self.min_stemmen else ONBEKEND)
                for tid, c in self._stemmen.items()}

    def geschiedenis(self) -> dict[int, list[tuple[int, int]]]:
        return dict(self._geschiedenis)


def team_knippen(stemmen: list[tuple[int, int]], venster: int = 9, min_lengte: int = 12,
                 min_beelden: int = 0, onbekend_factor: float = 2.0) -> list[int]:
    """Beeldnummers waar een track van team wisselt, uit de stemmen (beeld, team).

    Eerst gladstrijken (meerderheid over ``venster`` stemmen), dan stukken die te kort zijn bij de
    buren voegen; waar daarna het team wisselt, knippen we. Te kort is: minder dan ``min_lengte``
    stemmen, of korter dan ``min_beelden`` beelden. Een stuk "geen team" moet ``onbekend_factor``
    keer zo lang zijn: een speler die even grijs lijkt (schaduw, onscherp, half achter een ander)
    is meestal nog dezelfde speler. Dit knippen gaf in #17 bij een kwart van de tracks een nieuwe
    speler terwijl er niets wisselde. Werkt in één keer door de lijst.
    """
    stemmen = sorted(stemmen)
    if len(stemmen) < 2 * min_lengte:
        return []
    teams = [t for _, t in stemmen]
    half = venster // 2
    glad = []
    teller: Counter = Counter(teams[: half + 1])
    for i in range(len(teams)):
        glad.append(teller.most_common(1)[0][0])
        if i + half + 1 < len(teams):
            teller[teams[i + half + 1]] += 1
        if i - half >= 0:
            teller[teams[i - half]] -= 1
    # Reeksen (team, begin-index, lengte)
    reeksen: list[list[int]] = []
    for i, t in enumerate(glad):
        if reeksen and reeksen[-1][0] == t:
            reeksen[-1][2] += 1
        else:
            reeksen.append([t, i, 1])

    def lang_genoeg(r: list[int]) -> bool:
        factor = onbekend_factor if r[0] == ONBEKEND else 1.0
        duur = stemmen[r[1] + r[2] - 1][0] - stemmen[r[1]][0]
        return r[2] >= min_lengte * factor and duur >= min_beelden * factor

    lang = [r for r in reeksen if lang_genoeg(r)]
    knippen = []
    for vorige, volgende in zip(lang, lang[1:]):
        if vorige[0] != volgende[0]:
            k = volgende[1]
            knippen.append((stemmen[k - 1][0] + stemmen[k][0]) // 2 + 1)
    return knippen
