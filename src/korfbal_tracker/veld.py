"""Het korfbalveld: veldmodel, kalibratie en de camera volgen terwijl hij meedraait.

Hoe het werkt
-------------
1. **Camera volgen.** De camera staat op één plek en draait alleen (links/rechts, soms zoomen).
   Dan is de verschuiving tussen twee beelden precies een homografie (3x3-matrix), voor het hele
   beeld. We zoeken herkenningspunten (ORB) in de zaal, zonder spelers en zonder vaste
   tekst-overlays (scorebord), en rekenen elk beeld terug naar een vast *referentiebeeld*: het
   eerste beeld. Om weglopen (drift) te beperken vergelijken we niet beeld-na-beeld, maar met een
   handvol *sleutelbeelden*. Draait de camera terug naar een stuk dat hij al kende, dan pakt hij
   het oude sleutelbeeld weer, zodat links van het veld steeds op dezelfde plek uitkomt.
2. **Kalibreren.** Jij klikt in een paar beelden veldpunten aan (hoeken, middenlijn, voet van de
   korfpaal, strafworpstip). Elk punt rekenen we terug naar het referentiebeeld; met alle punten
   samen volgt één homografie referentiebeeld → veld (in meters).
3. Samen: elk beeld → veld. Voeten van een speler (onderkant midden van het kader) worden zo
   een plek op het veld; wie (bijna) steeds buiten de lijnen staat, is publiek, bank of coach.

Veldcoördinaten: x langs de lengte (0 = linker achterlijn, gezien vanaf de camera), y langs de
breedte (0 = de verre zijlijn, ``breedte`` = de zijlijn aan de kant van de camera). In meters.

Alleen OpenCV en NumPy: dit draait ook op de Pi.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

log = logging.getLogger("korfbal.veld")

KALIBRATIE = "kalibratie.json"
CAMERA = "camera_veld.csv"
CAMERA_INFO = "camera_veld.json"
POSITIES = "veldposities.csv"
VELD = "veld.json"
KLEINE_BREEDTE = 640


# ---------- veldmodel ------------------------------------------------------------------------

@dataclass
class VeldModel:
    """Een korfbalveld. Standaard 40 x 20 m (zaal en veld); de korf staat op 1/6 van de lengte."""

    lengte: float = 40.0
    breedte: float = 20.0

    @property
    def korf_x(self) -> float:
        return self.lengte / 6

    def korven(self) -> list[tuple[float, float]]:
        return [(self.korf_x, self.breedte / 2), (self.lengte - self.korf_x, self.breedte / 2)]

    def punten(self) -> dict[str, dict]:
        """Punten die je kunt aanklikken, met hun plek in meters en een omschrijving."""
        L, B, k, m = self.lengte, self.breedte, self.korf_x, self.breedte / 2
        p = {
            "hoek_lv": ((0, 0), "Hoek links, verre kant"),
            "hoek_rv": ((L, 0), "Hoek rechts, verre kant"),
            "hoek_ld": ((0, B), "Hoek links, dichtbij"),
            "hoek_rd": ((L, B), "Hoek rechts, dichtbij"),
            "midden_v": ((L / 2, 0), "Middenlijn, verre zijlijn"),
            "midden_d": ((L / 2, B), "Middenlijn, dichtbije zijlijn"),
            "paal_l": ((k, m), "Voet korfpaal links"),
            "paal_r": ((L - k, m), "Voet korfpaal rechts"),
            "stip_l": ((k + 2.5, m), "Strafworpstip links"),
            "stip_r": ((L - k - 2.5, m), "Strafworpstip rechts"),
            "cirkel_l": ((k + 5.0, m), "Cirkel links, punt richting midden"),
            "cirkel_r": ((L - k - 5.0, m), "Cirkel rechts, punt richting midden"),
            "cirkel_lv": ((k + 2.5, m - 2.5), "Cirkel links, verre kant"),
            "cirkel_ld": ((k + 2.5, m + 2.5), "Cirkel links, dichtbij"),
            "cirkel_rv": ((L - k - 2.5, m - 2.5), "Cirkel rechts, verre kant"),
            "cirkel_rd": ((L - k - 2.5, m + 2.5), "Cirkel rechts, dichtbij"),
        }
        return {naam: {"x": float(xy[0]), "y": float(xy[1]), "omschrijving": tekst} for naam, (xy, tekst) in p.items()}

    def lijnen(self, stappen: int = 48) -> list[list[list[float]]]:
        """Alle lijnen als lijsten punten in meters (cirkels als veelhoek), om te tekenen."""
        L, B = self.lengte, self.breedte
        uit = [[[0, 0], [L, 0], [L, B], [0, B], [0, 0]], [[L / 2, 0], [L / 2, B]]]
        hoeken = np.linspace(0, 2 * np.pi, stappen + 1)
        for kx, ky in self.korven():
            sx = kx + 2.5 if kx < L / 2 else kx - 2.5
            uit.append([[float(sx + 2.5 * np.cos(a)), float(ky + 2.5 * np.sin(a))] for a in hoeken])
            uit.append([[sx - 0.15, ky], [sx + 0.15, ky]])  # strafworpstip
        return uit

    def in_veld(self, x: float, y: float, marge: float = 1.0) -> bool:
        return -marge <= x <= self.lengte + marge and -marge <= y <= self.breedte + marge

    def afstand_korf(self, x: float, y: float) -> float:
        return float(min(np.hypot(x - kx, y - ky) for kx, ky in self.korven()))

    def als_dict(self) -> dict:
        return {"lengte": self.lengte, "breedte": self.breedte, "punten": self.punten(), "lijnen": self.lijnen(),
                "korven": self.korven()}


# ---------- homografie-hulpjes ---------------------------------------------------------------

def toepassen(h: np.ndarray, punten) -> np.ndarray:
    """Past homografie ``h`` toe op punten (Nx2)."""
    p = np.asarray(punten, dtype=np.float64).reshape(-1, 2)
    q = np.hstack([p, np.ones((len(p), 1))]) @ np.asarray(h, dtype=np.float64).T
    w = q[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return q[:, :2] / w


def normaliseer(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=np.float64)
    return h / h[2, 2] if abs(h[2, 2]) > 1e-12 else h


def homografie_uit_punten(beeld, veld) -> tuple[np.ndarray, list[float]]:
    """Homografie beeld → veld uit minstens 4 puntparen, plus de fout per punt in meters."""
    beeld = np.asarray(beeld, dtype=np.float64).reshape(-1, 2)
    veld = np.asarray(veld, dtype=np.float64).reshape(-1, 2)
    if len(beeld) < 4:
        raise ValueError("Klik minstens 4 veldpunten aan")
    # Vier punten op één lijn geven geen veld: controleer dat ze een oppervlak omspannen.
    if _oppervlak(veld) < 1.0:
        raise ValueError("De gekozen veldpunten liggen (bijna) op één lijn; kies punten verspreid over het veld")
    h, _ = cv2.findHomography(beeld, veld, 0)
    if h is None:
        raise ValueError("Met deze punten lukt het niet; controleer of elk punt op de goede plek staat")
    h = normaliseer(h)
    fouten = np.linalg.norm(toepassen(h, beeld) - veld, axis=1)
    return h, [round(float(f), 2) for f in fouten]


def _oppervlak(p: np.ndarray) -> float:
    if len(p) < 3:
        return 0.0
    hull = cv2.convexHull(p.astype(np.float32))
    return float(cv2.contourArea(hull))


def _schaal(f: float) -> np.ndarray:
    return np.diag([f, f, 1.0])


def _redelijk(h: np.ndarray, breedte: int) -> bool:
    """Een camera die draait geeft geen gekke sprongen: vang foute matches af."""
    if h is None or not np.all(np.isfinite(h)):
        return False
    h = normaliseer(h)
    det = np.linalg.det(h[:2, :2])
    if not 0.6 < det < 1.7:
        return False
    if abs(h[2, 0]) * breedte > 0.5 or abs(h[2, 1]) * breedte > 0.5:
        return False
    return True


# ---------- camera volgen --------------------------------------------------------------------

@dataclass
class _Sleutel:
    punten: np.ndarray
    kenmerken: np.ndarray
    rot: np.ndarray
    """Draaiing van dit sleutelbeeld t.o.v. het referentiebeeld van zijn camera (3x3)."""
    zoom: float
    segment: int
    midden: np.ndarray
    """Kijkrichting (3D, geschaald met het brandpunt), om sleutels in de buurt te vinden."""


@dataclass
class CameraStap:
    h: np.ndarray
    """Dit beeld → referentiebeeld van zijn camera (in de pixels van de kleine beelden)."""
    zeker: bool
    inliers: int = 0
    segment: int = 0
    """Welke camera (bij uitzendingen met meerdere camera's en beeldwissels); 0 bij één camera."""
    rot: np.ndarray | None = None
    zoom: float = 1.0


def _rodrigues(r: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(r, dtype=np.float64).reshape(3, 1))[0]


@dataclass
class CameraVolger:
    """Volgt een meedraaiende camera met ORB-herkenningspunten en sleutelbeelden.

    De camera mag alleen draaien en zoomen (hij staat op een statief), dus elke stand is een
    draaiing ``R`` plus zoom ``z``: beeld → referentie = K·R·K(z)⁻¹. Door dat model af te dwingen
    in plaats van een vrije homografie kan het niet "uitrekken" als kleine fouten zich opstapelen.

    ``stap(grijs, masker)`` geeft per beeld de homografie naar het referentiebeeld.
    ``masker``: 255 waar herkenningspunten mogen (dus niet op spelers en vaste tekst).
    Bij een harde beeldwissel naar een andere camera (uitzendingen) begint een nieuw *segment*;
    komt de eerste camera terug, dan herkent hij die aan zijn oude sleutelbeelden.
    """

    breedte: int
    hoogte: int
    brandpunt: float | None = None
    """Brandpuntsafstand in pixels (kleine beelden); None = schatten uit de eerste camerazwaaien."""
    kenmerken: int = 1500
    min_inliers: int = 30
    max_sleutels: int = 1500
    _orb: cv2.ORB = field(init=False, repr=False)
    _bf: cv2.BFMatcher = field(init=False, repr=False)
    sleutels: list[_Sleutel] = field(default_factory=list, init=False)
    segmenten: int = field(default=0, init=False)
    _huidig: int = field(default=-1, init=False)
    _laatste: tuple = field(default=None, init=False)
    _mislukt: int = field(default=0, init=False)
    _vorig_duimpje: np.ndarray | None = field(default=None, init=False)
    _paren: list = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._orb = cv2.ORB_create(nfeatures=self.kenmerken, scaleFactor=1.2, nlevels=8, fastThreshold=12)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self._f = float(self.brandpunt or self.breedte * 1.1)
        self._cx, self._cy = self.breedte / 2, self.hoogte / 2

    # -- cameramodel --

    def _K(self, z: float = 1.0) -> np.ndarray:
        return np.array([[self._f * z, 0, self._cx], [0, self._f * z, self._cy], [0, 0, 1.0]])

    def _h(self, rot: np.ndarray, z: float, z_doel: float = 1.0) -> np.ndarray:
        """Homografie van een beeld met draaiing rot en zoom z naar een beeld met zoom z_doel en geen draaiing."""
        return normaliseer(self._K(z_doel) @ rot @ np.linalg.inv(self._K(z)))

    def _pas_model(self, a: np.ndarray, b: np.ndarray, z_sleutel: float, h0: np.ndarray) -> tuple[np.ndarray, float]:
        """Zoekt draaiing+zoom die punten a (dit beeld) zo goed mogelijk op b (sleutelbeeld) legt."""
        # Beginwaarde: de dichtstbijzijnde draaiing bij de vrije homografie, zoom gelijk aan de sleutel.
        m = np.linalg.inv(self._K(z_sleutel)) @ h0 @ self._K(z_sleutel)
        u, _, vt = np.linalg.svd(m)
        rot = u @ vt
        if np.linalg.det(rot) < 0:
            rot = -rot
        z0 = z_sleutel
        params = np.concatenate([cv2.Rodrigues(rot)[0].ravel(), [np.log(z0)]])

        def rest(p):
            h = self._h(_rodrigues(p[:3]), float(np.exp(p[3])), z_sleutel)
            return (toepassen(h, a) - b).ravel()

        # Een paar stappen Gauss-Newton (Levenberg-Marquardt light) met een numerieke afgeleide.
        lam = 1e-3
        r = rest(params)
        for _ in range(8):
            j = np.empty((len(r), 4))
            for k in range(4):
                d = np.zeros(4)
                d[k] = 1e-6
                j[:, k] = (rest(params + d) - r) / 1e-6
            jtj = j.T @ j
            stap = -np.linalg.solve(jtj + lam * np.diag(np.diag(jtj) + 1e-9), j.T @ r)
            nieuw = params + stap
            r2 = rest(nieuw)
            if r2 @ r2 < r @ r:
                params, r, lam = nieuw, r2, lam * 0.3
                if np.abs(stap).max() < 1e-7:
                    break
            else:
                lam *= 10
        return _rodrigues(params[:3]), float(np.exp(params[3]))

    def _bewaar_paar(self, h: np.ndarray, a: np.ndarray, b: np.ndarray) -> None:
        """Bewaart punten van een flinke camerazwaai: daaruit volgt later het brandpunt."""
        if self.brandpunt is not None or len(self._paren) >= 40:
            return
        # Alleen bij een flinke zwaai zegt het iets (bij kleine draaiingen past elk brandpunt).
        if abs(h[0, 2] / h[2, 2]) < 0.12 * self.breedte or len(a) < 40:
            return
        kies = np.linspace(0, len(a) - 1, min(len(a), 150)).astype(int)
        self._paren.append((a[kies], b[kies], h))

    def schat_brandpunt(self) -> float | None:
        """Het brandpunt waarbij alle bewaarde zwaaien het best als zuivere draaiing passen."""
        if len(self._paren) < 6:
            return None
        oud = self._f

        def kosten(log_f: float) -> float:
            self._f = float(np.exp(log_f))
            totaal = 0.0
            for a, b, h in self._paren:
                rot, z = self._pas_model(a, b, 1.0, h)
                r = toepassen(self._h(rot, z, 1.0), a) - b
                totaal += float(np.mean(np.minimum(np.sum(r * r, axis=1), 16.0)))
            return totaal

        # Gulden-snede-zoeken tussen een groothoek- en een telelens.
        lo, hi = np.log(0.4 * self.breedte), np.log(5.0 * self.breedte)
        g = (np.sqrt(5) - 1) / 2
        c, d = hi - g * (hi - lo), lo + g * (hi - lo)
        fc, fd = kosten(c), kosten(d)
        for _ in range(22):
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - g * (hi - lo)
                fc = kosten(c)
            else:
                lo, c, fc = c, d, fd
                d = lo + g * (hi - lo)
                fd = kosten(d)
        self._f = oud
        return float(np.exp((lo + hi) / 2))

    # -- matchen --

    def _match(self, pa: np.ndarray, da: np.ndarray, sl: _Sleutel) -> tuple[np.ndarray | None, float, int]:
        """Geeft (draaiing dit beeld → sleutel, zoom van dit beeld, aantal inliers)."""
        if da is None or sl.kenmerken is None or len(da) < 8 or len(sl.kenmerken) < 8:
            return None, 1.0, 0
        paren = self._bf.knnMatch(da, sl.kenmerken, k=2)
        goed = [m[0] for m in paren if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
        if len(goed) < max(self.min_inliers, 8):
            return None, 1.0, 0
        a = pa[[m.queryIdx for m in goed]].astype(np.float64)
        b = sl.punten[[m.trainIdx for m in goed]].astype(np.float64)
        h, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0, maxIters=2000, confidence=0.995)
        if h is None or inl is None:
            return None, 1.0, 0
        keep = inl.ravel().astype(bool)
        n = int(keep.sum())
        if n < self.min_inliers or not _redelijk(h, self.breedte):
            return None, 1.0, n
        self._bewaar_paar(h, a[keep], b[keep])
        rot, z = self._pas_model(a[keep], b[keep], sl.zoom, h)
        fout = np.linalg.norm(toepassen(self._h(rot, z, sl.zoom), a[keep]) - b[keep], axis=1)
        n = int((fout < 4.0).sum())
        if n < self.min_inliers:
            return None, 1.0, n
        return rot, z, n

    def _nieuwe_sleutel(self, punten, kenmerken, rot, zoom, segment, midden) -> None:
        if len(self.sleutels) >= self.max_sleutels:
            weg = 0 if self._huidig != 0 else 1
            del self.sleutels[weg]
            if self._huidig > weg:
                self._huidig -= 1
        self.sleutels.append(_Sleutel(punten, kenmerken, rot, zoom, segment, midden))
        self._huidig = len(self.sleutels) - 1

    def _buren(self, midden: np.ndarray, segment: int, behalve: int, n: int = 3) -> list[int]:
        afstanden = [(float(np.linalg.norm(s.midden - midden)), i) for i, s in enumerate(self.sleutels)
                     if i != behalve and s.segment == segment]
        return [i for _, i in sorted(afstanden)[:n]]

    def _steekproef(self, n: int = 40) -> list[int]:
        """Sleutelbeelden uit alle segmenten, om na een beeldwissel de camera te herkennen."""
        per_seg: dict[int, list[int]] = defaultdict(list)
        for i, s in enumerate(self.sleutels):
            per_seg[s.segment].append(i)
        uit = []
        per = max(n // max(len(per_seg), 1), 2)
        for ids in per_seg.values():
            uit += ids[:: max(len(ids) // per, 1)][:per]
        return uit

    def _resultaat(self, rot, z, segment, n, zeker=True) -> CameraStap:
        self._laatste = (rot, z, segment)
        return CameraStap(self._h(rot, z), zeker, n, segment, rot, z)

    def _richting(self, rot: np.ndarray) -> np.ndarray:
        """Kijkrichting als punt (in pixels, ongeveer): om sleutels in de buurt te vinden."""
        return rot[:, 2] * self._f

    def stap(self, grijs: np.ndarray, masker: np.ndarray | None = None) -> CameraStap:
        duimpje = cv2.resize(grijs, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
        wissel = self._vorig_duimpje is not None and float(np.abs(duimpje - self._vorig_duimpje).mean()) > 22
        self._vorig_duimpje = duimpje
        kp, desc = self._orb.detectAndCompute(grijs, masker)
        punten = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)

        if not self.sleutels:
            self._nieuwe_sleutel(punten, desc, np.eye(3), 1.0, 0, self._richting(np.eye(3)))
            self.segmenten = 1
            return self._resultaat(np.eye(3), 1.0, 0, len(punten))

        sl = self.sleutels[self._huidig]
        rot, z, n = (None, 1.0, 0) if wissel else self._match(punten, desc, sl)
        if rot is not None:
            gekozen = self._huidig
        else:
            # Huidige sleutel kwijt: eerst sleutels van dezelfde camera rond de laatste stand,
            # bij een beeldwissel een steekproef uit alle camera's.
            l_rot, l_z, l_seg = self._laatste
            verwacht = self._richting(l_rot)
            kandidaten = self._buren(verwacht, l_seg, self._huidig) if not wissel else []
            kandidaten += [i for i in self._steekproef() if i not in kandidaten and i != self._huidig] \
                if wissel or self._mislukt >= 2 else []
            gekozen = None
            for i in kandidaten:
                rot, z, n = self._match(punten, desc, self.sleutels[i])
                if rot is not None:
                    gekozen = i
                    break
            if gekozen is None:
                self._mislukt += 1
                if (wissel or self._mislukt >= 5) and len(punten) >= 4 * self.min_inliers:
                    if wissel:
                        # Andere camera die we nog niet kennen: nieuw segment met eigen referentie.
                        seg = self.segmenten
                        self.segmenten += 1
                        self._nieuwe_sleutel(punten, desc, np.eye(3), 1.0, seg, self._richting(np.eye(3)))
                        self._mislukt = 0
                        return self._resultaat(np.eye(3), 1.0, seg, len(punten))
                    # Lang kwijt (snelle zwaai, iemand vlak voor de lens): verder vanaf de laatst
                    # bekende stand. Dat kan wat weglopen geven, maar beter dan vastlopen.
                    self._nieuwe_sleutel(punten, desc, l_rot, l_z, l_seg, verwacht)
                    self._mislukt = 0
                return CameraStap(self._h(l_rot, l_z), False, n, l_seg, l_rot, l_z)
            self._huidig = gekozen
        self._mislukt = 0
        sl = self.sleutels[gekozen]
        rot_ref = sl.rot @ rot
        midden = self._richting(rot_ref)

        # Ver van de sleutel af (camera gedraaid): een bestaande sleutel dichterbij, of een nieuwe.
        afstand = float(np.linalg.norm(sl.midden - midden))
        if afstand > 0.25 * self.breedte or n < 2 * self.min_inliers:
            beste = None
            for i in self._buren(midden, sl.segment, gekozen):
                if np.linalg.norm(self.sleutels[i].midden - midden) >= afstand:
                    continue
                r2, z2, n2 = self._match(punten, desc, self.sleutels[i])
                if r2 is not None and n2 > n and (beste is None or n2 > beste[0]):
                    beste = (n2, i, r2, z2)
            if beste is not None:
                n, self._huidig = beste[0], beste[1]
                rot_ref, z = self.sleutels[beste[1]].rot @ beste[2], beste[3]
            elif len(punten) >= 3 * self.min_inliers:
                self._nieuwe_sleutel(punten, desc, rot_ref, z, sl.segment, midden)
        return self._resultaat(rot_ref, z, sl.segment, n)


def statisch_masker(grijze_beelden: list[np.ndarray], drempel: float = 3.0, max_aandeel: float = 0.3) -> np.ndarray | None:
    """Vindt vaste overlays (scorebord, tekst) die niet meebewegen met de camera.

    Geeft een masker (255 = bruikbaar) of None als er niets vasts is, of als bijna alles stil
    staat (dan beweegt de camera niet en zegt dit niets).
    """
    if len(grijze_beelden) < 8:
        return None
    stapel = np.stack([b.astype(np.float32) for b in grijze_beelden])
    spreiding = stapel.std(axis=0)
    vast = (spreiding < drempel).astype(np.uint8)
    # Alleen vaste stukken met tekst/randen: een effen vlak dat toevallig gelijk blijft maakt niet uit.
    randen = cv2.Canny(stapel.mean(axis=0).astype(np.uint8), 50, 150) > 0
    vast = cv2.dilate(vast * randen.astype(np.uint8), np.ones((3, 3), np.uint8))
    vast = cv2.morphologyEx(vast, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    vast = cv2.dilate(vast, np.ones((9, 9), np.uint8))
    if vast.mean() > max_aandeel or vast.sum() == 0:
        return None
    return np.where(vast > 0, 0, 255).astype(np.uint8)


# ---------- beelden lezen --------------------------------------------------------------------

def _bron_info(video: Path) -> tuple[float, int, int, int]:
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Kan de video niet openen: {Path(video).name}")
        return (cap.get(cv2.CAP_PROP_FPS) or 25.0, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    finally:
        cap.release()


def lees_beelden(video: Path, nummers: list[int], breedte: int, hoogte: int) -> Iterator[tuple[int, np.ndarray]]:
    """Geeft (beeldnummer, klein grijs beeld) voor de gevraagde beeldnummers (oplopend).

    Met FFmpeg (meerdere kernen, sneller op de Pi) als dat er is; anders OpenCV.
    """
    nummers = sorted(set(nummers))
    if not nummers:
        return
    if shutil.which("ffmpeg"):
        yield from _lees_ffmpeg(video, nummers, breedte, hoogte)
    else:
        yield from _lees_opencv(video, nummers, breedte, hoogte)


def _lees_ffmpeg(video: Path, nummers: list[int], breedte: int, hoogte: int):
    eerste, laatste = nummers[0], nummers[-1]
    stappen = {b - a for a, b in zip(nummers, nummers[1:])}
    if len(stappen) <= 1:
        k = stappen.pop() if stappen else 1
        kies = f"between(n\\,{eerste}\\,{laatste})*not(mod(n-{eerste}\\,{k}))"
    else:
        kies = f"between(n\\,{eerste}\\,{laatste})"  # onregelmatig: alles doorgeven, hieronder filteren
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-an",
         "-vf", f"select='{kies}',scale={breedte}:{hoogte}:flags=area,format=gray",
         "-fps_mode", "passthrough", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    grootte = breedte * hoogte
    try:
        if len(stappen) <= 1:
            for nr in nummers:
                data = proc.stdout.read(grootte)
                if len(data) < grootte:
                    break
                yield nr, np.frombuffer(data, np.uint8).reshape(hoogte, breedte)
        else:
            gewenst = set(nummers)
            for nr in range(eerste, laatste + 1):
                data = proc.stdout.read(grootte)
                if len(data) < grootte:
                    break
                if nr in gewenst:
                    yield nr, np.frombuffer(data, np.uint8).reshape(hoogte, breedte)
    finally:
        proc.kill()
        proc.wait()


def _lees_opencv(video: Path, nummers: list[int], breedte: int, hoogte: int):
    cap = cv2.VideoCapture(str(video))
    try:
        pos = nummers[0]
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        for nr in nummers:
            while pos < nr:
                if not cap.grab():
                    return
                pos += 1
            ok, frame = cap.read()
            pos += 1
            if not ok:
                return
            klein = cv2.resize(frame, (breedte, hoogte), interpolation=cv2.INTER_AREA)
            yield nr, cv2.cvtColor(klein, cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()


def lees_beeld(video: Path, nr: int) -> np.ndarray | None:
    """Eén beeld in volle grootte (BGR), voor het kalibreren."""
    cap = cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(nr))
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


# ---------- analyse-bestanden ----------------------------------------------------------------

def geanalyseerde_beelden(map_: Path) -> list[int]:
    """Beeldnummers die de analyse heeft bekeken (balbezit.csv heeft er één regel per beeld)."""
    with open(Path(map_) / "balbezit.csv", newline="", encoding="utf-8") as f:
        return sorted({int(r["beeld"]) for r in csv.DictReader(f)})


def _kaders_per_beeld(map_: Path) -> dict[int, list[tuple[float, float, float, float]]]:
    uit: dict[int, list] = defaultdict(list)
    pad = Path(map_) / "detecties.csv"
    if pad.exists():
        with open(pad, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                uit[int(r["beeld"])].append(tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")))
    return uit


def _schat_brandpunt(video: Path, nummers: list[int], kb: int, kh: int, vast) -> float | None:
    """Brandpuntsafstand (kleine pixels) uit het begin van de video, waar de camera al draait."""
    volger = CameraVolger(kb, kh)
    for _, grijs in lees_beelden(video, nummers, kb, kh):
        volger.stap(grijs, vast)
        if len(volger._paren) >= 40:
            break
    return volger.schat_brandpunt()


def volg_camera(video: Path, map_: Path, per_seconde: float = 10.0,
                voortgang: Callable[[float], None] = lambda f: None,
                stop: Callable[[], bool] = lambda: False) -> dict:
    """Schat per geanalyseerd beeld de camerastand en schrijft camera_veld.csv.

    Elke regel: beeldnummer, de draaiing van de camera (rotatievector t.o.v. het referentiebeeld
    van zijn segment), de zoom, of het zeker is en het segment (camera). Het brandpunt staat in
    camera_veld.json. Beelden tussen twee metingen worden later geïnterpoleerd.
    """
    map_ = Path(map_)
    fps, w, h, _ = _bron_info(video)
    beelden = geanalyseerde_beelden(map_)
    if not beelden:
        raise ValueError("Geen geanalyseerde beelden")
    stap = min((b - a for a, b in zip(beelden, beelden[1:]) if b > a), default=1)
    elk = max(int(round(fps / stap / max(per_seconde, 0.1))), 1)
    te_doen = beelden[::elk]
    if te_doen[-1] != beelden[-1]:
        te_doen.append(beelden[-1])

    factor = min(1.0, KLEINE_BREEDTE / w)
    kb, kh = max(int(w * factor) // 2 * 2, 2), max(int(h * factor) // 2 * 2, 2)
    kaders = _kaders_per_beeld(map_)

    # Vaste overlays (scorebord) vinden in een steekproef verspread over het fragment.
    steekproef_nrs = te_doen[:: max(len(te_doen) // 40, 1)][:40]
    vast = statisch_masker([b for _, b in lees_beelden(video, steekproef_nrs, kb, kh)])
    if vast is not None:
        log.info("Vaste overlay gevonden (%.1f%% van het beeld), die telt niet mee", 100 * (vast == 0).mean())

    cv2.setRNGSeed(0)  # zelfde video = zelfde uitkomst
    brandpunt = _schat_brandpunt(video, te_doen[:4800:2], kb, kh, vast)
    volger = CameraVolger(kb, kh, brandpunt=brandpunt)
    tijdelijk = map_ / (CAMERA + ".tmp")
    zeker = 0
    gedaan = 0
    with open(tijdelijk, "w", newline="", encoding="utf-8") as f:
        schrijver = csv.writer(f)
        schrijver.writerow(["beeld", "rx", "ry", "rz", "zoom", "zeker", "inliers", "segment"])
        for nr, grijs in lees_beelden(video, te_doen, kb, kh):
            if stop():
                f.close()
                tijdelijk.unlink(missing_ok=True)
                raise RuntimeError("gestopt")
            masker = vast.copy() if vast is not None else np.full((kh, kb), 255, np.uint8)
            for x1, y1, x2, y2 in kaders.get(nr, ()):
                cv2.rectangle(masker, (int(x1 * factor) - 4, int(y1 * factor) - 4),
                              (int(x2 * factor) + 4, int(y2 * factor) + 4), 0, -1)
            st = volger.stap(grijs, masker)
            rv = cv2.Rodrigues(st.rot)[0].ravel()
            schrijver.writerow([nr, *(f"{v:.7g}" for v in rv), f"{st.zoom:.6g}", int(st.zeker), st.inliers,
                                st.segment])
            zeker += st.zeker
            gedaan += 1
            if gedaan % 25 == 0:
                voortgang(gedaan / len(te_doen))
    tijdelijk.replace(map_ / CAMERA)
    uit = {"gemeten": gedaan, "zeker_procent": round(100 * zeker / max(gedaan, 1), 1),
           "sleutelbeelden": len(volger.sleutels), "elk": elk, "camera_s": volger.segmenten,
           "brandpunt": round(volger._f / factor, 2), "brandpunt_geschat": brandpunt is not None,
           "breedte": w, "hoogte": h, "vaste_overlay": vast is not None}
    (map_ / CAMERA_INFO).write_text(json.dumps(uit), encoding="utf-8")
    return uit


class CameraPad:
    """camera_veld.csv inlezen. ``straal(nr)`` geeft de 3x3-matrix die een pixel van beeld ``nr``
    (bronvideo) omzet in een kijkrichting in het assenstelsel van de referentiecamera van zijn
    segment. Tussen twee metingen wordt de draaiing geïnterpoleerd."""

    def __init__(self, map_: Path) -> None:
        map_ = Path(map_)
        info = json.loads((map_ / CAMERA_INFO).read_text(encoding="utf-8"))
        self.f = float(info["brandpunt"])
        self.cx, self.cy = info["breedte"] / 2, info["hoogte"] / 2
        nrs, rots, zooms, zeker, seg = [], [], [], [], []
        with open(map_ / CAMERA, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                nrs.append(int(r["beeld"]))
                rots.append(_rodrigues([float(r["rx"]), float(r["ry"]), float(r["rz"])]))
                zooms.append(float(r["zoom"]))
                zeker.append(r.get("zeker", "1") == "1")
                seg.append(int(r.get("segment") or 0))
        if not nrs:
            raise ValueError("camera_veld.csv is leeg")
        self.nrs = np.array(nrs)
        self.rots = np.stack(rots)
        self.zooms = np.array(zooms)
        self.zeker = np.array(zeker)
        self.segmenten = np.array(seg)

    def _k_inv(self, z: float) -> np.ndarray:
        fz = self.f * z
        return np.array([[1 / fz, 0, -self.cx / fz], [0, 1 / fz, -self.cy / fz], [0, 0, 1.0]])

    def _index(self, nr: int) -> int:
        return int(np.clip(np.searchsorted(self.nrs, nr), 0, len(self.nrs) - 1))

    def stand(self, nr: int) -> tuple[np.ndarray, float, int]:
        """(draaiing, zoom, segment) bij beeld ``nr``."""
        i = int(np.searchsorted(self.nrs, nr))
        if i <= 0:
            return self.rots[0], self.zooms[0], int(self.segmenten[0])
        if i >= len(self.nrs):
            return self.rots[-1], self.zooms[-1], int(self.segmenten[-1])
        a, b = self.nrs[i - 1], self.nrs[i]
        if b == nr:
            return self.rots[i], self.zooms[i], int(self.segmenten[i])
        t = (nr - a) / (b - a)
        if self.segmenten[i - 1] != self.segmenten[i]:
            j = i - 1 if t < 0.5 else i
            return self.rots[j], self.zooms[j], int(self.segmenten[j])
        r0, r1 = self.rots[i - 1], self.rots[i]
        delta = cv2.Rodrigues(r0.T @ r1)[0].ravel()
        rot = r0 @ _rodrigues(t * delta)
        return rot, float((1 - t) * self.zooms[i - 1] + t * self.zooms[i]), int(self.segmenten[i])

    def straal(self, nr: int) -> tuple[np.ndarray, int]:
        rot, z, seg = self.stand(nr)
        return rot @ self._k_inv(z), seg

    def segment(self, nr: int) -> int:
        return self.stand(nr)[2]

    def is_zeker(self, nr: int) -> bool:
        return bool(self.zeker[self._index(nr)])


def homografie_dlt(bron, doel) -> np.ndarray:
    """Homografie uit homogene bronpunten (Nx3, bv. kijkrichtingen) naar 2D-doelpunten (Nx2)."""
    bron = np.asarray(bron, dtype=np.float64).reshape(-1, 3)
    doel = np.asarray(doel, dtype=np.float64).reshape(-1, 2)
    bron = bron / np.linalg.norm(bron, axis=1, keepdims=True)
    # Doelpunten normaliseren (Hartley) voor een stabiele oplossing.
    m = doel.mean(axis=0)
    sc = np.sqrt(2) / max(np.mean(np.linalg.norm(doel - m, axis=1)), 1e-9)
    t = np.array([[sc, 0, -sc * m[0]], [0, sc, -sc * m[1]], [0, 0, 1]])
    d = (np.hstack([doel, np.ones((len(doel), 1))]) @ t.T)[:, :2]
    rijen = []
    for (x, y, w), (u, v) in zip(bron, d):
        rijen.append([0, 0, 0, -x, -y, -w, v * x, v * y, v * w])
        rijen.append([x, y, w, 0, 0, 0, -u * x, -u * y, -u * w])
    _, _, vt = np.linalg.svd(np.array(rijen))
    h = np.linalg.inv(t) @ vt[-1].reshape(3, 3)
    return h / np.linalg.norm(h)


def naar_beeld(h_beeld_veld: np.ndarray, middenpunt) -> np.ndarray:
    """Omgekeerde van beeld → veld, met het teken zo dat punten vóór de camera w > 0 hebben.

    ``middenpunt``: een pixel die zeker in beeld is (het midden). Zo kun je bij het tekenen
    punten achter de camera (w <= 0) overslaan.
    """
    g = np.linalg.inv(h_beeld_veld)
    v = h_beeld_veld @ np.array([middenpunt[0], middenpunt[1], 1.0])
    if abs(v[2]) > 1e-12:
        v = v / v[2]
    if (g @ v)[2] < 0:
        g = -g
    return g / np.abs(g).max()


# ---------- kalibratie -----------------------------------------------------------------------

def lees_kalibratie(map_: Path) -> dict | None:
    try:
        return json.loads((Path(map_) / KALIBRATIE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def schrijf_kalibratie(map_: Path, k: dict) -> None:
    pad = Path(map_) / KALIBRATIE
    tijdelijk = pad.with_suffix(".tmp")
    tijdelijk.write_text(json.dumps(k, indent=1), encoding="utf-8")
    tijdelijk.replace(pad)


def model_uit(k: dict | None) -> VeldModel:
    k = k or {}
    return VeldModel(float(k.get("lengte") or 40.0), float(k.get("breedte") or 20.0))


def _veldpunt(model: VeldModel, p: dict) -> tuple[float, float]:
    if p.get("naam") in model.punten():
        q = model.punten()[p["naam"]]
        return q["x"], q["y"]
    return float(p["veld_x"]), float(p["veld_y"])


def voorbeeld_per_beeld(k: dict) -> dict[int, dict]:
    """Per beeld met minstens 4 punten: de homografie uit alleen die punten (direct te zien)."""
    model = model_uit(k)
    per_beeld: dict[int, list] = defaultdict(list)
    for p in k.get("punten", []):
        per_beeld[int(p["beeld"])].append(p)
    uit = {}
    for nr, punten in per_beeld.items():
        if len(punten) < 4:
            continue
        try:
            h, fouten = homografie_uit_punten([[p["x"], p["y"]] for p in punten], [_veldpunt(model, p) for p in punten])
            uit[nr] = {"h": h.ravel().tolist(), "fouten": fouten}
        except ValueError as e:
            uit[nr] = {"fout": str(e)}
    return uit


def bereken_veld(map_: Path) -> dict:
    """Combineert kalibratie en camerastand: per camera (segment) een homografie kijkrichting → veld.

    Elk aangeklikt punt wordt een kijkrichting in de referentiecamera; met alle punten van één
    camera samen (uit verschillende beelden) volgt één homografie. Geeft ook de fout per punt.
    """
    map_ = Path(map_)
    k = lees_kalibratie(map_)
    if not k or len(k.get("punten", [])) < 4:
        raise ValueError("Klik eerst minstens 4 veldpunten aan")
    model = model_uit(k)
    pad = CameraPad(map_)
    per_seg: dict[int, list] = defaultdict(list)
    for i, p in enumerate(k["punten"]):
        a, seg = pad.straal(int(p["beeld"]))
        per_seg[seg].append((i, a @ np.array([p["x"], p["y"], 1.0]), _veldpunt(model, p)))
    homografieen, fouten = {}, [None] * len(k["punten"])
    for seg, punten in per_seg.items():
        if len(punten) < 4:
            continue
        veld = np.array([q[2] for q in punten])
        if _oppervlak(veld) < 1.0:
            continue
        h = homografie_dlt([q[1] for q in punten], veld)
        uit = np.array([q[1] for q in punten]) @ h.T
        for (i, _, v), u in zip(punten, uit):
            fouten[i] = round(float(np.linalg.norm(u[:2] / u[2] - v)), 2)
        homografieen[seg] = h
    if not homografieen:
        raise ValueError("Klik minstens 4 veldpunten aan die niet op één lijn liggen")
    return {"homografieen": homografieen, "fouten": fouten, "model": model, "pad": pad,
            "marge": float(k.get("marge", 1.0))}


def beeld_naar_veld(v: dict, nr: int) -> np.ndarray | None:
    """Homografie pixel (bronvideo) → veld voor beeld ``nr``, of None als die camera niet gekalibreerd is."""
    a, seg = v["pad"].straal(nr)
    h = v["homografieen"].get(seg)
    return None if h is None else h @ a


def schrijf_posities(map_: Path, voortgang: Callable[[float], None] = lambda f: None) -> dict:
    """Zet elke speler uit detecties.csv op het veld; schrijft veldposities.csv en veld.json.

    Een track of speler die minder dan de helft van de tijd binnen het veld (plus ``marge``)
    staat, is publiek, bank of coach: die komt in ``buiten_tracks`` / ``buiten_spelers``.
    Beelden van een camera zonder kalibratie tellen niet mee.
    """
    map_ = Path(map_)
    v = bereken_veld(map_)
    model: VeldModel = v["model"]
    pad: CameraPad = v["pad"]
    marge = v["marge"]
    eerste, bereik = int(pad.nrs[0]), max(int(pad.nrs[-1] - pad.nrs[0]), 1)

    tellen = {"tracks": defaultdict(lambda: [0, 0]), "spelers": defaultdict(lambda: [0, 0])}
    zonder = 0
    with open(map_ / "detecties.csv", newline="", encoding="utf-8") as f, \
            open(map_ / (POSITIES + ".tmp"), "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(["beeld", "track_id", "speler", "team", "rugnummer", "veld_x", "veld_y", "in_veld",
                    "afstand_korf"])
        huidig, h = None, None
        for i, r in enumerate(csv.DictReader(f)):
            if r["soort"] != "speler":
                continue
            nr = int(r["beeld"])
            if nr != huidig:
                huidig, h = nr, beeld_naar_veld(v, nr)
            if h is None:
                zonder += 1
                continue
            voet = [(float(r["x1"]) + float(r["x2"])) / 2, float(r["y2"])]
            x, y = toepassen(h, [voet])[0]
            binnen = model.in_veld(x, y, marge)
            w.writerow([nr, r["track_id"], r.get("speler", ""), r["team"], r.get("rugnummer", ""),
                        f"{x:.2f}", f"{y:.2f}", int(binnen), f"{model.afstand_korf(x, y):.2f}"])
            for soort, sleutel in (("tracks", r["track_id"]), ("spelers", r.get("speler", ""))):
                if sleutel:
                    tellen[soort][sleutel][0] += binnen
                    tellen[soort][sleutel][1] += 1
            if i % 20000 == 0:
                voortgang(float(np.clip((nr - eerste) / bereik, 0, 1)))
    (map_ / (POSITIES + ".tmp")).replace(map_ / POSITIES)

    def buiten(d) -> list[int]:
        return sorted(int(k) for k, (b, n) in d.items() if n and b / n < 0.5)

    gekend = [f for f in v["fouten"] if f is not None]
    uit = {
        "lengte": model.lengte, "breedte": model.breedte, "marge": marge,
        "homografieen": {str(s): h.ravel().tolist() for s, h in v["homografieen"].items()},
        "fouten": v["fouten"], "gemiddelde_fout_m": round(float(np.mean(gekend)), 2) if gekend else None,
        "buiten_tracks": buiten(tellen["tracks"]), "buiten_spelers": buiten(tellen["spelers"]),
        "camera_zeker_procent": round(100 * float(pad.zeker.mean()), 1),
        "cameras": int(pad.segmenten.max()) + 1,
        "cameras_gekalibreerd": sorted(int(s) for s in v["homografieen"]),
        "procent_beelden_gekalibreerd": round(100 * float(np.isin(pad.segmenten, list(v["homografieen"])).mean()), 1),
        "spelers_zonder_veld": zonder,
    }
    try:
        uit["camera"] = json.loads((map_ / CAMERA_INFO).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    (map_ / VELD).write_text(json.dumps(uit, indent=1), encoding="utf-8")
    return uit


def lees_veld(map_: Path) -> dict | None:
    try:
        return json.loads((Path(map_) / VELD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class VeldKijker:
    """Na 'veld volgen': per beeld de homografie naar het veld en terug (voor tekenen en de webapp)."""

    def __init__(self, map_: Path) -> None:
        map_ = Path(map_)
        v = lees_veld(map_)
        if not v:
            raise ValueError("Nog geen veld: kalibreer eerst")
        self.pad = CameraPad(map_)
        self.homografieen = {int(s): np.array(h).reshape(3, 3) for s, h in v["homografieen"].items()}
        self.model = VeldModel(v["lengte"], v["breedte"])
        self.lijnen = [_verfijn(np.array(l)) for l in self.model.lijnen()]
        self.buiten_tracks = set(v.get("buiten_tracks", []))
        self.buiten_spelers = set(v.get("buiten_spelers", []))

    def beeld_naar_veld(self, nr: int) -> np.ndarray | None:
        a, seg = self.pad.straal(nr)
        h = self.homografieen.get(seg)
        return None if h is None else h @ a

    def veld_naar_beeld(self, nr: int) -> np.ndarray | None:
        h = self.beeld_naar_veld(nr)
        return None if h is None else naar_beeld(h, (self.pad.cx, self.pad.cy))

    def lijnen_in_beeld(self, nr: int, factor: float = 1.0) -> list[np.ndarray]:
        """Veldlijnen als stukken polylijn in pixels (alleen wat vóór de camera ligt)."""
        g = self.veld_naar_beeld(nr)
        if g is None:
            return []
        g = _schaal(factor) @ g
        stukken = []
        for lijn in self.lijnen:
            q = np.hstack([lijn, np.ones((len(lijn), 1))]) @ g.T
            voor = q[:, 2] > 1e-9
            p = q[:, :2] / np.where(voor, q[:, 2], 1)[:, None]
            huidig = []
            for ok, pt in zip(voor, p):
                if ok and np.all(np.abs(pt) < 1e5):
                    huidig.append(pt)
                else:
                    if len(huidig) >= 2:
                        stukken.append(np.array(huidig))
                    huidig = []
            if len(huidig) >= 2:
                stukken.append(np.array(huidig))
        return stukken

    def teken(self, beeld: np.ndarray, nr: int, factor: float = 1.0, kleur=(255, 255, 255)) -> None:
        stukken = self.lijnen_in_beeld(nr, factor)
        if not stukken:
            return
        laag = beeld.copy()
        cv2.polylines(laag, [np.int32(s) for s in stukken], False, kleur, 2, cv2.LINE_AA)
        cv2.addWeighted(laag, 0.7, beeld, 0.3, 0, dst=beeld)


def _verfijn(lijn: np.ndarray, stap_m: float = 1.0) -> np.ndarray:
    uit = []
    for a, b in zip(lijn[:-1], lijn[1:]):
        n = max(int(np.ceil(np.linalg.norm(b - a) / stap_m)), 1)
        for t in np.linspace(0, 1, n, endpoint=False):
            uit.append(a + t * (b - a))
    uit.append(lijn[-1])
    return np.array(uit, dtype=np.float64)


def veld_volgen(video: Path, map_: Path, voortgang: Callable[[float], None] = lambda f: None,
                stop: Callable[[], bool] = lambda: False, opnieuw_camera: bool = False) -> dict:
    """Alles achter elkaar: camera volgen (als dat nog niet gedaan is) en spelers op het veld zetten."""
    map_ = Path(map_)
    if opnieuw_camera or not (map_ / CAMERA).exists():
        volg_camera(video, map_, voortgang=lambda f: voortgang(0.9 * f), stop=stop)
    return schrijf_posities(map_, voortgang=lambda f: voortgang(0.9 + 0.1 * f))
