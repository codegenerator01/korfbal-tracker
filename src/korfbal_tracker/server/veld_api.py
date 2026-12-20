"""Webapp-API voor het veld: kalibreren, de camera volgen, veldlijnen en het bovenaanzicht.

Alles draait op de Pi zelf (OpenCV + FFmpeg), de GPU-pc is niet nodig. Per analyse staan in de
resultatenmap:

- ``kalibratie.json``: de aangeklikte veldpunten (en lengte, breedte, marge van het veld);
- ``camera_veld.csv`` / ``camera_veld.json``: de camerastand per beeld (één keer berekend);
- ``veld.json``: homografie per camera, fout per punt, tracks/spelers buiten het veld;
- ``veldposities.csv``: elke speler per beeld op het veld (meters), binnen of buiten.
"""

from __future__ import annotations

import csv
import threading
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from .. import veld as V
from .overlay import Identiteit, OverlayMaker, lees_correcties

STATIC = Path(__file__).parent / "static"


class VeldPunt(BaseModel):
    beeld: int = Field(ge=0)
    naam: str = Field(min_length=1, max_length=40)
    x: float
    y: float


class KalibratieVerzoek(BaseModel):
    lengte: float = Field(40.0, ge=10, le=120)
    breedte: float = Field(20.0, ge=5, le=80)
    marge: float = Field(1.0, ge=0, le=10)
    punten: list[VeldPunt] = Field(default_factory=list, max_length=200)


class VolgVerzoek(BaseModel):
    opnieuw_camera: bool = False


def identiteit_met_veld(map_: Path) -> Identiteit:
    """Correcties plus het veld: wie buiten het veld staat, telt als 'geen speler' (tenzij gecorrigeerd)."""
    v = V.lees_veld(map_) or {}
    return Identiteit(lees_correcties(map_), v.get("buiten_tracks", ()), v.get("buiten_spelers", ()))


class _Posities:
    """veldposities.csv in het geheugen (per analyse, ververst als het bestand verandert)."""

    def __init__(self) -> None:
        self._cache: dict[int, tuple[float, dict]] = {}
        self._slot = threading.Lock()

    def lees(self, job_id: int, map_: Path) -> dict:
        pad = map_ / V.POSITIES
        mtime = pad.stat().st_mtime
        with self._slot:
            hit = self._cache.get(job_id)
            if hit and hit[0] == mtime:
                return hit[1]
        kolommen = {k: [] for k in ("beeld", "track", "speler", "team", "nummer", "x", "y", "in")}
        with open(pad, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                kolommen["beeld"].append(int(r["beeld"]))
                kolommen["track"].append(int(r["track_id"] or -1))
                kolommen["speler"].append(int(r["speler"]) if r.get("speler") else -1)
                kolommen["team"].append(r["team"])
                kolommen["nummer"].append(int(r["rugnummer"]) if r.get("rugnummer") else -1)
                kolommen["x"].append(float(r["veld_x"]))
                kolommen["y"].append(float(r["veld_y"]))
                kolommen["in"].append(r["in_veld"] == "1")
        data = {k: np.array(v) for k, v in kolommen.items()}
        with self._slot:
            self._cache = {job_id: (mtime, data)}  # één analyse tegelijk bewaren: de Pi heeft weinig geheugen
        return data


class _Kijkers:
    """VeldKijker en de lijst geanalyseerde beelden, bewaard zolang veld.json niet verandert."""

    def __init__(self) -> None:
        self._cache: dict[int, tuple[float, V.VeldKijker, list[int]]] = {}

    def __call__(self, job_id: int, map_: Path) -> tuple[V.VeldKijker, list[int]]:
        mtime = (map_ / V.VELD).stat().st_mtime
        hit = self._cache.get(job_id)
        if hit and hit[0] == mtime:
            return hit[1], hit[2]
        kijker, beelden = V.VeldKijker(map_), V.geanalyseerde_beelden(map_)
        self._cache = {job_id: (mtime, kijker, beelden)}
        return kijker, beelden


def registreer(app: FastAPI, job_map: Callable[[int], tuple[dict, Path]], bronvideo: Callable[[dict], Path],
               namen_van: Callable[[int, Path], dict] | None = None) -> OverlayMaker:
    """Voegt de veld-pagina en -endpoints toe. Geeft de achtergrondmaker terug (voor de status)."""
    maker = OverlayMaker()
    posities = _Posities()
    kijkers = _Kijkers()

    @app.get("/veld", response_class=HTMLResponse)
    def veld_pagina():
        return (STATIC / "veld.html").read_text(encoding="utf-8")

    def _info(job_id: int) -> dict:
        job, map_ = job_map(job_id)
        k = V.lees_kalibratie(map_) or {"lengte": 40.0, "breedte": 20.0, "marge": 1.0, "punten": []}
        beelden = V.geanalyseerde_beelden(map_)
        stap = min((b - a for a, b in zip(beelden, beelden[1:]) if b > a), default=1)
        bron = bronvideo(job)
        fps, w, h, _ = V._bron_info(bron)
        camera = None
        if (map_ / V.CAMERA_INFO).exists():
            import json

            camera = json.loads((map_ / V.CAMERA_INFO).read_text(encoding="utf-8"))
        return {
            "job_id": job_id, "kalibratie": k, "model": V.model_uit(k).als_dict(),
            "beelden": {"eerste": beelden[0], "laatste": beelden[-1], "stap": stap, "aantal": len(beelden)},
            "fps": fps, "bron": {"breedte": w, "hoogte": h},
            "team_kleuren": (job.get("samenvatting") or {}).get("team_kleuren") or {},
            "voorbeeld": {str(nr): v for nr, v in V.voorbeeld_per_beeld(k).items()},
            "veld": V.lees_veld(map_), "camera": camera, "status": maker.openbaar(job_id),
        }

    @app.get("/api/jobs/{job_id}/veld")
    def veld_info(job_id: int):
        return _info(job_id)

    @app.get("/api/jobs/{job_id}/veld/beeld/{nr}.jpg")
    def veld_beeld(job_id: int, nr: int):
        job, _ = job_map(job_id)
        beeld = V.lees_beeld(bronvideo(job), nr)
        if beeld is None:
            raise HTTPException(404, "Dit beeld bestaat niet")
        ok, jpg = cv2.imencode(".jpg", beeld, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return Response(jpg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/jobs/{job_id}/veld/stand/{nr}")
    def veld_stand(job_id: int, nr: int):
        """Na 'veld volgen': de veldlijnen zoals de app ze in dit beeld verwacht (om te controleren)."""
        _, map_ = job_map(job_id)
        if not (map_ / V.VELD).exists():
            return {"segment": None, "veld_naar_beeld": None}
        kijker, _ = kijkers(job_id, map_)
        g = kijker.veld_naar_beeld(nr)
        return {"segment": kijker.pad.segment(nr), "zeker": kijker.pad.is_zeker(nr),
                "veld_naar_beeld": None if g is None else g.ravel().tolist()}

    @app.put("/api/jobs/{job_id}/veld/kalibratie")
    def veld_kalibratie(job_id: int, v: KalibratieVerzoek):
        _, map_ = job_map(job_id)
        model = V.VeldModel(v.lengte, v.breedte)
        bekend = model.punten()
        for p in v.punten:
            if p.naam not in bekend:
                raise HTTPException(400, f"Onbekend veldpunt: {p.naam}")
        k = v.model_dump()
        V.schrijf_kalibratie(map_, k)
        return {"kalibratie": k, "voorbeeld": {str(nr): x for nr, x in V.voorbeeld_per_beeld(k).items()},
                "model": model.als_dict()}

    @app.post("/api/jobs/{job_id}/veld/volgen")
    def veld_volgen(job_id: int, v: VolgVerzoek | None = None):
        job, map_ = job_map(job_id)
        k = V.lees_kalibratie(map_)
        if not k or len(k.get("punten", [])) < 4:
            raise HTTPException(409, "Klik eerst minstens 4 veldpunten aan en sla ze op")
        bron = bronvideo(job)
        opnieuw = bool(v and v.opnieuw_camera)

        def taak(voortgang, stop):
            return V.veld_volgen(bron, map_, voortgang, stop, opnieuw_camera=opnieuw)

        maker.start(job_id, taak)
        return maker.openbaar(job_id)

    @app.post("/api/jobs/{job_id}/veld/stop")
    def veld_stop(job_id: int):
        maker.stop(job_id)
        return maker.openbaar(job_id)

    @app.get("/api/jobs/{job_id}/veld/tijdlijn")
    def veld_tijdlijn(job_id: int, van: int, tot: int):
        """Per geanalyseerd beeld tussen ``van`` en ``tot`` (beeldnummers): veld → beeld en de spelers.

        Spelers: [track, speler, team, rugnummer, x, y, binnen] met correcties toegepast; wie
        buiten het veld valt of verborgen is, krijgt team "x".
        """
        _, map_ = job_map(job_id)
        if not (map_ / V.VELD).exists() or not (map_ / V.POSITIES).exists():
            raise HTTPException(409, "Nog geen veld: kalibreer en laat het veld volgen")
        if tot < van or tot - van > 20000:
            raise HTTPException(400, "Vraag hooguit 20000 beelden tegelijk")
        kijker, alle_beelden = kijkers(job_id, map_)
        ident = identiteit_met_veld(map_)
        d = posities.lees(job_id, map_)
        lo, hi = np.searchsorted(d["beeld"], van), np.searchsorted(d["beeld"], tot, side="right")
        per_beeld: dict[int, list] = {}
        for i in range(lo, hi):
            track = int(d["track"][i])
            speler = int(d["speler"][i])
            team, nummer = ident(track if track >= 0 else None, speler if speler >= 0 else None,
                                 str(d["team"][i]), int(d["nummer"][i]) if d["nummer"][i] >= 0 else None)
            per_beeld.setdefault(int(d["beeld"][i]), []).append(
                [track, speler, team, nummer, round(float(d["x"][i]), 2), round(float(d["y"][i]), 2),
                 int(bool(d["in"][i]))])
        beelden = [b for b in alle_beelden if van <= b <= tot]
        uit = []
        for nr in beelden:
            g = kijker.veld_naar_beeld(nr)
            uit.append({"nr": nr, "g": None if g is None else [round(float(x), 9) for x in g.ravel()],
                        "s": per_beeld.get(nr, [])})
        namen = namen_van(job_id, map_) if namen_van else {}
        return {"beelden": uit, "namen": {f"{t}{n}": naam for (t, n), naam in namen.items()}}

    return maker
