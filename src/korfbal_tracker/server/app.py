"""Webapp en API op de Raspberry Pi.

Twee soorten verkeer:
- de browser (jij): video's toevoegen, analyses starten en resultaten bekijken;
- de GPU-worker: meldt zich (heartbeat), haalt werk op, stuurt voortgang en resultaat terug.
  Die endpoints vragen een Bearer-token en weigeren verkeer dat via Cloudflare binnenkomt,
  zodat ze alleen vanaf het thuisnetwerk werken (zelfde regel als werkmaat-buddy).
"""

from __future__ import annotations

import io
import json
import logging
import re
import shutil
import threading
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field

from .config import Config
from .db import Database
from .annotaties import KLASSEN, exporteer_coco, haal_beelden, kies_beelden, voorinvulling
from .overlay import (Identiteit, OverlayMaker, foto, lees_correcties, maak_video, pas_toe_op_spelers, schrijf_correcties,
                      zet_correctie)
from .selectie import koppel_ploegen, lees_spelers, spelers_met_namen, stel_selecties_voor
from .veld_api import registreer as registreer_veld
from ..veld import lees_veld
from .wol import wek

log = logging.getLogger("korfbal.server")
STATIC = Path(__file__).parent / "static"
RESULTAAT_BESTANDEN = ("analyse.mp4", "analyse_origineel.mp4", "detecties.csv", "balbezit.csv", "korven.csv", "rugnummers.csv", "spelers.csv", "samenvatting.json", "veldposities.csv")
MAX_RESULTAAT_BYTES = 8 * 1024**3


class AnalyseVerzoek(BaseModel):
    start: float = 0.0
    eind: float | None = None
    stap: int = Field(2, ge=1, le=10)
    model: str = Field("medium", pattern="^(nano|small|medium|large)$")
    korf: bool = False  # zero-shot korf werkt niet goed en is traag; een eigen model vindt de korf zelf
    rugnummers: bool = True
    ploegen: list[int] = Field(default_factory=list, max_length=2)


class TrainVerzoek(BaseModel):
    model: str = Field("medium", pattern="^(nano|small|medium|large)$")
    epochs: int = Field(60, ge=1, le=300)


MIN_TRAIN_BEELDEN = 10
TRAINING = "training"
VOORANNOTEREN = "voorannoteren"


class AnnotatieMaakVerzoek(BaseModel):
    video_id: int
    aantal: int = Field(50, ge=1, le=300)
    job_id: int | None = None  # spelers en bal vooraf invullen uit deze analyse


class Kader(BaseModel):
    klasse: str = Field(pattern="^(korf|bal|speler)$")
    x1: float
    y1: float
    x2: float
    y2: float


class AnnotatieOpslaan(BaseModel):
    kaders: list[Kader]
    status: str = Field("klaar", pattern="^(nieuw|klaar|overgeslagen)$")


class PloegVerzoek(BaseModel):
    naam: str = Field(min_length=1, max_length=80)


class SpelerVerzoek(BaseModel):
    naam: str = Field("", max_length=80)  # leeg mag: nummer bekend, naam nog niet


class CorrectieVerzoek(BaseModel):
    team: str | None = Field(None, pattern="^(A|B|\\?|x)$")
    rugnummer: int | None = Field(None, ge=0, le=99)
    geen_nummer: bool = False  # expliciet "heeft geen nummer"


class YoutubeVerzoek(BaseModel):
    url: str
    titel: str | None = None


class Heartbeat(BaseModel):
    naam: str = "gpu-pc"
    gpu: str | None = None
    versie: str | None = None
    eigen_model: dict | None = None  # het getrainde model dat de worker gebruikt (korfbal.json)


class Voortgang(BaseModel):
    voortgang: float = 0.0
    stap: str = ""


class Fout(BaseModel):
    fout: str


def _veilige_naam(naam: str) -> str:
    naam = re.sub(r"[^\w.\- ]+", "_", naam).strip(" .")
    return naam[:120] or "video"


class Wekker:
    """Wekt de GPU-pc als er werk ligt en de worker niet online is."""

    def __init__(self, cfg: Config, db: Database, wek_functie=wek) -> None:
        self.cfg, self.db, self._wek = cfg, db, wek_functie
        self.laatst_gewekt = 0.0
        self._stop = threading.Event()

    def worker_online(self) -> bool:
        laatst = float(self.db.lees("worker_laatst_gezien") or 0)
        return time.time() - laatst < self.cfg.worker_stil_na_s

    def wek_als_nodig(self, direct: bool = False) -> bool:
        if not self.cfg.gpu_mac or self.db.aantal_wachtend() == 0 or self.worker_online():
            return False
        wacht = self.cfg.direct_wekken_na_s if direct else self.cfg.wek_interval_s
        if time.time() - self.laatst_gewekt < wacht:
            return False
        try:
            self._wek(self.cfg.gpu_mac, self.cfg.wol_broadcast, self.cfg.wol_poorten)
            log.info("Wekpakket gestuurd naar %s", self.cfg.gpu_mac)
        except OSError as e:
            log.warning("Wekken mislukt: %s", e)
        self.laatst_gewekt = time.time()
        return True

    def tik(self) -> None:
        n = self.db.herstel_verlopen(self.cfg.job_verlopen_na_s, self.cfg.max_pogingen)
        if n:
            log.warning("%d analyse(s) zonder voortgang teruggezet of afgebroken", n)
        self.wek_als_nodig()

    def start(self, interval_s: float = 15.0) -> None:
        def lus():
            while not self._stop.wait(interval_s):
                try:
                    self.tik()
                except Exception:  # de planner mag nooit stoppen
                    log.exception("Fout in planner")

        threading.Thread(target=lus, name="wekker", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()


def maak_app(cfg: Config, wek_functie=wek, start_planner: bool = True, downloader=None) -> FastAPI:
    cfg.maak_mappen()
    db = Database(cfg.database)
    wekker = Wekker(cfg, db, wek_functie)
    overlay = OverlayMaker()

    @asynccontextmanager
    async def levensloop(_app):
        if start_planner:
            wekker.start()
        yield
        wekker.stop()

    app = FastAPI(title="Korfbal tracker", lifespan=levensloop)
    app.state.cfg, app.state.db, app.state.wekker, app.state.overlay = cfg, db, wekker, overlay

    if downloader is None:
        from ..download import download as downloader

    def alleen_worker(request: Request) -> None:
        if request.headers.get("cf-connecting-ip") or request.headers.get("cf-ray"):
            raise HTTPException(403, "Worker-endpoints werken alleen op het thuisnetwerk")
        if request.headers.get("authorization") != f"Bearer {cfg.worker_token}":
            raise HTTPException(401, "Ongeldig token")
        db.zet("worker_laatst_gezien", str(time.time()))

    # ---------- Webapp ----------

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/annoteren", response_class=HTMLResponse)
    def annoteren_pagina():
        return (STATIC / "annoteren.html").read_text(encoding="utf-8")

    @app.post("/api/annotaties")
    def annotaties_maken(v: AnnotatieMaakVerzoek):
        video = db.video(v.video_id)
        if not video or video["status"] != "klaar":
            raise HTTPException(404, "Video bestaat niet of is nog niet klaar")
        import cv2

        pad = cfg.video_map / video["bestand"]
        cap = cv2.VideoCapture(str(pad))
        totaal = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        start, raster, detecties = 0, 1, None
        if v.job_id is not None:
            job = db.job(v.job_id)
            if not job or job["video_id"] != v.video_id:
                raise HTTPException(404, "Analyse hoort niet bij deze video")
            inst = job["instellingen"]
            fps = (job.get("samenvatting") or {}).get("fps") or 25
            start = int(float(inst.get("start") or 0) * fps)
            if inst.get("eind"):
                totaal = min(totaal, int(float(inst["eind"]) * fps))
            raster = int(inst.get("stap") or 1)
            detecties = cfg.resultaat_map / str(v.job_id) / "detecties.csv"
        bestaand = {a["beeld"] for a in db.annotaties() if a["video_id"] == v.video_id}
        gekozen = [b for b in kies_beelden(totaal, v.aantal, start, raster) if b not in bestaand]
        gehaald = haal_beelden(pad, gekozen, cfg.annotatie_map)
        vooraf = voorinvulling(detecties, set(gehaald)) if detecties and detecties.exists() else {}
        nieuw = 0
        for nr, (naam, b, h) in gehaald.items():
            if db.nieuwe_annotatie(v.video_id, nr, naam, b, h, vooraf.get(nr, [])) is not None:
                nieuw += 1
        return {"nieuw": nieuw, "vooraf_ingevuld": bool(vooraf)}

    @app.get("/api/annotaties")
    def annotaties_lijst():
        alles = db.annotaties()
        tellingen = {"nieuw": 0, "klaar": 0, "overgeslagen": 0}
        kaders = {k: 0 for k in KLASSEN}
        for a in alles:
            tellingen[a["status"]] += 1
            if a["status"] == "klaar":
                for k in a["kaders"]:
                    kaders[k["klasse"]] = kaders.get(k["klasse"], 0) + 1
        return {"tellingen": tellingen, "kaders": kaders,
                "lijst": [{"id": a["id"], "video_id": a["video_id"], "beeld": a["beeld"], "status": a["status"]}
                          for a in alles]}

    @app.get("/api/annotaties/{annotatie_id}")
    def annotatie(annotatie_id: int):
        a = db.annotatie(annotatie_id)
        if not a:
            raise HTTPException(404)
        return a

    @app.put("/api/annotaties/{annotatie_id}")
    def annotatie_opslaan(annotatie_id: int, v: AnnotatieOpslaan):
        if not db.annotatie(annotatie_id):
            raise HTTPException(404)
        db.zet_annotatie(annotatie_id, [k.model_dump() for k in v.kaders], v.status)
        return db.annotatie(annotatie_id)

    @app.get("/annotaties/beeld/{annotatie_id}")
    def annotatie_beeld(annotatie_id: int):
        a = db.annotatie(annotatie_id)
        if not a:
            raise HTTPException(404)
        return FileResponse(cfg.annotatie_map / a["bestand"], media_type="image/jpeg")

    @app.get("/api/annotaties-export.zip")
    def annotaties_export():
        zip_pad = cfg.data_map / "korfbal-dataset.zip"
        _maak_dataset(zip_pad)
        return FileResponse(zip_pad, media_type="application/zip", filename="korfbal-dataset.zip")

    def _maak_dataset(zip_pad: Path) -> int:
        klaar = db.annotaties("klaar")
        if len(klaar) < MIN_TRAIN_BEELDEN:
            raise HTTPException(409, f"Annoteer eerst minstens {MIN_TRAIN_BEELDEN} beelden (nu {len(klaar)} klaar)")
        exporteer_coco(klaar, cfg.annotatie_map, zip_pad)
        return len(klaar)

    @app.post("/api/training")
    def start_training(v: TrainVerzoek):
        klaar = len(db.annotaties("klaar"))
        if klaar < MIN_TRAIN_BEELDEN:
            raise HTTPException(409, f"Annoteer eerst minstens {MIN_TRAIN_BEELDEN} beelden (nu {klaar} klaar)")
        if any(j["instellingen"].get("soort") == TRAINING and j["status"] in ("wachtrij", "bezig") for j in db.jobs()):
            raise HTTPException(409, "Er loopt al een training")
        # video_id 0: een training hoort niet bij één video.
        job_id = db.nieuwe_job(0, {"soort": TRAINING, "model": v.model, "epochs": v.epochs, "beelden": klaar})
        wekker.wek_als_nodig(direct=True)
        return db.job(job_id)

    @app.post("/api/annotaties/spelers-invullen")
    def spelers_invullen():
        """Laat de GPU-pc met het standaardmodel spelers zoeken in beelden waar nog geen spelers in staan."""
        ids = [a["id"] for a in db.annotaties() if a["status"] != "overgeslagen"
               and not any(k["klasse"] == "speler" for k in a["kaders"])]
        if not ids:
            raise HTTPException(409, "Alle beelden hebben al spelers")
        if any(j["instellingen"].get("soort") == VOORANNOTEREN and j["status"] in ("wachtrij", "bezig") for j in db.jobs()):
            raise HTTPException(409, "Dit loopt al")
        job_id = db.nieuwe_job(0, {"soort": VOORANNOTEREN, "model": "medium", "ids": ids, "beelden": len(ids)})
        wekker.wek_als_nodig(direct=True)
        return db.job(job_id)

    @app.get("/api/status")
    def status():
        laatst = float(db.lees("worker_laatst_gezien") or 0)
        info = json.loads(db.lees("worker_info") or "{}")
        return {
            "worker": {"online": wekker.worker_online(), "laatst_gezien": laatst or None, **info},
            "wachtend": db.aantal_wachtend(),
            "wekken_ingesteld": bool(cfg.gpu_mac),
            "vrije_ruimte_gb": round(shutil.disk_usage(cfg.data_map).free / 1024**3, 1),
        }

    @app.get("/api/videos")
    def videos():
        return db.videos()

    @app.post("/api/videos/youtube")
    def youtube(v: YoutubeVerzoek):
        if not re.match(r"^https?://", v.url):
            raise HTTPException(400, "Geef een volledige link, beginnend met https://")
        vid = db.nieuwe_video(v.titel or v.url, v.url, None, "downloaden")

        def taak():
            try:
                def voortgang(fractie: float, tekst: str) -> None:
                    db.update_video(vid, voortgang=fractie, voortgang_tekst=tekst)

                pad = Path(downloader(v.url, cfg.video_map, voortgang=voortgang))
                db.update_video(vid, bestand=pad.name, status="klaar", titel=v.titel or pad.stem, voortgang=1.0,
                                voortgang_tekst=None)
            except Exception as e:  # zichtbaar maken in de UI
                log.exception("Download mislukt")
                db.update_video(vid, status="fout", fout=str(e)[:500])

        threading.Thread(target=taak, name=f"download-{vid}", daemon=True).start()
        return db.video(vid)

    @app.post("/api/videos/upload")
    def upload(bestand: UploadFile = File(...), titel: str | None = Form(None)):
        naam = _veilige_naam(Path(bestand.filename or "video.mp4").name)
        doel = cfg.video_map / naam
        if doel.exists():
            doel = doel.with_name(f"{doel.stem}-{int(time.time())}{doel.suffix}")
        with open(doel, "wb") as f:
            shutil.copyfileobj(bestand.file, f, length=8 * 1024 * 1024)
        vid = db.nieuwe_video(titel or doel.stem, "upload", doel.name, "klaar")
        db.update_video(vid, voortgang=1.0)
        return db.video(vid)

    @app.post("/api/videos/{video_id}/analyse")
    def start_analyse(video_id: int, verzoek: AnalyseVerzoek):
        v = db.video(video_id)
        if not v:
            raise HTTPException(404, "Video bestaat niet")
        if v["status"] != "klaar":
            raise HTTPException(409, "Video is nog niet klaar met downloaden")
        ploegen = [db.ploeg(p) for p in verzoek.ploegen]
        if any(p is None for p in ploegen):
            raise HTTPException(404, "Ploeg bestaat niet")
        return _zet_in_wachtrij(video_id, verzoek.model_dump(), ploegen)

    def _zet_in_wachtrij(video_id: int, instellingen: dict, ploegen: list[dict]) -> dict:
        # De lezer accepteert dan alleen nummers die in een van de selecties staan.
        nummers = sorted({s["nummer"] for p in ploegen for s in p["spelers"]})
        instellingen["toegestane_nummers"] = nummers or None
        job_id = db.nieuwe_job(video_id, instellingen)
        wekker.wek_als_nodig(direct=True)
        return db.job(job_id)

    @app.post("/api/jobs/{job_id}/opnieuw")
    def opnieuw_analyseren(job_id: int):
        """Zet dezelfde analyse (zelfde video en instellingen) opnieuw in de wachtrij, als nieuwe run."""
        job = db.job(job_id)
        if not job:
            raise HTTPException(404, "Analyse bestaat niet")
        if not job["video_id"] or job["instellingen"].get("soort"):
            raise HTTPException(409, "Alleen een video-analyse kan opnieuw worden gestart")
        v = db.video(job["video_id"])
        if not v or v["status"] != "klaar":
            raise HTTPException(409, "De video van deze analyse bestaat niet meer")
        oud = job["instellingen"]
        velden = {k: oud[k] for k in AnalyseVerzoek.model_fields if k in oud}
        # Verwijderde ploegen vallen weg; de rest van de instellingen blijft gelijk. Ploegen die de
        # vorige run zelf heeft aangemaakt gaan niet mee: die zou de nummerlezer anders beperken tot
        # wat de vorige run (misschien fout) las. De nieuwe run maakt ze opnieuw aan.
        oude_ids = [] if oud.get("ploegen_automatisch") else velden.get("ploegen", [])
        ploegen = [p for p in (db.ploeg(i) for i in oude_ids) if p]
        velden["ploegen"] = [p["id"] for p in ploegen]
        instellingen = AnalyseVerzoek(**velden).model_dump()
        instellingen["opnieuw_van"] = job_id
        return _zet_in_wachtrij(job["video_id"], instellingen, ploegen)

    @app.post("/api/jobs/{job_id}/stop")
    def stop_job(job_id: int):
        if not db.job(job_id):
            raise HTTPException(404, "Analyse bestaat niet")
        if not db.stop_job(job_id):
            raise HTTPException(409, "Deze analyse loopt niet")
        return db.job(job_id)

    @app.delete("/api/jobs/{job_id}")
    def verwijder_job(job_id: int):
        job = db.job(job_id)
        if not job:
            raise HTTPException(404, "Analyse bestaat niet")
        if job["status"] == "bezig":
            raise HTTPException(409, "Deze analyse loopt nog; wacht tot hij klaar is")
        shutil.rmtree(cfg.resultaat_map / str(job_id), ignore_errors=True)
        db.verwijder_job(job_id)
        return {"ok": True}

    @app.delete("/api/videos/{video_id}")
    def verwijder_video(video_id: int):
        v = db.video(video_id)
        if not v:
            raise HTTPException(404, "Video bestaat niet")
        if v["status"] == "downloaden":
            raise HTTPException(409, "Deze video wordt nog gedownload")
        jobs = [j for j in db.jobs() if j["video_id"] == video_id]
        if any(j["status"] == "bezig" for j in jobs):
            raise HTTPException(409, "Er loopt nog een analyse van deze video")
        for j in jobs:
            shutil.rmtree(cfg.resultaat_map / str(j["id"]), ignore_errors=True)
        if v.get("bestand"):
            (cfg.video_map / v["bestand"]).unlink(missing_ok=True)
        db.verwijder_video(video_id)
        # Ploegen en geannoteerde beelden blijven staan: die zijn los van de video nog bruikbaar.
        return {"ok": True, "analyses_verwijderd": len(jobs)}

    @app.get("/api/jobs")
    def jobs():
        uit = db.jobs()
        for j in uit:
            j["video_opnieuw"] = overlay.openbaar(j["id"])
            j["heeft_origineel"] = (cfg.resultaat_map / str(j["id"]) / "analyse_origineel.mp4").exists()
            j["heeft_veld"] = (cfg.resultaat_map / str(j["id"]) / "veld.json").exists()
        return uit

    @app.get("/api/jobs/{job_id}/spelers")
    def job_spelers(job_id: int):
        job = db.job(job_id)
        pad = cfg.resultaat_map / str(job_id) / "spelers.csv"
        if not job or not pad.exists():
            raise HTTPException(404, "Geen spelers voor deze analyse")
        map_ = cfg.resultaat_map / str(job_id)
        correcties = lees_correcties(map_)
        uit = spelers_met_namen(pas_toe_op_spelers(lees_spelers(pad), correcties, _buiten_veld(map_)),
                                _ploegen_van(job))
        uit["fps"] = (job.get("samenvatting") or {}).get("fps")
        uit["tracks"] = correcties["tracks"]
        return uit

    def _buiten_veld(map_: Path) -> list[int]:
        return (lees_veld(map_) or {}).get("buiten_spelers", [])

    def _namen(job: dict, map_: Path) -> tuple[dict, dict]:
        """(team, rugnummer) → naam en team → ploegnaam, met de laatste correcties."""
        spelers = pas_toe_op_spelers(lees_spelers(map_ / "spelers.csv"), lees_correcties(map_), _buiten_veld(map_)) \
            if (map_ / "spelers.csv").exists() else []
        koppeling = koppel_ploegen(spelers, _ploegen_van(job))
        namen = {(t, s["nummer"]): s["naam"] for t, p in koppeling.items() if p
                 for s in p["spelers"] if s.get("naam")}
        return namen, {t: p["naam"] for t, p in koppeling.items() if p}

    @app.get("/api/jobs/{job_id}/acties")
    def job_acties(job_id: int):
        """Schoten, goals en assists, uitgerekend uit de csv's met de correcties erin."""
        from ..acties import vind_acties

        job, map_ = _job_map(job_id)
        fps = (job.get("samenvatting") or {}).get("fps") or 25.0
        if not (map_ / "balbezit.csv").exists():
            raise HTTPException(404, "Deze analyse heeft geen balbezit")
        heeft_korf = (map_ / "korven.csv").exists() and (map_ / "korven.csv").stat().st_size > 80
        c = lees_correcties(map_)
        veld = lees_veld(map_) or {}  # wie buiten het veld staat (publiek, bank) telt niet mee
        uit = vind_acties(map_, fps, Identiteit(c, veld.get("buiten_tracks", ()), veld.get("buiten_spelers", ())))
        # Namen: welke ploeg droeg welke kleur, en wie heeft welk nummer.
        koppeling: dict = {}
        if (map_ / "spelers.csv").exists():
            spelers = pas_toe_op_spelers(lees_spelers(map_ / "spelers.csv"), c, _buiten_veld(map_))
            koppeling = koppel_ploegen(spelers, _ploegen_van(job))
        namen = {t: ({s["nummer"]: s["naam"] for s in p["spelers"]} if p else {}) for t, p in koppeling.items()}

        def met_naam(p: dict | None) -> dict | None:
            if p is None:
                return None
            return dict(p, naam=namen.get(p["team"], {}).get(p["rugnummer"]) or None)

        for s in uit["schoten"]:
            s["schutter"], s["assist"] = met_naam(s["schutter"]), met_naam(s["assist"])
        uit["per_speler"] = [met_naam(p) for p in uit["per_speler"]]
        uit["ploegen"] = {t: (p["naam"] if p else None) for t, p in koppeling.items()}
        uit["fps"] = fps
        uit["heeft_korf"] = heeft_korf
        return uit

    def _ploegen_van(job: dict) -> list[dict]:
        return [p for p in (db.ploeg(i) for i in job["instellingen"].get("ploegen") or []) if p]

    def _job_map(job_id: int) -> tuple[dict, Path]:
        job = db.job(job_id)
        map_ = cfg.resultaat_map / str(job_id)
        if not job or not (map_ / "detecties.csv").exists():
            raise HTTPException(404, "Geen resultaat voor deze analyse")
        return job, map_

    def _bronvideo(job: dict) -> Path:
        v = db.video(job["video_id"])
        if not v or not v["bestand"] or not (cfg.video_map / v["bestand"]).exists():
            raise HTTPException(404, "De bronvideo is er niet meer")
        return cfg.video_map / v["bestand"]

    @app.get("/api/jobs/{job_id}/correcties")
    def correcties(job_id: int):
        return lees_correcties(_job_map(job_id)[1])

    @app.put("/api/jobs/{job_id}/correcties/{soort}/{sleutel}")
    def zet_correctie_api(job_id: int, soort: str, sleutel: int, v: CorrectieVerzoek):
        _, map_ = _job_map(job_id)
        c = lees_correcties(map_)
        try:
            zet_correctie(c, soort, sleutel, v.team, v.rugnummer, wis_nummer=v.geen_nummer)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        schrijf_correcties(map_, c)
        return c

    @app.delete("/api/jobs/{job_id}/correcties/{soort}/{sleutel}")
    def wis_correctie(job_id: int, soort: str, sleutel: int):
        _, map_ = _job_map(job_id)
        c = lees_correcties(map_)
        try:
            zet_correctie(c, soort, sleutel, None, None)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        schrijf_correcties(map_, c)
        return c

    @app.get("/api/jobs/{job_id}/foto/{soort}/{sleutel}.jpg")
    def foto_api(job_id: int, soort: str, sleutel: int):
        if soort not in ("spelers", "tracks"):
            raise HTTPException(404)
        job, map_ = _job_map(job_id)
        pad = foto(_bronvideo(job), map_, soort, sleutel)
        if pad is None:
            raise HTTPException(404, "Geen beeld van deze speler")
        return FileResponse(pad, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})

    @app.post("/api/jobs/{job_id}/video-opnieuw")
    def video_opnieuw(job_id: int):
        job, map_ = _job_map(job_id)
        bron = _bronvideo(job)
        if shutil.which("ffmpeg") is None:
            raise HTTPException(500, "FFmpeg ontbreekt op de Pi: sudo apt install ffmpeg")

        def taak(voortgang, stop):
            # Namen en kleuren pas bij de start bepalen: dan tellen de laatste correcties mee.
            j = db.job(job_id) or job
            namen, ploeg_namen = _namen(j, map_)
            kleuren = (j.get("samenvatting") or {}).get("team_kleuren") or {}
            return maak_video(bron, map_, kleuren, namen, ploeg_namen, voortgang, stop)

        overlay.start(job_id, taak)
        return overlay.openbaar(job_id)

    @app.post("/api/jobs/{job_id}/video-opnieuw/stop")
    def video_opnieuw_stop(job_id: int):
        overlay.stop(job_id)
        return overlay.openbaar(job_id)

    app.state.veld = registreer_veld(app, _job_map, _bronvideo,
                                     lambda job_id, map_: _namen(db.job(job_id) or {}, map_)[0])

    def maak_selecties_uit_analyse(job_id: int) -> list[dict]:
        """Maakt twee ploegen met de gelezen rugnummers (namen nog leeg) en koppelt ze aan de analyse."""
        job = db.job(job_id)
        pad = cfg.resultaat_map / str(job_id) / "spelers.csv"
        if not job or not pad.exists():
            raise HTTPException(404, "Geen spelers voor deze analyse")
        if job["instellingen"].get("ploegen"):
            raise HTTPException(409, "Deze analyse heeft al ploegen")
        voorstel = stel_selecties_voor(lees_spelers(pad))
        titel = (db.video(job["video_id"]) or {}).get("titel") or f"video {job['video_id']}"
        bestaande = {p["naam"].lower() for p in db.ploegen()}
        ids = []
        for team in ("A", "B"):
            naam = f"Team {team} · {titel[:50]} (#{job_id})"
            while naam.lower() in bestaande:
                naam += "'"
            ploeg_id = db.nieuwe_ploeg(naam)
            for nummer in voorstel[team]:
                db.zet_speler(ploeg_id, nummer, "")
            ids.append(ploeg_id)
        instellingen = dict(job["instellingen"], ploegen=ids, ploegen_automatisch=True)
        db.zet_job_instellingen(job_id, instellingen)
        return [db.ploeg(i) for i in ids]

    @app.post("/api/jobs/{job_id}/ploegen-maken")
    def ploegen_maken(job_id: int):
        return maak_selecties_uit_analyse(job_id)

    @app.patch("/api/ploegen/{ploeg_id}")
    def hernoem_ploeg(ploeg_id: int, v: PloegVerzoek):
        naam = v.naam.strip()
        if any(p["naam"].lower() == naam.lower() and p["id"] != ploeg_id for p in db.ploegen()):
            raise HTTPException(409, "Die naam bestaat al")
        if not db.ploeg(ploeg_id):
            raise HTTPException(404, "Ploeg bestaat niet")
        db.hernoem_ploeg(ploeg_id, naam)
        return db.ploeg(ploeg_id)

    @app.get("/api/ploegen")
    def ploegen():
        return db.ploegen()

    @app.post("/api/ploegen")
    def nieuwe_ploeg(v: PloegVerzoek):
        naam = v.naam.strip()
        if any(p["naam"].lower() == naam.lower() for p in db.ploegen()):
            raise HTTPException(409, "Die ploeg bestaat al")
        return db.ploeg(db.nieuwe_ploeg(naam))

    @app.delete("/api/ploegen/{ploeg_id}")
    def verwijder_ploeg(ploeg_id: int):
        db.verwijder_ploeg(ploeg_id)
        return {"ok": True}

    @app.put("/api/ploegen/{ploeg_id}/spelers/{nummer}")
    def zet_speler(ploeg_id: int, nummer: int, v: SpelerVerzoek):
        if not 0 <= nummer <= 99:
            raise HTTPException(422, "Rugnummer moet tussen 0 en 99 liggen")
        if not db.ploeg(ploeg_id):
            raise HTTPException(404, "Ploeg bestaat niet")
        db.zet_speler(ploeg_id, nummer, v.naam.strip())
        return db.ploeg(ploeg_id)

    @app.delete("/api/ploegen/{ploeg_id}/spelers/{nummer}")
    def verwijder_speler(ploeg_id: int, nummer: int):
        db.verwijder_speler(ploeg_id, nummer)
        return db.ploeg(ploeg_id)

    @app.get("/resultaten/{job_id}/{naam}")
    def resultaat(job_id: int, naam: str):
        if naam not in RESULTAAT_BESTANDEN:
            raise HTTPException(404)
        pad = cfg.resultaat_map / str(job_id) / naam
        if not pad.exists():
            raise HTTPException(404, "Nog geen resultaat")
        return FileResponse(pad)

    @app.get("/videos/{video_id}")
    def video_bestand(video_id: int):
        v = db.video(video_id)
        if not v or not v["bestand"]:
            raise HTTPException(404)
        return FileResponse(cfg.video_map / v["bestand"])

    # ---------- GPU-worker ----------

    @app.post("/api/worker/heartbeat", dependencies=[Depends(alleen_worker)])
    def heartbeat(hb: Heartbeat):
        db.zet("worker_info", json.dumps(hb.model_dump()))
        # De lijst met video's laat de worker kopieën van verwijderde video's opruimen.
        return {"ok": True, "wachtend": db.aantal_wachtend(),
                "videos": [v["bestand"] for v in db.videos() if v.get("bestand")]}

    @app.post("/api/worker/next", dependencies=[Depends(alleen_worker)])
    def volgende():
        job = db.claim_job()
        if not job:
            return {"job": None}
        video = db.video(job["video_id"]) or {}
        return {"job": {"id": job["id"], "video_id": job["video_id"], "video_naam": video.get("bestand"),
                        "instellingen": job["instellingen"]}}

    @app.get("/api/worker/jobs/{job_id}/beelden.zip", dependencies=[Depends(alleen_worker)])
    def worker_annotatiebeelden(job_id: int):
        job = db.job(job_id)
        if not job or job["instellingen"].get("soort") != VOORANNOTEREN:
            raise HTTPException(404)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            for i in job["instellingen"].get("ids", []):
                a = db.annotatie(i)
                if a and (cfg.annotatie_map / a["bestand"]).exists():
                    z.write(cfg.annotatie_map / a["bestand"], f"{i}.jpg")
        return Response(buf.getvalue(), media_type="application/zip")

    @app.get("/api/worker/jobs/{job_id}/dataset.zip", dependencies=[Depends(alleen_worker)])
    def worker_dataset(job_id: int):
        job = db.job(job_id)
        if not job or job["instellingen"].get("soort") != TRAINING:
            raise HTTPException(404)
        # Pas nu exporteren: dan doen ook beelden mee die na het starten nog zijn geannoteerd.
        zip_pad = cfg.data_map / f"korfbal-dataset-{job_id}.zip"
        _maak_dataset(zip_pad)
        return FileResponse(zip_pad, media_type="application/zip")

    @app.get("/api/worker/jobs/{job_id}/video", dependencies=[Depends(alleen_worker)])
    def worker_video(job_id: int):
        job = db.job(job_id)
        if not job:
            raise HTTPException(404)
        v = db.video(job["video_id"])
        return FileResponse(cfg.video_map / v["bestand"], filename=v["bestand"])

    @app.post("/api/worker/jobs/{job_id}/progress", dependencies=[Depends(alleen_worker)])
    def worker_voortgang(job_id: int, v: Voortgang):
        if not db.voortgang(job_id, v.voortgang, v.stap):
            raise HTTPException(409, "Deze analyse loopt niet (meer)")
        return {"ok": True}

    @app.post("/api/worker/jobs/{job_id}/result", dependencies=[Depends(alleen_worker)])
    async def worker_resultaat(job_id: int, request: Request):
        job = db.job(job_id)
        if not job or job["status"] != "bezig":
            raise HTTPException(409, "Deze analyse loopt niet (meer)")
        doel = cfg.resultaat_map / str(job_id)
        tijdelijk = cfg.resultaat_map / f".{job_id}.zip"
        try:
            grootte = 0
            with open(tijdelijk, "wb") as f:
                async for stuk in request.stream():
                    grootte += len(stuk)
                    if grootte > MAX_RESULTAAT_BYTES:
                        raise HTTPException(413, "Resultaat te groot")
                    f.write(stuk)
            with zipfile.ZipFile(tijdelijk) as z:
                namen = set(z.namelist())
                if "samenvatting.json" not in namen:
                    raise HTTPException(400, "samenvatting.json ontbreekt in de zip")
                doel.mkdir(parents=True, exist_ok=True)
                for naam in RESULTAAT_BESTANDEN:  # alleen bekende namen: geen paden uit de zip
                    if naam in namen:
                        with z.open(naam) as bron, open(doel / naam, "wb") as uit:
                            shutil.copyfileobj(bron, uit)
                samenvatting = json.load(io.TextIOWrapper(z.open("samenvatting.json"), encoding="utf-8"))
        except zipfile.BadZipFile:
            raise HTTPException(400, "Geen geldige zip")
        finally:
            tijdelijk.unlink(missing_ok=True)
        if job["instellingen"].get("soort") == VOORANNOTEREN:
            samenvatting = {k: v for k, v in samenvatting.items() if k != "kaders"} | \
                {"aangevuld": _vul_spelers_in(samenvatting.get("kaders") or {})}
        (cfg.data_map / f"korfbal-dataset-{job_id}.zip").unlink(missing_ok=True)
        db.job_klaar(job_id, samenvatting)
        if not job["instellingen"].get("ploegen") and (doel / "spelers.csv").exists():
            try:
                maak_selecties_uit_analyse(job_id)
            except Exception:  # een mislukte voorinvulling mag het resultaat niet blokkeren
                log.exception("Ploegen automatisch aanmaken mislukt voor analyse %s", job_id)
        return {"ok": True}

    def _vul_spelers_in(gevonden: dict, min_zekerheid: float = 0.5) -> int:
        """Zet gevonden spelers in de annotaties die er nog geen hebben. Zulke beelden gaan terug
        naar "te doen", zodat je ze nog even nakijkt (publiek of scheidsrechter weghalen)."""
        aangevuld = 0
        for sleutel, kaders in gevonden.items():
            try:
                a = db.annotatie(int(sleutel))
            except ValueError:
                continue
            if not a or any(k["klasse"] == "speler" for k in a["kaders"]):
                continue
            nieuw = [{"klasse": "speler", "x1": k[0], "y1": k[1], "x2": k[2], "y2": k[3]}
                     for k in kaders if len(k) >= 4 and (len(k) < 5 or k[4] >= min_zekerheid)]
            if not nieuw:
                continue
            db.zet_annotatie(a["id"], a["kaders"] + nieuw, "nieuw" if a["status"] == "klaar" else a["status"])
            aangevuld += 1
        return aangevuld

    @app.post("/api/worker/jobs/{job_id}/fail", dependencies=[Depends(alleen_worker)])
    def worker_fout(job_id: int, f: Fout):
        db.job_fout(job_id, f.fout)
        return {"ok": True}

    return app


def main() -> None:
    import argparse

    import uvicorn

    p = argparse.ArgumentParser(description="Korfbal tracker: server op de Pi")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--poort", type=int, default=8010, help="Standaard 8010 (8000 is al van werkmaat-buddy)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Keep-alive ruim langer dan de worker verbindingen vasthoudt (2 s), zodat de Pi nooit een
    # verbinding sluit die de worker net wil hergebruiken ("Connection reset by peer").
    uvicorn.run(maak_app(Config.uit_omgeving()), host=args.host, port=args.poort, timeout_keep_alive=75)


if __name__ == "__main__":
    main()
