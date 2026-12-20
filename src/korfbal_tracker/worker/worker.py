"""GPU-worker: draait op de Ubuntu-pc met de RTX 4060.

Werkt volgens hetzelfde pull-patroon als de gpu-worker van werkmaat-buddy:
- elke paar seconden vraagt de worker de Pi om werk (``POST /api/worker/next``);
- zolang een analyse loopt, staat er een busy-bestand, zodat autosuspend de pc wakker houdt;
- daarna stuurt hij het resultaat als zip terug en wordt de pc vanzelf weer stil, waarna
  autosuspend hem na 30 seconden laat slapen.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Callable

import httpx
import numpy as np

from .. import __version__

log = logging.getLogger("korfbal.worker")

AnalyseFunctie = Callable[[Path, Path, dict, Callable[[float, str], None]], dict]


class Afgebroken(Exception):
    """De Pi wil deze analyse niet meer (verlopen of opnieuw ingepland)."""


TIJDELIJKE_STATUS = {502, 503, 504}


def met_herhaling(doe: Callable[[], httpx.Response], pogingen: int = 5, wacht_s: float = 1.0,
                  max_wacht_s: float = 30.0, slaap: Callable[[float], None] = time.sleep) -> httpx.Response:
    """Voert een verzoek uit en probeert het opnieuw bij netwerkfouten of een tijdelijke serverfout.

    Een gesloten keep-alive-verbinding ("Connection reset by peer") of een Pi die even herstart
    mag een analyse van een uur niet laten mislukken.
    """
    for poging in range(1, pogingen + 1):
        try:
            r = doe()
            if r.status_code not in TIJDELIJKE_STATUS or poging == pogingen:
                return r
            reden = f"HTTP {r.status_code}"
        except httpx.TransportError as e:
            if poging == pogingen:
                raise
            reden = f"{type(e).__name__}: {e}"
        wacht = min(wacht_s * 2 ** (poging - 1), max_wacht_s)
        log.warning("Verzoek mislukt (%s), poging %d van %d, opnieuw over %.0f s", reden, poging, pogingen, wacht)
        slaap(wacht)
    raise AssertionError("onbereikbaar")


def standaard_analyse(video: Path, uit_map: Path, inst: dict, voortgang: Callable[[float, str], None]) -> dict:
    """Draait de korfbal-pijplijn (fase 0) op de GPU."""
    from dataclasses import asdict

    from ..pipeline import Instellingen, analyseer

    detector = _detector(inst.get("model", "medium"))
    eigen = getattr(detector, "kent_korf", False)
    instellingen = Instellingen(start_s=float(inst.get("start") or 0), eind_s=inst.get("eind"),
                                stap=int(inst.get("stap") or 1),
                                batch_grootte=int(os.environ.get("KORFBAL_BATCH", "8")),
                                toegestane_nummers=inst.get("toegestane_nummers") or None,
                                tracker=os.environ.get("KORFBAL_TRACKER", "bytetrack"))
    # Kent ons eigen model de korf al, dan is het (trage, onbetrouwbare) zero-shot model niet nodig.
    korf = _korf_detector() if inst.get("korf", False) and not eigen else None
    lezer = _nummer_lezer() if inst.get("rugnummers", True) else None
    return asdict(analyseer(video, uit_map, detector, instellingen, voortgang, korf_detector=korf,
                            nummer_lezer=lezer))


def standaard_training(dataset: Path, uit_map: Path, inst: dict, voortgang: Callable[[float, str], None]) -> dict:
    """Traint het eigen model op de GPU-pc en zet het klaar voor de volgende analyses."""
    from ..train import train

    import threading

    begin = time.time()
    info: dict = {}
    laatst = {"fractie": 0.0, "tekst": "trainen", "tijd": time.time()}
    stop = threading.Event()
    gestopt: list[BaseException] = []

    def per_epoch(fractie: float, tekst: str) -> None:
        if gestopt:
            raise gestopt[0]
        laatst.update(fractie=fractie, tekst=tekst, tijd=time.time())
        voortgang(fractie, tekst)

    def wakker_houden() -> None:
        # Ook zonder epoch-meldingen (eerste epoch, gewichten downloaden) moet de Pi blijven horen
        # dat we leven; anders zet hij de training na 20 minuten opnieuw in de wachtrij.
        while not stop.wait(30):
            if time.time() - laatst["tijd"] >= 30:
                minuten = round((time.time() - begin) / 60)
                try:
                    voortgang(laatst["fractie"], f"{laatst['tekst']} · {minuten} min bezig")
                except Afgebroken as e:
                    gestopt.append(e)  # stoppen bij de volgende epoch

    tikker = threading.Thread(target=wakker_houden, daemon=True)
    tikker.start()
    try:
        beste = train(dataset, model=inst.get("model", "medium"), epochs=int(inst.get("epochs", 60)),
                      werk_map=uit_map.parent.parent / "training", busy=None, voortgang=per_epoch, info=info)
    finally:
        stop.set()
    return {"soort": "training", "model": inst.get("model", "medium"), "epochs": int(inst.get("epochs", 60)),
            "beelden": inst.get("beelden"), "checkpoint": beste.name, "duur_s": round(time.time() - begin), **info}


_DETECTORS: dict = {}
_KORF: list = []
_LEZER: list = []


def _nummer_lezer():
    """EasyOCR-rugnummerlezer, één keer geladen. Lukt laden niet, dan gaat de analyse zonder nummers door."""
    if not _LEZER:
        try:
            from ..rugnummer import RugnummerLezer

            _LEZER.append(RugnummerLezer())
        except Exception:
            log.exception("Rugnummerlezer laden mislukt, analyse gaat door zonder rugnummers")
            _LEZER.append(None)
    return _LEZER[0]


def _korf_detector():
    """Zero-shot korfdetector, één keer geladen. Lukt laden niet, dan gaat de analyse zonder korf door."""
    if not _KORF:
        try:
            from ..korf import STANDAARD_MODEL, KorfDetector

            _KORF.append(KorfDetector(os.environ.get("KORFBAL_KORF_MODEL", STANDAARD_MODEL)))
        except Exception:
            log.exception("Korfmodel laden mislukt, analyse gaat door zonder korf")
            _KORF.append(None)
    return _KORF[0]


def _detector(model: str):
    """Laadt het model één keer. Staat er een eigen getraind model klaar, dan gaat dat voor:
    voor korf en bal. Spelers komen standaard van het COCO-model (zie GecombineerdeDetector);
    met KORFBAL_EIGEN_SPELERS=1 ook uit het eigen model."""
    from ..detect import GecombineerdeDetector, RFDETRDetector
    from ..train import eigen_model

    eigen = eigen_model()
    alleen_eigen = os.environ.get("KORFBAL_EIGEN_SPELERS") == "1"
    # Met de wijzigtijd erbij: na een nieuwe training laadt de worker vanzelf het nieuwe model.
    sleutel = ("eigen", str(eigen[0]), eigen[1], eigen[0].stat().st_mtime, alleen_eigen, model) if eigen else ("coco", model)
    if sleutel not in _DETECTORS:
        _DETECTORS.clear()
        if eigen:
            log.info("Eigen model gebruiken: %s (%s)%s", eigen[0], eigen[1], "" if alleen_eigen else " + COCO voor spelers")
            eigen_det = RFDETRDetector(eigen[1], checkpoint=str(eigen[0]))
            _DETECTORS[sleutel] = eigen_det if alleen_eigen else GecombineerdeDetector(eigen_det, RFDETRDetector(model))
        else:
            _DETECTORS[sleutel] = RFDETRDetector(model)
    return _DETECTORS[sleutel]


def standaard_voorannoteren(beelden_zip: Path, uit_map: Path, inst: dict,
                            voortgang: Callable[[float, str], None]) -> dict:
    """Zoekt met het standaard COCO-model spelers in annotatiebeelden (om sneller te annoteren)."""
    import cv2

    from ..detect import RFDETRDetector

    det = RFDETRDetector(inst.get("model", "medium"))
    kaders: dict[str, list] = {}
    with zipfile.ZipFile(beelden_zip) as z:
        namen = [n for n in z.namelist() if n.endswith(".jpg")]
        for i, naam in enumerate(namen):
            beeld = cv2.imdecode(np.frombuffer(z.read(naam), np.uint8), cv2.IMREAD_COLOR)
            if beeld is None:
                continue
            spelers = det(beeld).spelers
            kaders[Path(naam).stem] = [[round(float(v), 1) for v in xyxy] + [round(float(c), 3)]
                                       for xyxy, c in zip(spelers.xyxy, spelers.confidence)]
            voortgang((i + 1) / max(len(namen), 1), f"spelers zoeken: beeld {i + 1} van {len(namen)}")
    return {"soort": "voorannoteren", "beelden": len(kaders), "kaders": kaders}


def naar_h264(pad: Path) -> None:
    """Zet de analysevideo om naar H.264, zodat hij in de browser afspeelt. Slaat over zonder FFmpeg."""
    if not pad.exists() or shutil.which("ffmpeg") is None:
        return
    if shutil.which("ffprobe"):
        codec = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=codec_name", "-of", "csv=p=0", str(pad)], capture_output=True, text=True)
        if codec.stdout.strip() == "h264":
            return  # de pijplijn schreef al H.264 (via FFmpeg of NVENC): niet nog eens omzetten
    tijdelijk = pad.with_name(pad.stem + ".h264.mp4")
    r = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(pad), "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tijdelijk)],
        capture_output=True, text=True,
    )
    if r.returncode == 0:
        tijdelijk.replace(pad)
    else:
        log.warning("FFmpeg mislukt, originele video blijft: %s", r.stderr.strip()[:300])
        tijdelijk.unlink(missing_ok=True)


def gpu_naam() -> str | None:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=5)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def _model_info() -> dict | None:
    try:
        from ..train import model_info

        return model_info()
    except Exception:  # noqa: BLE001 - de heartbeat mag hier nooit op stuklopen
        return None


class Worker:
    def __init__(
        self,
        pi_url: str,
        token: str,
        werk_map: Path,
        busy_bestand: Path | None = Path("/var/lib/korfbal-worker/busy"),
        analyse: AnalyseFunctie = standaard_analyse,
        training: AnalyseFunctie = standaard_training,
        voorannoteren: AnalyseFunctie = standaard_voorannoteren,
        client: httpx.Client | None = None,
        naam: str | None = None,
        voortgang_interval_s: float = 10.0,
        heartbeat_interval_s: float = 20.0,
    ) -> None:
        # Keep-alive korter dan die van uvicorn op de Pi (5 s), zodat we geen verbinding hergebruiken
        # die de Pi net heeft gesloten. retries=3 herhaalt mislukte verbindingspogingen.
        self.http = client or httpx.Client(
            base_url=pi_url.rstrip("/"),
            timeout=httpx.Timeout(60, connect=10),
            limits=httpx.Limits(keepalive_expiry=2.0),
            transport=httpx.HTTPTransport(retries=3),
        )
        self.slaap = time.sleep
        self.http.headers["Authorization"] = f"Bearer {token}"
        self.werk_map = Path(werk_map)
        self.busy_bestand = busy_bestand
        self.analyse = analyse
        self.training = training
        self.voorannoteren = voorannoteren
        self.naam = naam or socket.gethostname()
        self.voortgang_interval_s = voortgang_interval_s
        self.heartbeat_interval_s = heartbeat_interval_s
        self._laatste_heartbeat = 0.0
        self._gpu = gpu_naam()

    # --- communicatie met de Pi ---

    def heartbeat(self, forceer: bool = False) -> None:
        if not forceer and time.time() - self._laatste_heartbeat < self.heartbeat_interval_s:
            return
        r = met_herhaling(lambda: self.http.post(
            "/api/worker/heartbeat", json={"naam": self.naam, "gpu": self._gpu, "versie": __version__,
                                           "eigen_model": _model_info()}), slaap=self.slaap)
        r.raise_for_status()
        self._laatste_heartbeat = time.time()
        try:
            bekend = r.json().get("videos")
        except ValueError:
            bekend = None
        if bekend is not None:
            self._ruim_cache_op(set(bekend))

    def _ruim_cache_op(self, bekend: set[str]) -> None:
        """Verwijdert kopieën van video's die op de Pi niet meer bestaan."""
        cache = self.werk_map / "videos"
        if not cache.is_dir():
            return
        for pad in cache.iterdir():
            naam = pad.name.removesuffix(".deel")
            if pad.is_file() and naam not in bekend:
                log.info("Video %s bestaat niet meer op de Pi, kopie verwijderd", pad.name)
                pad.unlink(missing_ok=True)

    def _haal_video(self, job: dict, pogingen: int = 5) -> Path:
        for poging in range(1, pogingen + 1):
            try:
                return self._haal_video_eenmaal(job)
            except httpx.TransportError as e:
                if poging == pogingen:
                    raise
                log.warning("Video ophalen mislukt (%s), poging %d van %d", e, poging, pogingen)
                self.slaap(min(2 ** poging, 30))
        raise AssertionError("onbereikbaar")

    def _haal_video_eenmaal(self, job: dict) -> Path:
        cache = self.werk_map / "videos"
        cache.mkdir(parents=True, exist_ok=True)
        pad = cache / Path(job["video_naam"]).name
        with self.http.stream("GET", f"/api/worker/jobs/{job['id']}/video") as r:
            r.raise_for_status()
            lengte = int(r.headers.get("content-length") or -1)
            if pad.exists() and pad.stat().st_size == lengte:
                return pad  # al eerder opgehaald
            tijdelijk = pad.with_suffix(pad.suffix + ".deel")
            with open(tijdelijk, "wb") as f:
                for stuk in r.iter_bytes(8 * 1024 * 1024):
                    f.write(stuk)
            tijdelijk.replace(pad)
        return pad

    def _haal_dataset(self, job_id: int, naam: str = "dataset.zip") -> Path:
        map_ = self.werk_map / "training"
        map_.mkdir(parents=True, exist_ok=True)
        pad = map_ / f"{Path(naam).stem}-{job_id}.zip"
        r = met_herhaling(lambda: self.http.get(f"/api/worker/jobs/{job_id}/{naam}", timeout=600), slaap=self.slaap)
        r.raise_for_status()
        pad.write_bytes(r.content)
        return pad

    def _meld(self, job_id: int, fractie: float, stap: str) -> None:
        """Meldt voortgang aan de Pi. Alleen 409 (Pi wil de analyse niet meer) stopt de analyse."""
        try:
            r = met_herhaling(lambda: self.http.post(
                f"/api/worker/jobs/{job_id}/progress", json={"voortgang": fractie, "stap": stap}),
                pogingen=3, slaap=self.slaap)
        except httpx.HTTPError as e:
            # Een gemiste voortgangsmelding is geen reden om te stoppen: de analyse gaat door.
            log.warning("Voortgang melden mislukt, analyse gaat door: %s", e)
            return
        if r.status_code == 409:
            raise Afgebroken()
        if r.is_error:
            log.warning("Voortgang melden gaf HTTP %s, analyse gaat door", r.status_code)

    def _voortgang_melder(self, job_id: int) -> Callable[[float, str], None]:
        laatst = [0.0]

        def meld(fractie: float, stap: str) -> None:
            if time.time() - laatst[0] < self.voortgang_interval_s:
                return
            laatst[0] = time.time()
            self._meld(job_id, fractie, stap)

        return meld

    @staticmethod
    def _zip(map_: Path) -> Path:
        pad = map_.with_suffix(".zip")
        with zipfile.ZipFile(pad, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for naam in ("analyse.mp4", "detecties.csv", "balbezit.csv", "korven.csv", "rugnummers.csv", "spelers.csv", "samenvatting.json"):
                if (map_ / naam).exists():
                    # mp4 comprimeert toch niet; de CSV wel
                    z.write(map_ / naam, naam, compress_type=zipfile.ZIP_STORED if naam.endswith(".mp4") else None)
        return pad

    @staticmethod
    def _lees_in_stukken(pad: Path):
        with open(pad, "rb") as f:
            while stuk := f.read(8 * 1024 * 1024):
                yield stuk

    # --- werk ---

    def _bezig(self, aan: bool) -> None:
        if self.busy_bestand is None:
            return
        if aan:
            self.busy_bestand.parent.mkdir(parents=True, exist_ok=True)
            self.busy_bestand.touch()
        else:
            self.busy_bestand.unlink(missing_ok=True)

    def ronde(self) -> bool:
        """Vraagt één keer om werk en voert het uit. Geeft True als er een analyse was."""
        self.heartbeat()
        r = met_herhaling(lambda: self.http.post("/api/worker/next"), slaap=self.slaap)
        r.raise_for_status()
        job = r.json().get("job")
        if not job:
            return False

        job_id = job["id"]
        log.info("Taak %s gestart (%s)", job_id, (job.get("instellingen") or {}).get("soort", "analyse"))
        self._bezig(True)
        uit_map = self.werk_map / "resultaten" / str(job_id)
        try:
            melder = self._voortgang_melder(job_id)
            inst = job.get("instellingen") or {}
            if uit_map.exists():
                shutil.rmtree(uit_map)
            if inst.get("soort") in ("training", "voorannoteren"):
                melder(0.0, "beelden ophalen")
                training = inst["soort"] == "training"
                dataset = self._haal_dataset(job_id, "dataset.zip" if training else "beelden.zip")
                samenvatting = (self.training if training else self.voorannoteren)(dataset, uit_map, inst, melder)
                uit_map.mkdir(parents=True, exist_ok=True)
                (uit_map / "samenvatting.json").write_text(json.dumps(samenvatting))
                dataset.unlink(missing_ok=True)
                self._meld(job_id, 0.99, "model klaargezet" if training else "klaar")
            else:
                melder(0.0, "video ophalen")
                video = self._haal_video(job)
                samenvatting = self.analyse(video, uit_map, inst, melder)
                self._meld(job_id, 0.99, "video omzetten en terugsturen")
                naar_h264(uit_map / "analyse.mp4")
            zip_pad = self._zip(uit_map)
            # Het resultaat is het waardevolst: vaker en langer opnieuw proberen.
            r = met_herhaling(lambda: self.http.post(
                f"/api/worker/jobs/{job_id}/result", content=self._lees_in_stukken(zip_pad),
                headers={"Content-Type": "application/zip"}, timeout=600), pogingen=8, slaap=self.slaap)
            if r.status_code == 409:
                raise Afgebroken()
            r.raise_for_status()
            log.info("Analyse %s klaar: %s", job_id, samenvatting)
            shutil.rmtree(uit_map, ignore_errors=True)
            zip_pad.unlink(missing_ok=True)
        except Afgebroken:
            log.warning("Analyse %s afgebroken door de Pi", job_id)
        except Exception as e:
            log.exception("Analyse %s mislukt", job_id)
            try:
                met_herhaling(lambda: self.http.post(
                    f"/api/worker/jobs/{job_id}/fail", json={"fout": f"{type(e).__name__}: {e}"}), slaap=self.slaap)
            except httpx.HTTPError:
                pass
        finally:
            self._bezig(False)
        return True

    def draai(self, poll_s: float = 3.0) -> None:
        log.info("Worker %s gestart (GPU: %s)", self.naam, self._gpu)
        while True:
            try:
                if not self.ronde():
                    time.sleep(poll_s)
            except httpx.HTTPError as e:
                log.warning("Pi niet bereikbaar: %s", e)
                time.sleep(max(poll_s, 10))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    pi = os.environ.get("KORFBAL_PI_URL", "http://192.168.1.158:8010")
    token = os.environ.get("KORFBAL_WORKER_TOKEN")
    if not token:
        raise SystemExit("Zet KORFBAL_WORKER_TOKEN (zelfde waarde als op de Pi).")
    werk = Path(os.environ.get("KORFBAL_WERK_MAP", "/var/lib/korfbal-worker"))
    busy = Path(os.environ.get("KORFBAL_BUSY_BESTAND", "/var/lib/korfbal-worker/busy"))
    Worker(pi, token, werk, busy).draai()


if __name__ == "__main__":
    main()
