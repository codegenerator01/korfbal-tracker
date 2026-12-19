"""Wedstrijdvideo's downloaden van YouTube (of een andere site die yt-dlp ondersteunt).

Gebruik dit alleen voor video's die je mag downloaden, zoals opnames van je eigen
club of video's waarvoor de eigenaar toestemming geeft.

YouTube verandert regelmatig iets, waardoor downloads met "HTTP Error 403: Forbidden"
mislukken. Drie dingen helpen daartegen:
- yt-dlp up-to-date houden (op de Pi doet een wekelijkse cronjob dat);
- een JavaScript-runtime (deno), die yt-dlp nodig heeft om YouTube-links te ontcijferen.
  Die komt mee via het pip-pakket ``deno``; we geven het pad expliciet door, omdat de
  systemd-service de map van de virtuele omgeving niet in zijn PATH heeft;
- bij een 403 opnieuw proberen met een ander YouTube-'client'-profiel.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

Voortgang = Callable[[float, str], None]

log = logging.getLogger("korfbal.download")

# 1080p is ruim genoeg; hoger maakt de analyse alleen trager. Liefst mp4 met H.264, zodat OpenCV het leest.
# Alleen beeld, geen geluid: dan hoeft yt-dlp niets samen te voegen en is FFmpeg niet nodig.
STANDAARD_FORMAAT = (
    "bestvideo[height<=1080][ext=mp4][vcodec^=avc1]/"
    "bestvideo[height<=1080][ext=mp4]/"
    "best[height<=1080][ext=mp4]/"
    "bestvideo[height<=1080]/best[height<=1080]"
)

# Bij een 403 proberen we achtereenvolgens deze YouTube-clients (None = de standaardkeuze van yt-dlp).
CLIENT_POGINGEN: list[list[str] | None] = [None, ["tv", "web_safari"], ["android"], ["web_embedded"]]


def js_runtimes() -> dict:
    """Het pad naar deno uit het pip-pakket, als dat geïnstalleerd is."""
    try:
        import deno

        return {"deno": {"path": deno.find_deno_bin()}}
    except Exception:  # geen deno-pakket: yt-dlp zoekt zelf in PATH
        return {}


def _tekst(d: dict) -> str:
    delen = []
    if d.get("speed"):
        delen.append(f"{d['speed'] / 1024**2:.1f} MB/s".replace(".", ","))
    if d.get("eta") is not None:
        m, s = divmod(int(d["eta"]), 60)
        delen.append(f"nog {m}:{s:02d}")
    return " · ".join(delen)


def _haak(voortgang: Voortgang, interval_s: float = 1.0):
    """Zet yt-dlp-voortgang om naar (fractie, tekst), hooguit eens per seconde."""
    laatst = [0.0]

    def haak(d: dict) -> None:
        if d.get("status") == "finished":
            voortgang(1.0, "afronden")
            return
        if d.get("status") != "downloading" or time.monotonic() - laatst[0] < interval_s:
            return
        laatst[0] = time.monotonic()
        totaal = d.get("total_bytes") or d.get("total_bytes_estimate")
        fractie = d.get("downloaded_bytes", 0) / totaal if totaal else 0.0
        voortgang(min(fractie, 1.0), _tekst(d))

    return haak


def _opties(map_: Path, max_hoogte: int, clients: list[str] | None, voortgang: Voortgang | None = None) -> dict:
    opties = {
        "format": STANDAARD_FORMAAT.replace("1080", str(max_hoogte)),
        "outtmpl": str(map_ / "%(upload_date>%Y-%m-%d)s %(title).80B [%(id)s].%(ext)s"),
        "noplaylist": True,
        "retries": 5,
        "fragment_retries": 10,
        "quiet": True,
        "no_warnings": False,
    }
    runtimes = js_runtimes()
    if runtimes:
        opties["js_runtimes"] = runtimes
    if voortgang:
        opties["progress_hooks"] = [_haak(voortgang)]
    if clients:
        opties["extractor_args"] = {"youtube": {"player_client": clients}}
    return opties


def download(url: str, map_: Path = Path("data/videos"), max_hoogte: int = 1080,
             voortgang: Voortgang | None = None) -> Path:
    """Downloadt één video en geeft het pad van het bestand terug."""
    try:
        import yt_dlp
        from yt_dlp.utils import DownloadError
    except ImportError as e:  # pragma: no cover
        raise SystemExit("yt-dlp ontbreekt. Installeer opnieuw met: pip install -e .") from e

    map_ = Path(map_)
    map_.mkdir(parents=True, exist_ok=True)
    laatste_fout: Exception | None = None
    for clients in CLIENT_POGINGEN:
        try:
            with yt_dlp.YoutubeDL(_opties(map_, max_hoogte, clients, voortgang)) as ydl:
                info = ydl.extract_info(url, download=True)
                return Path(ydl.prepare_filename(info))
        except DownloadError as e:
            laatste_fout = e
            if "403" not in str(e) and "Requested format is not available" not in str(e):
                raise
            log.warning("Download met client %s mislukt (%s), volgende proberen", clients or "standaard", e)
    raise RuntimeError(
        f"{laatste_fout}. YouTube blokkeert deze download. Werk yt-dlp bij op de Pi: "
        ".venv/bin/pip install -U \"yt-dlp[default,deno]\" en herstart korfbal-server."
    )
