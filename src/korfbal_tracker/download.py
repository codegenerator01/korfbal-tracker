"""Wedstrijdvideo's downloaden van YouTube (of een andere site die yt-dlp ondersteunt).

Gebruik dit alleen voor video's die je mag downloaden, zoals opnames van je eigen
club of video's waarvoor de eigenaar toestemming geeft. YouTube staat downloaden
in zijn voorwaarden alleen toe als de video daar zelf een knop voor heeft of als
je toestemming hebt.
"""

from __future__ import annotations

from pathlib import Path

# 1080p is ruim genoeg; hoger maakt de analyse alleen trager. Liefst mp4 met H.264, zodat OpenCV het leest.
# Alleen beeld, geen geluid: dan hoeft yt-dlp niets samen te voegen en is FFmpeg niet nodig.
STANDAARD_FORMAAT = (
    "bestvideo[height<=1080][ext=mp4][vcodec^=avc1]/"
    "bestvideo[height<=1080][ext=mp4]/"
    "best[height<=1080][ext=mp4]"
)


def download(url: str, map_: Path = Path("data/videos"), max_hoogte: int = 1080) -> Path:
    """Downloadt één video en geeft het pad van het mp4-bestand terug."""
    try:
        import yt_dlp
    except ImportError as e:  # pragma: no cover
        raise SystemExit("yt-dlp ontbreekt. Installeer opnieuw met: pip install -e .") from e

    map_ = Path(map_)
    map_.mkdir(parents=True, exist_ok=True)
    formaat = STANDAARD_FORMAAT.replace("1080", str(max_hoogte))
    opties = {
        "format": formaat,
        "outtmpl": str(map_ / "%(upload_date>%Y-%m-%d)s %(title).80B [%(id)s].%(ext)s"),
        "restrictfilenames": False,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(opties) as ydl:
        info = ydl.extract_info(url, download=True)
        pad = Path(ydl.prepare_filename(info))
    return pad
