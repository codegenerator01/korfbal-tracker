from pathlib import Path

import pytest
import yt_dlp
from yt_dlp.utils import DownloadError

from korfbal_tracker import download as dl


class NepYDL:
    pogingen: list = []
    falen_tot = 0

    def __init__(self, opties):
        self.opties = opties

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def extract_info(self, url, download):
        NepYDL.pogingen.append(self.opties.get("extractor_args"))
        if len(NepYDL.pogingen) <= NepYDL.falen_tot:
            raise DownloadError("ERROR: unable to download video data: HTTP Error 403: Forbidden")
        return {"id": "abc"}

    def prepare_filename(self, info):
        return str(Path(self.opties["outtmpl"]).parent / "video.mp4")


@pytest.fixture
def nep(monkeypatch):
    NepYDL.pogingen = []
    monkeypatch.setattr(yt_dlp, "YoutubeDL", NepYDL)
    return NepYDL


def test_403_probeert_andere_clients(nep, tmp_path):
    nep.falen_tot = 2
    pad = dl.download("https://youtu.be/abc", tmp_path)
    assert pad.name == "video.mp4"
    assert nep.pogingen[0] is None
    assert nep.pogingen[2] == {"youtube": {"player_client": ["android"]}}


def test_blijvende_403_geeft_duidelijke_melding(nep, tmp_path):
    nep.falen_tot = 99
    with pytest.raises(RuntimeError, match="Werk yt-dlp bij"):
        dl.download("https://youtu.be/abc", tmp_path)
    assert len(nep.pogingen) == len(dl.CLIENT_POGINGEN)


def test_andere_fout_wordt_niet_herhaald(nep, tmp_path, monkeypatch):
    def privé(self, url, download):
        NepYDL.pogingen.append(1)
        raise DownloadError("ERROR: Private video")

    monkeypatch.setattr(NepYDL, "extract_info", privé)
    with pytest.raises(DownloadError):
        dl.download("https://youtu.be/abc", tmp_path)
    assert len(nep.pogingen) == 1


def test_deno_pad_wordt_doorgegeven():
    runtimes = dl.js_runtimes()
    if runtimes:
        assert Path(runtimes["deno"]["path"]).exists()


def test_voortgang_uit_yt_dlp():
    gemeld = []
    haak = dl._haak(lambda f, t: gemeld.append((f, t)), interval_s=0)
    haak({"status": "downloading", "downloaded_bytes": 25, "total_bytes": 100, "speed": 2 * 1024**2, "eta": 75})
    haak({"status": "downloading", "downloaded_bytes": 50, "total_bytes_estimate": 100})
    haak({"status": "finished"})
    assert gemeld[0] == (0.25, "2,0 MB/s · nog 1:15")
    assert gemeld[1][0] == 0.5
    assert gemeld[-1][0] == 1.0
