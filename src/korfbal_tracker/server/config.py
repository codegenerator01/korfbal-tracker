"""Instellingen van de Pi-server, uit omgevingsvariabelen (zie deploy/pi/korfbal.env.voorbeeld)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    data_map: Path
    """Map op de USB-SSD waar video's, resultaten en de database staan."""
    worker_token: str
    """Gedeeld geheim tussen Pi en GPU-worker."""
    gpu_mac: str | None = None
    """MAC-adres van de GPU-pc voor wake-on-LAN. Leeg = niet wekken."""
    wol_broadcast: str = "192.168.1.255"
    wol_poorten: tuple[int, ...] = (9, 7)
    wek_interval_s: float = 180.0
    """Hoe vaak de Pi opnieuw een wekpakket stuurt zolang er werk ligt en de worker zich niet meldt."""
    direct_wekken_na_s: float = 20.0
    """Een nieuwe analyse wekt direct, als het laatste wekpakket langer dan dit geleden is."""
    worker_stil_na_s: float = 60.0
    """Na zoveel seconden zonder heartbeat geldt de worker als 'slaapt' (zelfde grens als werkmaat-buddy)."""
    job_verlopen_na_s: float = 1200.0
    """Een lopende analyse zonder voortgangsbericht in 20 minuten gaat terug in de wachtrij."""
    max_pogingen: int = 3
    """Na zoveel keer verlopen wordt een analyse op 'fout' gezet in plaats van opnieuw geprobeerd."""

    @property
    def video_map(self) -> Path:
        return self.data_map / "videos"

    @property
    def resultaat_map(self) -> Path:
        return self.data_map / "resultaten"

    @property
    def annotatie_map(self) -> Path:
        return self.data_map / "annotaties"

    @property
    def database(self) -> Path:
        return self.data_map / "korfbal.db"

    def maak_mappen(self) -> None:
        for m in (self.data_map, self.video_map, self.resultaat_map, self.annotatie_map):
            m.mkdir(parents=True, exist_ok=True)

    @classmethod
    def uit_omgeving(cls) -> "Config":
        token = os.environ.get("KORFBAL_WORKER_TOKEN", "")
        if not token:
            raise SystemExit("Zet KORFBAL_WORKER_TOKEN (een lang willekeurig wachtwoord, gelijk op Pi en GPU-pc).")
        return cls(
            data_map=Path(os.environ.get("KORFBAL_DATA_MAP", "/mnt/ssd/korfbal")),
            worker_token=token,
            gpu_mac=os.environ.get("KORFBAL_GPU_MAC") or None,
            wol_broadcast=os.environ.get("KORFBAL_WOL_BROADCAST", "192.168.1.255"),
        )
