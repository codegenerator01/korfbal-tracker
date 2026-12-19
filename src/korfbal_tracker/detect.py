"""Spelers en bal detecteren met RF-DETR.

In fase 0 gebruiken we het standaard COCO-model van RF-DETR. Dat kent de klassen
"person" en "sports ball". In fase 1 vervangen we het door een model dat op
korfbalbeelden is getraind (speler, bal, korf, rugnummer).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import supervision as sv

PERSOON = "person"
BAL = "sports ball"

MODELLEN = ("nano", "small", "medium", "large")


class Detector(Protocol):
    """Alles wat per beeld spelers en bal teruggeeft (zo kunnen tests een nep-detector gebruiken)."""

    def __call__(self, frame: np.ndarray) -> "FrameDetecties": ...


@dataclass
class FrameDetecties:
    spelers: sv.Detections
    bal: sv.Detections


def _filter_op_naam(detecties: sv.Detections, naam: str) -> sv.Detections:
    namen = detecties.data.get("class_name")
    if namen is None or len(detecties) == 0:
        return detecties[np.zeros(len(detecties), dtype=bool)]
    return detecties[np.asarray(namen) == naam]


class RFDETRDetector:
    """Detecteert personen en de bal met een voorgetraind RF-DETR-model.

    Het model wordt bij de eerste keer automatisch gedownload. Op een pc met een
    NVIDIA-kaart en de CUDA-versie van PyTorch draait het op de GPU.
    """

    def __init__(
        self,
        model: str = "medium",
        drempel_speler: float = 0.4,
        drempel_bal: float = 0.25,
        checkpoint: str | None = None,
    ) -> None:
        import rfdetr

        if model not in MODELLEN:
            raise ValueError(f"Onbekend model '{model}', kies uit {', '.join(MODELLEN)}")
        klasse = {
            "nano": rfdetr.RFDETRNano,
            "small": rfdetr.RFDETRSmall,
            "medium": rfdetr.RFDETRMedium,
            "large": rfdetr.RFDETRLarge,
        }[model]
        kwargs = {"pretrain_weights": checkpoint} if checkpoint else {}
        self.model = klasse(**kwargs)
        self.drempel_speler = drempel_speler
        self.drempel_bal = drempel_bal

    def __call__(self, frame: np.ndarray) -> FrameDetecties:
        # supervision leest beelden als BGR (OpenCV), RF-DETR verwacht RGB.
        rgb = frame[:, :, ::-1].copy()
        drempel = min(self.drempel_speler, self.drempel_bal)
        alles = self.model.predict(rgb, threshold=drempel)

        spelers = _filter_op_naam(alles, PERSOON)
        spelers = spelers[spelers.confidence >= self.drempel_speler]

        ballen = _filter_op_naam(alles, BAL)
        ballen = ballen[ballen.confidence >= self.drempel_bal]
        if len(ballen) > 1:
            # Er is maar één bal: houd de zekerste detectie.
            ballen = ballen[[int(np.argmax(ballen.confidence))]]
        return FrameDetecties(spelers=spelers, bal=ballen)
