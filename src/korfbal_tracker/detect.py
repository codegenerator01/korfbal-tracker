"""Spelers en bal detecteren met RF-DETR.

In fase 0 gebruiken we het standaard COCO-model van RF-DETR. Dat kent de klassen
"person" en "sports ball". In fase 1 vervangen we het door een model dat op
korfbalbeelden is getraind (speler, bal, korf, rugnummer).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import supervision as sv

log = logging.getLogger("korfbal.detect")

PERSOON = "person"
BAL = "sports ball"

MODELLEN = ("nano", "small", "medium", "large")


class Detector(Protocol):
    """Alles wat per beeld spelers en bal teruggeeft (zo kunnen tests een nep-detector gebruiken).

    Een detector mag ook ``batch(frames)`` hebben: dan stuurt de pijplijn meerdere beelden
    tegelijk naar de GPU, wat veel sneller is dan één voor één.
    """

    def __call__(self, frame: np.ndarray) -> "FrameDetecties": ...


def detecteer_batch(detector: Detector, frames: list[np.ndarray]) -> list["FrameDetecties"]:
    batch = getattr(detector, "batch", None)
    return batch(frames) if batch else [detector(f) for f in frames]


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
        fp16: bool = True,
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
        self.fp16 = fp16
        self.gpu_voorbewerking = True

    def _precisie(self):
        """Rekent op de GPU in half precision (FP16): ongeveer twee keer zo snel, nauwelijks minder nauwkeurig."""
        import contextlib

        import torch

        if self.fp16 and torch.cuda.is_available():
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def batch(self, frames: list[np.ndarray]) -> list[FrameDetecties]:
        if not frames:
            return []
        drempel = min(self.drempel_speler, self.drempel_bal)
        invoer = self._naar_gpu(frames) if self.gpu_voorbewerking else None
        if invoer is None:
            # supervision leest beelden als BGR (OpenCV), RF-DETR verwacht RGB.
            invoer = [f[:, :, ::-1].copy() for f in frames]
        try:
            with self._precisie():
                uitkomst = self.model.predict(invoer, threshold=drempel, include_source_image=False)
        except RuntimeError:
            if not self.fp16:
                raise
            self.fp16 = False  # FP16 niet ondersteund: terug naar gewone precisie
            uitkomst = self.model.predict(invoer, threshold=drempel, include_source_image=False)
        if not isinstance(uitkomst, list):
            uitkomst = [uitkomst]
        return [self._splits(d) for d in uitkomst]

    def _naar_gpu(self, frames: list[np.ndarray]):
        """Zet de beelden als uint8 op de GPU en rekent daar om naar RGB en 0..1.

        Anders doet RF-DETR die omzetting op de processor, voor elk beeld op volle grootte
        (1080p = 25 MB aan floats per beeld). Dat hield de GPU op ~40%.
        """
        try:
            import torch

            if not torch.cuda.is_available():
                self.gpu_voorbewerking = False
                return None
            blok = torch.from_numpy(np.stack(frames)).pin_memory().to("cuda", non_blocking=True)
            rgb = blok[..., [2, 1, 0]].permute(0, 3, 1, 2).float().div_(255.0)
            return list(rgb.unbind(0))
        except Exception:  # pragma: no cover - alleen op een GPU-pc
            log.exception("Voorbewerking op de GPU mislukt, terug naar de processor")
            self.gpu_voorbewerking = False
            return None

    def __call__(self, frame: np.ndarray) -> FrameDetecties:
        return self.batch([frame])[0]

    def _splits(self, alles: sv.Detections) -> FrameDetecties:
        spelers = _filter_op_naam(alles, PERSOON)
        spelers = spelers[spelers.confidence >= self.drempel_speler]

        ballen = _filter_op_naam(alles, BAL)
        ballen = ballen[ballen.confidence >= self.drempel_bal]
        if len(ballen) > 1:
            # Er is maar één bal: houd de zekerste detectie.
            ballen = ballen[[int(np.argmax(ballen.confidence))]]
        return FrameDetecties(spelers=spelers, bal=ballen)
