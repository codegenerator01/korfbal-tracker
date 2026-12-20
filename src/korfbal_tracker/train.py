"""Eigen RF-DETR-model trainen op de geannoteerde korfbalbeelden (korf, bal, speler).

Gebruik op de GPU-pc, met de dataset die de webapp exporteert:

    sudo /opt/korfbal-worker/venv/bin/korfbal train korfbal-dataset.zip

Tijdens het trainen blijft de pc wakker (busy-bestand) en na afloop staat het model op de
plek waar de worker het automatisch oppikt. Makkelijker: de knop "Start training" in de
webapp; dan doet de worker dit zelf.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

MODEL_MAP = Path(os.environ.get("KORFBAL_MODEL_MAP", "/var/lib/korfbal-worker/modellen"))
MODEL_BESTAND = "korfbal.pth"
INFO_BESTAND = "korfbal.json"


def eigen_model() -> tuple[Path, str] | None:
    """Het geïnstalleerde eigen model (pad, modelgrootte), of None. KORFBAL_CHECKPOINT gaat voor."""
    pad = os.environ.get("KORFBAL_CHECKPOINT")
    if pad:
        return Path(pad), os.environ.get("KORFBAL_CHECKPOINT_MODEL", "medium")
    model = MODEL_MAP / MODEL_BESTAND
    if not model.exists():
        return None
    try:
        info = json.loads((MODEL_MAP / INFO_BESTAND).read_text())
    except (OSError, ValueError):
        info = {}
    return model, info.get("model", "medium")


@contextmanager
def _volg_training(epochs: int, voortgang, info: dict):
    """Meldt de voortgang van RF-DETR's training (PyTorch Lightning) na elke epoch.

    RF-DETR biedt daar geen eigen haakje voor; we voegen een Lightning-callback toe door
    ``rfdetr.training.build_trainer`` tijdelijk te omhullen. Lukt dat niet (andere versie), dan
    traint hij gewoon, zonder voortgang per epoch.
    """
    if voortgang is None:
        yield
        return
    try:
        import rfdetr.training as rt
        from pytorch_lightning import Callback
    except Exception:  # noqa: BLE001
        yield
        return

    class Voortgang(Callback):
        def on_train_epoch_end(self, trainer, pl_module) -> None:
            epoch = int(trainer.current_epoch) + 1
            m = trainer.callback_metrics
            for sleutel, naam in (("val/mAP_50_95", "map50_95"), ("val/mAP_50", "map50")):
                if sleutel in m:
                    info[naam] = round(float(m[sleutel]), 3)
            info["epoch"] = epoch
            extra = f" · mAP50 {info['map50']:.2f}" if "map50" in info else ""
            voortgang(min(epoch / epochs, 0.99), f"trainen: epoch {epoch} van {epochs}{extra}")

    origineel = getattr(rt, "build_trainer", None)
    if origineel is None:
        yield
        return

    def build_trainer(*args, **kwargs):
        kwargs["extra_callbacks"] = [*kwargs.get("extra_callbacks", ()), Voortgang()]
        return origineel(*args, **kwargs)

    rt.build_trainer = build_trainer
    try:
        yield
    finally:
        rt.build_trainer = origineel


def model_info() -> dict | None:
    """Gegevens van het geïnstalleerde eigen model (voor de webapp), of None."""
    if not (MODEL_MAP / MODEL_BESTAND).exists():
        return None
    try:
        return json.loads((MODEL_MAP / INFO_BESTAND).read_text())
    except (OSError, ValueError):
        return {"model": "medium"}


def pak_uit(zip_pad: Path, doel: Path) -> Path:
    if doel.exists():
        shutil.rmtree(doel)
    with zipfile.ZipFile(zip_pad) as z:
        for naam in z.namelist():  # geen paden buiten de doelmap
            if naam.startswith("/") or ".." in Path(naam).parts:
                raise ValueError(f"Onveilig pad in zip: {naam}")
        z.extractall(doel)
    for deel in ("train", "valid", "test"):
        if not (doel / deel / "_annotations.coco.json").exists():
            raise ValueError(f"Dataset mist {deel}/_annotations.coco.json")
    return doel


def train(zip_pad: Path, model: str = "medium", epochs: int = 60, batch: int = 4, werk_map: Path | None = None,
          installeer: bool = True, busy: Path | None = Path("/var/lib/korfbal-worker/busy"),
          voortgang=None, info: dict | None = None) -> Path:
    """Traint en installeert het model. ``voortgang(fractie, tekst)`` wordt na elke epoch
    aangeroepen (mag een uitzondering gooien om te stoppen); ``info`` krijgt de laatste
    meetwaarden (mAP) erbij."""
    import rfdetr

    werk_map = werk_map or Path("/var/lib/korfbal-worker/training")
    werk_map.mkdir(parents=True, exist_ok=True)
    data = pak_uit(zip_pad, werk_map / "dataset")
    uit = werk_map / time.strftime("run-%Y%m%d-%H%M")
    klasse = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall,
              "medium": rfdetr.RFDETRMedium, "large": rfdetr.RFDETRLarge}[model]
    if busy:
        busy.parent.mkdir(parents=True, exist_ok=True)
        busy.write_text("training")  # pc niet in slaap laten vallen
    try:
        m = klasse()
        info = info if info is not None else {}
        with _volg_training(epochs, voortgang, info):
            m.train(dataset_dir=str(data), epochs=epochs, batch_size=batch, grad_accum_steps=max(16 // batch, 1),
                    output_dir=str(uit))
    finally:
        if busy:
            busy.unlink(missing_ok=True)
    beste = uit / "checkpoint_best_total.pth"
    if not beste.exists():
        kandidaten = sorted(uit.glob("checkpoint*.pth"))
        if not kandidaten:
            raise RuntimeError(f"Geen checkpoint gevonden in {uit}")
        beste = kandidaten[-1]
    if installeer:
        MODEL_MAP.mkdir(parents=True, exist_ok=True)
        shutil.copy2(beste, MODEL_MAP / MODEL_BESTAND)
        (MODEL_MAP / INFO_BESTAND).write_text(json.dumps(
            {"model": model, "getraind": time.strftime("%Y-%m-%d %H:%M"), "epochs": epochs, "bron": str(beste),
             **{k: v for k, v in (info or {}).items() if k.startswith("map")}}))
    return beste
