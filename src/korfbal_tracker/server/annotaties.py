"""Beelden annoteren op de Pi: beelden uit een video halen, kaders vooraf invullen, COCO-export.

Klassen: korf, bal en speler. Spelers (en de bal) vullen we vooraf in uit een eerdere analyse,
zodat je alleen hoeft te verbeteren; de korf teken je zelf.
"""

from __future__ import annotations

import csv
import json
import random
import zipfile
from pathlib import Path

KLASSEN = ("korf", "bal", "speler")


def kies_beelden(totaal: int, aantal: int, start: int = 0, raster: int = 1, seed: int | None = None) -> list[int]:
    """``aantal`` beeldnummers gelijk verspreid over [start, totaal), met een willekeurige verschuiving,
    op een veelvoud van ``raster`` vanaf ``start`` (zodat ze samenvallen met geanalyseerde beelden)."""
    if totaal <= start or aantal <= 0:
        return []
    stap = max((totaal - start) / aantal, 1)
    rng = random.Random(seed)
    uit = set()
    for k in range(aantal):
        nr = int(start + k * stap + rng.random() * stap)
        nr = start + (nr - start) // raster * raster
        if nr < totaal:
            uit.add(nr)
    return sorted(uit)


def haal_beelden(video: Path, beelden: list[int], doel_map: Path) -> dict[int, tuple[str, int, int]]:
    """Slaat de gevraagde beelden op als JPG. Geeft per beeldnummer (bestandsnaam, breedte, hoogte)."""
    import cv2

    doel_map.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    uit: dict[int, tuple[str, int, int]] = {}
    try:
        for nr in beelden:
            cap.set(cv2.CAP_PROP_POS_FRAMES, nr)
            ok, frame = cap.read()
            if not ok:
                continue
            naam = f"{Path(video).stem[:40]}_{nr:07d}.jpg"
            cv2.imwrite(str(doel_map / naam), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            uit[nr] = (naam, frame.shape[1], frame.shape[0])
    finally:
        cap.release()
    return uit


def voorinvulling(detecties_csv: Path, beelden: set[int]) -> dict[int, list[dict]]:
    """Leest spelers en bal voor de gekozen beelden uit detecties.csv van een analyse."""
    uit: dict[int, list[dict]] = {b: [] for b in beelden}
    with open(detecties_csv, newline="", encoding="utf-8") as f:
        for rij in csv.DictReader(f):
            b = int(rij["beeld"])
            if b not in uit:
                continue
            klasse = {"speler": "speler", "bal": "bal"}.get(rij["soort"])
            if klasse:
                uit[b].append({"klasse": klasse, **{k: round(float(rij[k]), 1) for k in ("x1", "y1", "x2", "y2")}})
    return uit


def _deel(annotatie_id: int) -> str:
    r = annotatie_id % 10
    return "test" if r == 0 else "valid" if r == 1 else "train"


def exporteer_coco(annotaties: list[dict], beeld_map: Path, zip_pad: Path) -> dict:
    """Schrijft een RF-DETR-dataset (train/valid/test met _annotations.coco.json) als zip.

    ``annotaties``: rijen met id, bestand, breedte, hoogte en kaders. Geeft tellingen terug.
    """
    delen: dict[str, list[dict]] = {"train": [], "valid": [], "test": []}
    for a in annotaties:
        delen[_deel(a["id"])].append(a)
    # RF-DETR wil in elk deel minstens één beeld.
    for leeg in ("valid", "test"):
        if not delen[leeg] and len(delen["train"]) > 1:
            delen[leeg].append(delen["train"].pop())
    categorieen = [{"id": i, "name": k, "supercategory": "korfbal"} for i, k in enumerate(KLASSEN)]
    tellingen = {k: 0 for k in KLASSEN}
    with zipfile.ZipFile(zip_pad, "w", zipfile.ZIP_STORED) as z:
        for deel, rijen in delen.items():
            images, anns = [], []
            for a in rijen:
                images.append({"id": a["id"], "file_name": a["bestand"], "width": a["breedte"], "height": a["hoogte"]})
                for k in a["kaders"]:
                    if k["klasse"] not in KLASSEN:
                        continue
                    x1, y1 = min(k["x1"], k["x2"]), min(k["y1"], k["y2"])
                    w, h = abs(k["x2"] - k["x1"]), abs(k["y2"] - k["y1"])
                    if w < 2 or h < 2:
                        continue
                    anns.append({"id": len(anns) + 1, "image_id": a["id"], "category_id": KLASSEN.index(k["klasse"]),
                                 "bbox": [x1, y1, w, h], "area": w * h, "iscrowd": 0})
                    tellingen[k["klasse"]] += 1
                z.write(beeld_map / a["bestand"], f"{deel}/{a['bestand']}")
            z.writestr(f"{deel}/_annotations.coco.json",
                       json.dumps({"images": images, "annotations": anns, "categories": categorieen}))
    return {"beelden": {d: len(r) for d, r in delen.items()}, "kaders": tellingen}
