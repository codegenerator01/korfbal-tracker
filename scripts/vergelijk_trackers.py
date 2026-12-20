"""Vergelijk trackers op een bestaande analyse, zonder GPU.

Leest de spelerkaders uit detecties.csv van een analyse en speelt ze opnieuw af door ByteTrack
en door BoT-SORT met camerabeweging (beelden uit de video). Telt volgnummers per minuut, hoe lang
een track duurt en hoe vaak een track beide teams bevat (teken van een verwisseling).

    python scripts/vergelijk_trackers.py VIDEO DETECTIES.CSV [--max-minuten 5]
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from korfbal_tracker.pipeline import CameraPad, Instellingen, maak_tracker  # noqa: E402
from korfbal_tracker.spelers import SpelersGeheugen  # noqa: E402

TEAM_NR = {"A": 0, "B": 1}


def maak_camerapad(video: Path, per_beeld: dict, uit: Path) -> None:
    from trackers import CMC, CMCConfig

    cmc = CMC(CMCConfig(method="sparseOptFlow", downscale=4))
    pad = CameraPad(uit)
    cap = cv2.VideoCapture(str(video))
    eerste = next(iter(per_beeld))
    cap.set(cv2.CAP_PROP_POS_FRAMES, eerste)
    huidig = eerste - 1
    for b, kaders in per_beeld.items():
        while huidig < b - 1 and cap.grab():
            huidig += 1
        ok, frame = cap.read()
        huidig += 1
        if not ok:
            break
        pad.stap(b, cmc.estimate(frame, np.array([k for k, _, _ in kaders], dtype=float)))
    pad.sluit()


def vergelijk_geheugen(detecties: Path, camera: Path | None, fps: float, stap: int, minuten: float) -> None:
    """Spelersgeheugen oud (v0.17) tegen nieuw, op de bestaande tracks. Zonder rugnummers: alleen
    koppelen op plek en team, dus het aantal 'spelers' is hier een bovengrens."""
    stemmen: dict[int, list] = defaultdict(list)
    with open(detecties, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["soort"] == "speler":
                stemmen[int(r["track_id"])].append((int(r["beeld"]), TEAM_NR.get(r["team"], -1)))
    teams = {t: Counter(x for _, x in v).most_common(1)[0][0] for t, v in stemmen.items()}
    varianten = [
        ("oud v0.17", dict(fps=fps / stap, max_gat_s=1.5, max_afstand=3.0, afstand_per_s=0.0, team_min_s=0.0), False),
        ("nieuw", dict(fps=fps), False),
    ]
    if camera is not None:
        varianten.append(("nieuw+camera", dict(fps=fps), True))
    for naam, args, met_camera in varianten:
        g = SpelersGeheugen(**args)
        if met_camera:
            g.lees_camera(camera)
        g.maak_stukken(detecties, {}, teams, stemmen)
        g.koppel()
        sp = g.spelers()
        duur = [(p["laatste_beeld"] - p["eerste_beeld"]) / fps for p in sp]
        print(f"geheugen {naam:13s} spelers {len(sp):5d}  per min {len(sp) / minuten:6.1f}  "
              f"duur gem {statistics.mean(duur):5.1f} s  knippen {g.aantal_knippen()}")


def lees_kaders(pad: Path, max_beelden: int | None):
    per_beeld: dict[int, list] = defaultdict(list)
    with open(pad, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["soort"] != "speler":
                continue
            b = int(r["beeld"])
            if max_beelden is not None and per_beeld and b > min(per_beeld) + max_beelden:
                continue
            per_beeld[b].append(([float(r[k]) for k in ("x1", "y1", "x2", "y2")], float(r["zekerheid"] or 0.9),
                                 r["team"]))
    return dict(sorted(per_beeld.items()))


def speel_af(video: Path, per_beeld: dict, soort: str, fps_video: float, stap: int, schaal: float):
    inst = Instellingen(tracker=soort)
    tracker, cmc = maak_tracker(inst, fps_video / stap)
    cap = cv2.VideoCapture(str(video))
    eerste = next(iter(per_beeld))
    cap.set(cv2.CAP_PROP_POS_FRAMES, eerste)  # analyse begint vaak midden in de video
    huidig = eerste - 1
    frame = None
    tracks: dict[int, list] = defaultdict(list)
    begin = time.monotonic()
    for b, kaders in per_beeld.items():
        if cmc is not None:
            while huidig < b - 1 and cap.grab():  # overgeslagen beelden niet uitpakken
                huidig += 1
            ok, frame = cap.read()
            huidig += 1
            if not ok:
                frame = None
        xyxy = np.array([k for k, _, _ in kaders], dtype=float) * schaal
        det = sv.Detections(xyxy=xyxy, confidence=np.array([c for _, c, _ in kaders]),
                            class_id=np.zeros(len(kaders), dtype=int))
        if cmc is not None and frame is not None:
            if schaal != 1.0:
                frame = cv2.resize(frame, None, fx=schaal, fy=schaal)
            uit = tracker.update(det, cmc_transform=cmc.estimate(frame, xyxy))
        else:
            uit = tracker.update(det)
        # Detecties komen in dezelfde volgorde terug? Koppel op kader voor de zekerheid.
        for xy, tid in zip(uit.xyxy, uit.tracker_id):
            if tid < 0:
                continue
            j = int(np.argmin(np.abs(xyxy - xy).sum(axis=1)))
            tracks[int(tid)].append((b, kaders[j][2]))
    duur = time.monotonic() - begin
    return tracks, duur


def verslag(naam, tracks, fps_video, minuten, duur, beelden):
    lengtes = [(t[-1][0] - t[0][0]) / fps_video for t in tracks.values()]
    gemengd = sum(1 for t in tracks.values()
                  if len({team for _, team in t if team in ("A", "B")}) == 2
                  and min(Counter(team for _, team in t if team in ("A", "B")).values()) >= 10)
    print(f"{naam:10s} tracks {len(tracks):5d}  per min {len(tracks) / minuten:6.1f}  "
          f"duur gem {statistics.mean(lengtes):5.1f} s  mediaan {statistics.median(lengtes):5.1f} s  "
          f"met A én B (≥10 elk) {gemengd:4d}  ({beelden / max(duur, 1e-6):.0f} beelden/s)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("detecties", type=Path)
    p.add_argument("--max-minuten", type=float, default=None)
    p.add_argument("--alleen-geheugen", action="store_true", help="trackers overslaan, alleen spelersgeheugen")
    a = p.parse_args()
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    breedte = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    cap.release()
    max_beelden = int(a.max_minuten * 60 * fps) if a.max_minuten else None
    per_beeld = lees_kaders(a.detecties, max_beelden)
    beelden = list(per_beeld)
    stap = Counter(np.diff(beelden)).most_common(1)[0][0] if len(beelden) > 1 else 1
    # Kaders in detecties.csv zijn in de coördinaten van de geanalyseerde video; die kan verkleind zijn.
    max_x = max(k[0][2] for ks in per_beeld.values() for k in ks)
    schaal = 1.0
    minuten = (beelden[-1] - beelden[0]) / fps / 60
    print(f"video {a.video.name}: {fps:.1f} fps, breedte {breedte:.0f}, stap {stap}, {len(beelden)} beelden, "
          f"{minuten:.1f} min, grootste x in csv {max_x:.0f}")
    if max_x > breedte * 1.05:
        print("let op: kaders lijken groter dan de video; resultaat camerabeweging is dan onbetrouwbaar")
    if not a.alleen_geheugen:
        for soort in ("bytetrack", "botsort"):
            tracks, duur = speel_af(a.video, per_beeld, soort, fps, stap, schaal)
            verslag(soort, tracks, fps, minuten, duur, len(beelden))
    # Spelersgeheugen op een uitsnede van detecties.csv (zelfde minuten).
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        deel = Path(tmp) / "detecties.csv"
        eerste, laatste = beelden[0], beelden[-1]
        with open(a.detecties, newline="", encoding="utf-8") as f, open(deel, "w", newline="", encoding="utf-8") as g:
            lezer = csv.DictReader(f)
            w = csv.DictWriter(g, fieldnames=lezer.fieldnames)
            w.writeheader()
            for r in lezer:
                if eerste <= int(r["beeld"]) <= laatste:
                    w.writerow(r)
        camera = Path(tmp) / "camera.csv"
        maak_camerapad(a.video, per_beeld, camera)
        vergelijk_geheugen(deel, camera, fps, stap, minuten)


if __name__ == "__main__":
    main()
