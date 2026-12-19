"""Opdrachtregel: ``korfbal download``, ``analyseer``, ``beelden`` en ``train``."""

from __future__ import annotations

import argparse
from pathlib import Path


def _tijd(waarde: str) -> float:
    """Accepteert seconden (90) of minuten:seconden (1:30) of uren:minuten:seconden."""
    delen = [float(d) for d in waarde.split(":")]
    sec = 0.0
    for d in delen:
        sec = sec * 60 + d
    return sec


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="korfbal", description="Korfbal video-analyse")
    sub = p.add_subparsers(dest="opdracht", required=True)

    d = sub.add_parser("download", help="Video downloaden van YouTube")
    d.add_argument("url")
    d.add_argument("--map", type=Path, default=Path("data/videos"))
    d.add_argument("--max-hoogte", type=int, default=1080, help="Maximale resolutie (standaard 1080)")

    a = sub.add_parser("analyseer", help="Spelers, teams en bal herkennen in een video")
    a.add_argument("video", type=Path)
    a.add_argument("--uit", type=Path, default=None, help="Uitvoermap (standaard output/<videonaam>)")
    a.add_argument("--model", default="medium", choices=["nano", "small", "medium", "large"])
    a.add_argument("--checkpoint", default=None, help="Eigen getraind model (.pth), vanaf fase 1")
    a.add_argument("--start", type=_tijd, default=0.0, help="Begin, bijv. 90 of 1:30")
    a.add_argument("--eind", type=_tijd, default=None, help="Einde, bijv. 5:00")
    a.add_argument("--stap", type=int, default=1, help="Analyseer elk n-de beeld (2 = sneller)")
    a.add_argument("--drempel-speler", type=float, default=0.4)
    a.add_argument("--drempel-bal", type=float, default=0.25)
    a.add_argument("--geen-video", action="store_true", help="Alleen CSV en samenvatting, geen video")

    b = sub.add_parser("beelden", help="Beelden exporteren om te labelen")
    b.add_argument("video", type=Path)
    b.add_argument("--map", type=Path, default=Path("data/te_labelen"))
    b.add_argument("--aantal", type=int, default=300)
    b.add_argument("--start", type=_tijd, default=0.0)
    b.add_argument("--eind", type=_tijd, default=None)

    t = sub.add_parser("train", help="Eigen model trainen op de geannoteerde dataset (zip uit de webapp)")
    t.add_argument("dataset", type=Path, help="korfbal-dataset.zip uit de webapp (Annoteren → Download dataset)")
    t.add_argument("--model", default="medium", choices=["nano", "small", "medium", "large"])
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--batch", type=int, default=4, help="Beelden per stap; 4 past op 8 GB")
    t.add_argument("--niet-installeren", action="store_true", help="Model niet klaarzetten voor de worker")

    args = p.parse_args(argv)

    if args.opdracht == "download":
        from .download import download

        pad = download(args.url, args.map, args.max_hoogte)
        print(f"Opgeslagen: {pad}")

    elif args.opdracht == "analyseer":
        from .detect import RFDETRDetector
        from .pipeline import Instellingen, analyseer

        uit = args.uit or Path("output") / args.video.stem
        detector = RFDETRDetector(args.model, args.drempel_speler, args.drempel_bal, args.checkpoint)
        inst = Instellingen(start_s=args.start, eind_s=args.eind, stap=args.stap, schrijf_video=not args.geen_video)
        s = analyseer(args.video, uit, detector, inst)
        print(f"Klaar: {s.beelden_geanalyseerd} beelden, bal gezien in {s.beelden_met_bal}.")
        print(f"Tracks per team: {s.tracks_per_team}")
        print(f"Uitvoer in: {uit}")

    elif args.opdracht == "train":
        from .train import MODEL_MAP, train

        beste = train(args.dataset, args.model, args.epochs, args.batch, installeer=not args.niet_installeren)
        print(f"Klaar. Beste model: {beste}")
        if not args.niet_installeren:
            print(f"Geïnstalleerd in {MODEL_MAP}. Herstart de worker: sudo systemctl restart korfbal-worker")

    elif args.opdracht == "beelden":
        from .frames import exporteer_beelden

        n = exporteer_beelden(args.video, args.map, args.aantal, args.start, args.eind)
        print(f"{n} beelden opgeslagen in {args.map}")


if __name__ == "__main__":
    main()
