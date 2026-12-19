"""Losse beelden uit een video halen, om te labelen voor training (fase 1)."""

from __future__ import annotations

from pathlib import Path

import cv2
import supervision as sv


def exporteer_beelden(video: Path, map_: Path, aantal: int = 300, start_s: float = 0.0, eind_s: float | None = None) -> int:
    """Slaat ``aantal`` beelden, gelijk verspreid over het fragment, op als JPG. Geeft het aantal terug."""
    video, map_ = Path(video), Path(map_)
    map_.mkdir(parents=True, exist_ok=True)
    info = sv.VideoInfo.from_video_path(str(video))
    start = int(start_s * info.fps)
    eind = info.total_frames if eind_s is None else min(int(eind_s * info.fps), info.total_frames)
    stap = max((eind - start) // max(aantal, 1), 1)
    n = 0
    for i, frame in enumerate(sv.get_video_frames_generator(str(video), stride=stap, start=start, end=eind)):
        if n >= aantal:
            break
        nr = start + i * stap
        cv2.imwrite(str(map_ / f"{video.stem[:40]}_{nr:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        n += 1
    return n
