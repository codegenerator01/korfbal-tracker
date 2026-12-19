"""Korfbal video-analyse: spelers, teams en bal herkennen in wedstrijdbeelden."""

from importlib.metadata import PackageNotFoundError, version

try:
    # Eén bron van waarheid: de versie in pyproject.toml (zoals pip hem installeerde).
    __version__ = version("korfbal-tracker")
except PackageNotFoundError:  # pragma: no cover - alleen bij draaien zonder installatie
    __version__ = "onbekend"
