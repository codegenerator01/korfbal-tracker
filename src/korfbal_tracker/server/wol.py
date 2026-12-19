"""Wake-on-LAN: een 'magic packet' sturen om de GPU-pc te wekken."""

from __future__ import annotations

import re
import socket


def magic_packet(mac: str) -> bytes:
    hexa = re.sub(r"[^0-9a-fA-F]", "", mac)
    if len(hexa) != 12:
        raise ValueError(f"Ongeldig MAC-adres: {mac!r}")
    return b"\xff" * 6 + bytes.fromhex(hexa) * 16


def wek(mac: str, broadcast: str = "192.168.1.255", poorten: tuple[int, ...] = (9, 7)) -> None:
    """Stuurt het pakket als UDP-broadcast naar poort 9 en 7, net als werkmaat-buddy."""
    pakket = magic_packet(mac)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        for poort in poorten:
            s.sendto(pakket, (broadcast, poort))
