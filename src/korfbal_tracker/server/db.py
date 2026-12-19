"""SQLite-database op de Pi: video's en analyse-taken (de wachtrij)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    titel TEXT NOT NULL,
    bron TEXT,                 -- YouTube-link of 'upload'
    bestand TEXT,              -- pad relatief aan de videomap; leeg zolang het downloaden loopt
    status TEXT NOT NULL,      -- downloaden | klaar | fout
    fout TEXT,
    voortgang REAL NOT NULL DEFAULT 0,
    voortgang_tekst TEXT,
    aangemaakt REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL REFERENCES videos(id),
    status TEXT NOT NULL,      -- wachtrij | bezig | klaar | fout
    instellingen TEXT NOT NULL,-- JSON
    voortgang REAL NOT NULL DEFAULT 0,
    stap TEXT,
    fout TEXT,
    samenvatting TEXT,         -- JSON van de worker
    aangemaakt REAL NOT NULL,
    gestart REAL,
    laatst_gezien REAL,
    pogingen INTEGER NOT NULL DEFAULT 0,
    klaar REAL
);
CREATE TABLE IF NOT EXISTS ploegen (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    naam TEXT NOT NULL UNIQUE,
    aangemaakt REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS selectie (  -- welk rugnummer bij welke speler hoort, per ploeg
    ploeg_id INTEGER NOT NULL REFERENCES ploegen(id) ON DELETE CASCADE,
    nummer INTEGER NOT NULL,
    naam TEXT NOT NULL,
    PRIMARY KEY (ploeg_id, nummer)
);
CREATE TABLE IF NOT EXISTS annotaties (  -- beelden om te labelen voor een eigen model
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL,
    beeld INTEGER NOT NULL,
    bestand TEXT NOT NULL,
    breedte INTEGER NOT NULL,
    hoogte INTEGER NOT NULL,
    kaders TEXT NOT NULL DEFAULT '[]',  -- JSON: [{klasse, x1, y1, x2, y2}]
    status TEXT NOT NULL DEFAULT 'nieuw',  -- nieuw | klaar | overgeslagen
    aangemaakt REAL NOT NULL,
    UNIQUE (video_id, beeld)
);
CREATE TABLE IF NOT EXISTS status (
    sleutel TEXT PRIMARY KEY,
    waarde TEXT
);
"""


class Database:
    def __init__(self, pad: Path | str) -> None:
        self._con = sqlite3.connect(str(pad), check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._con.executescript(SCHEMA)
            # Databases van vóór de voortgangsbalk missen deze kolommen.
            kolommen = {r[1] for r in self._con.execute("PRAGMA table_info(videos)")}
            if "voortgang" not in kolommen:
                self._con.execute("ALTER TABLE videos ADD COLUMN voortgang REAL NOT NULL DEFAULT 0")
            if "voortgang_tekst" not in kolommen:
                self._con.execute("ALTER TABLE videos ADD COLUMN voortgang_tekst TEXT")
            self._con.commit()

    def _q(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._lock:
            cur = self._con.execute(sql, args)
            self._con.commit()
            return [dict(r) for r in cur.fetchall()]

    def _insert(self, sql: str, args: tuple) -> int:
        with self._lock:
            cur = self._con.execute(sql, args)
            self._con.commit()
            return int(cur.lastrowid)

    # Video's
    def nieuwe_video(self, titel: str, bron: str, bestand: str | None, status: str) -> int:
        return self._insert(
            "INSERT INTO videos (titel, bron, bestand, status, aangemaakt) VALUES (?,?,?,?,?)",
            (titel, bron, bestand, status, time.time()),
        )

    def update_video(self, video_id: int, **velden) -> None:
        sets = ", ".join(f"{k}=?" for k in velden)
        self._q(f"UPDATE videos SET {sets} WHERE id=?", (*velden.values(), video_id))

    def video(self, video_id: int) -> dict | None:
        r = self._q("SELECT * FROM videos WHERE id=?", (video_id,))
        return r[0] if r else None

    def videos(self) -> list[dict]:
        return self._q("SELECT * FROM videos ORDER BY id DESC")

    # Taken
    def nieuwe_job(self, video_id: int, instellingen: dict) -> int:
        return self._insert(
            "INSERT INTO jobs (video_id, status, instellingen, aangemaakt) VALUES (?, 'wachtrij', ?, ?)",
            (video_id, json.dumps(instellingen), time.time()),
        )

    def job(self, job_id: int) -> dict | None:
        r = self._q("SELECT * FROM jobs WHERE id=?", (job_id,))
        return _job(r[0]) if r else None

    def jobs(self) -> list[dict]:
        return [_job(r) for r in self._q("SELECT * FROM jobs ORDER BY id DESC")]

    def stop_job(self, job_id: int) -> bool:
        """Zet een wachtende of lopende analyse op 'gestopt'. De worker merkt dat bij zijn volgende
        voortgangsmelding (409) en breekt dan af."""
        with self._lock:
            cur = self._con.execute(
                "UPDATE jobs SET status='gestopt', fout='Gestopt via de webapp', klaar=? "
                "WHERE id=? AND status IN ('wachtrij','bezig')", (time.time(), job_id))
            self._con.commit()
            return cur.rowcount > 0

    def verwijder_job(self, job_id: int) -> None:
        self._q("DELETE FROM jobs WHERE id=?", (job_id,))

    def verwijder_video(self, video_id: int) -> None:
        self._q("DELETE FROM jobs WHERE video_id=?", (video_id,))
        self._q("DELETE FROM videos WHERE id=?", (video_id,))

    def aantal_wachtend(self) -> int:
        return self._q("SELECT COUNT(*) AS n FROM jobs WHERE status='wachtrij'")[0]["n"]

    def claim_job(self) -> dict | None:
        """Geeft de oudste wachtende taak aan de worker en zet hem op 'bezig' (atomair)."""
        with self._lock:
            cur = self._con.execute("SELECT id FROM jobs WHERE status='wachtrij' ORDER BY id LIMIT 1")
            rij = cur.fetchone()
            if rij is None:
                return None
            nu = time.time()
            self._con.execute(
                "UPDATE jobs SET status='bezig', gestart=?, laatst_gezien=?, voortgang=0, stap='gestart', fout=NULL, "
                "pogingen=pogingen+1 WHERE id=?",
                (nu, nu, rij["id"]),
            )
            self._con.commit()
        return self.job(rij["id"])

    def voortgang(self, job_id: int, voortgang: float, stap: str) -> bool:
        r = self._q("SELECT status FROM jobs WHERE id=?", (job_id,))
        if not r or r[0]["status"] != "bezig":
            return False
        self._q(
            "UPDATE jobs SET voortgang=?, stap=?, laatst_gezien=? WHERE id=?",
            (max(0.0, min(1.0, voortgang)), stap, time.time(), job_id),
        )
        return True

    def job_klaar(self, job_id: int, samenvatting: dict) -> None:
        self._q(
            "UPDATE jobs SET status='klaar', voortgang=1, stap='klaar', samenvatting=?, klaar=? WHERE id=?",
            (json.dumps(samenvatting), time.time(), job_id),
        )

    def job_fout(self, job_id: int, fout: str) -> None:
        self._q("UPDATE jobs SET status='fout', fout=?, klaar=? WHERE id=?", (fout[:2000], time.time(), job_id))

    def herstel_verlopen(self, na_s: float, max_pogingen: int) -> int:
        """Zet taken terug in de wachtrij als de worker te lang niets van zich liet horen (bijv. stroom eraf).

        Na ``max_pogingen`` keer geeft de Pi het op en zet de taak op 'fout'.
        """
        grens = time.time() - na_s
        with self._lock:
            cur = self._con.execute(
                "UPDATE jobs SET status='fout', fout='Worker reageerde niet meer', klaar=? "
                "WHERE status='bezig' AND laatst_gezien < ? AND pogingen >= ?",
                (time.time(), grens, max_pogingen),
            )
            n = cur.rowcount
            cur = self._con.execute(
                "UPDATE jobs SET status='wachtrij', stap='opnieuw in wachtrij' WHERE status='bezig' AND laatst_gezien < ?",
                (grens,),
            )
            self._con.commit()
            return n + cur.rowcount

    # Vrije status (o.a. wanneer de worker voor het laatst iets liet horen)
    # Ploegen en selecties
    def ploegen(self) -> list[dict]:
        ploegen = self._q("SELECT id, naam FROM ploegen ORDER BY naam COLLATE NOCASE")
        spelers = self._q("SELECT ploeg_id, nummer, naam FROM selectie ORDER BY nummer")
        for p in ploegen:
            p["spelers"] = [{"nummer": s["nummer"], "naam": s["naam"]} for s in spelers if s["ploeg_id"] == p["id"]]
        return ploegen

    def ploeg(self, ploeg_id: int) -> dict | None:
        return next((p for p in self.ploegen() if p["id"] == ploeg_id), None)

    def nieuwe_ploeg(self, naam: str) -> int:
        return self._insert("INSERT INTO ploegen (naam, aangemaakt) VALUES (?, ?)", (naam, time.time()))

    def hernoem_ploeg(self, ploeg_id: int, naam: str) -> None:
        self._q("UPDATE ploegen SET naam=? WHERE id=?", (naam, ploeg_id))

    def zet_job_instellingen(self, job_id: int, instellingen: dict) -> None:
        self._q("UPDATE jobs SET instellingen=? WHERE id=?", (json.dumps(instellingen), job_id))

    def verwijder_ploeg(self, ploeg_id: int) -> None:
        self._q("DELETE FROM selectie WHERE ploeg_id=?", (ploeg_id,))
        self._q("DELETE FROM ploegen WHERE id=?", (ploeg_id,))

    def zet_speler(self, ploeg_id: int, nummer: int, naam: str) -> None:
        self._q("INSERT INTO selectie (ploeg_id, nummer, naam) VALUES (?,?,?) "
                "ON CONFLICT(ploeg_id, nummer) DO UPDATE SET naam=excluded.naam", (ploeg_id, nummer, naam))

    def verwijder_speler(self, ploeg_id: int, nummer: int) -> None:
        self._q("DELETE FROM selectie WHERE ploeg_id=? AND nummer=?", (ploeg_id, nummer))

    # Annotaties
    def nieuwe_annotatie(self, video_id: int, beeld: int, bestand: str, breedte: int, hoogte: int,
                         kaders: list) -> int | None:
        bestaat = self._q("SELECT id FROM annotaties WHERE video_id=? AND beeld=?", (video_id, beeld))
        if bestaat:
            return None
        return self._insert(
            "INSERT INTO annotaties (video_id, beeld, bestand, breedte, hoogte, kaders, aangemaakt) VALUES (?,?,?,?,?,?,?)",
            (video_id, beeld, bestand, breedte, hoogte, json.dumps(kaders), time.time()))

    def annotaties(self, status: str | None = None) -> list[dict]:
        sql = "SELECT * FROM annotaties" + (" WHERE status=?" if status else "") + " ORDER BY id"
        return [_annotatie(r) for r in self._q(sql, (status,) if status else ())]

    def annotatie(self, annotatie_id: int) -> dict | None:
        r = self._q("SELECT * FROM annotaties WHERE id=?", (annotatie_id,))
        return _annotatie(r[0]) if r else None

    def zet_annotatie(self, annotatie_id: int, kaders: list, status: str) -> None:
        self._q("UPDATE annotaties SET kaders=?, status=? WHERE id=?", (json.dumps(kaders), status, annotatie_id))

    def zet(self, sleutel: str, waarde: str) -> None:
        self._q("INSERT INTO status (sleutel, waarde) VALUES (?, ?) ON CONFLICT(sleutel) DO UPDATE SET waarde=excluded.waarde",
                (sleutel, waarde))

    def lees(self, sleutel: str) -> str | None:
        r = self._q("SELECT waarde FROM status WHERE sleutel=?", (sleutel,))
        return r[0]["waarde"] if r else None


def _annotatie(r: dict) -> dict:
    r = dict(r)
    r["kaders"] = json.loads(r["kaders"] or "[]")
    return r


def _job(r: dict) -> dict:
    r = dict(r)
    r["instellingen"] = json.loads(r["instellingen"]) if r.get("instellingen") else {}
    r["samenvatting"] = json.loads(r["samenvatting"]) if r.get("samenvatting") else None
    return r
