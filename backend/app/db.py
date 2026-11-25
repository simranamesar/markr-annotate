"""SQLite persistence layer.

One module, no ORM: the schema is small and explicit so a reader can see
exactly what the app stores. All annotation/effort logic is ours; sqlite3 is
only used as a storage building block.
"""
import sqlite3
import json
import time
from pathlib import Path
from typing import Any, Optional

DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "annotate.db"

# The 27 working classes (user-selected COCO subset). coco_id is the official
# COCO 2017 category id, kept so exports line up with standard tooling.
# Verify against the dataset's `categories` field before citing in the report.
SEED_CLASSES = [
    ("person", 1), ("bicycle", 2), ("car", 3), ("motorcycle", 4),
    ("airplane", 5), ("bus", 6), ("train", 7), ("truck", 8), ("boat", 9),
    ("bird", 16), ("cat", 17), ("dog", 18), ("horse", 19), ("sheep", 20),
    ("cow", 21), ("elephant", 22), ("bear", 23), ("zebra", 24), ("giraffe", 25),
    ("backpack", 27), ("bottle", 44), ("chair", 62), ("couch", 63),
    ("tv", 72), ("laptop", 73), ("book", 84), ("clock", 85),
]


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS classes (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            name     TEXT UNIQUE NOT NULL,
            coco_id  INTEGER
        );

        CREATE TABLE IF NOT EXISTS images (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            filename   TEXT NOT NULL,
            width      INTEGER NOT NULL,
            height     INTEGER NOT NULL,
            source     TEXT DEFAULT 'upload',   -- dataset provenance (upload/coco/openimages/...)
            split      TEXT DEFAULT 'pool',      -- pool/holdout/study
            created_at REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS annotations (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id     INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
            class_id     INTEGER NOT NULL REFERENCES classes(id),
            bbox         TEXT NOT NULL,          -- JSON [x, y, w, h] in pixels
            segmentation TEXT,                    -- JSON [[x1,y1,x2,y2,...], ...] polygons, or null
            source       TEXT NOT NULL DEFAULT 'manual',  -- manual | proposal | edited
            confidence   REAL,                    -- model score for proposals, else null
            status       TEXT NOT NULL DEFAULT 'confirmed', -- confirmed | proposed | rejected
            round        INTEGER NOT NULL DEFAULT 0,
            created_at   REAL NOT NULL,
            updated_at   REAL NOT NULL
        );

        -- Study plan: a fixed, ordered list of images with a forced mode and a
        -- pre-set target class, so a non-expert participant only localizes.
        CREATE TABLE IF NOT EXISTS study_plan (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            order_index INTEGER NOT NULL,
            image_id    INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
            class_id    INTEGER REFERENCES classes(id),
            mode        TEXT NOT NULL,          -- manual | assisted
            participant TEXT DEFAULT 'p1',
            done        INTEGER NOT NULL DEFAULT 0
        );

        -- One row per annotation action, for the effort study.
        CREATE TABLE IF NOT EXISTS events (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id      INTEGER REFERENCES images(id) ON DELETE CASCADE,
            annotation_id INTEGER,
            type          TEXT NOT NULL,          -- image_open|image_done|create|edit|delete|accept|reject
            mode          TEXT NOT NULL DEFAULT 'manual', -- manual | assisted
            t_start       REAL,
            t_end         REAL,
            clicks        INTEGER DEFAULT 0,
            vertices      INTEGER DEFAULT 0,
            meta          TEXT,                    -- JSON blob for extra fields
            created_at    REAL NOT NULL
        );
        """
    )
    # Seed classes once.
    if cur.execute("SELECT COUNT(*) FROM classes").fetchone()[0] == 0:
        cur.executemany(
            "INSERT INTO classes (name, coco_id) VALUES (?, ?)", SEED_CLASSES
        )
    conn.commit()
    conn.close()


def now() -> float:
    return time.time()


# ---- small helpers used by the API layer ----

def rows_to_dicts(rows) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


def parse_json_fields(d: dict, fields: list[str]) -> dict:
    for f in fields:
        if d.get(f) is not None:
            try:
                d[f] = json.loads(d[f])
            except (TypeError, json.JSONDecodeError):
                d[f] = None
    return d
