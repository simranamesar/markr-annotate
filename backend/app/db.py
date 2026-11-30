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

# No labels are hard-coded. A project starts with an empty label set and the
# user defines their own classes (optionally copied from a starter template at
# creation time, which they can then edit or delete). This keeps the tool a
# general-purpose annotation platform rather than one built around a fixed
# dataset or vocabulary.
DEFAULT_PROJECT_NAME = "My Project"

# Default colour cycle for new labels (distinct, colour-blind-aware hues). A
# label's colour is stored, so it stays stable across sessions and exports.
CLASS_PALETTE = [
    "#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2",
    "#db2777", "#65a30d", "#ea580c", "#4f46e5", "#0d9488", "#be123c",
    "#9333ea", "#0369a1", "#15803d", "#b45309",
]


def pick_color(index: int) -> str:
    return CLASS_PALETTE[index % len(CLASS_PALETTE)]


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
        -- A project owns its own label set and images. Users can run many
        -- projects (steel defects, street scenes, medical scans, ...) side by
        -- side, each with a different vocabulary.
        CREATE TABLE IF NOT EXISTS projects (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            name       TEXT NOT NULL,
            task       TEXT NOT NULL DEFAULT 'both',   -- detect | segment | both
            created_at REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS classes (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            name       TEXT NOT NULL,
            coco_id    INTEGER,
            color      TEXT,                 -- hex colour, stored so it's stable
            prompt     TEXT,                 -- optional open-vocab search words (else the name is used)
            UNIQUE(project_id, name)      -- names are unique within a project, not globally
        );

        CREATE TABLE IF NOT EXISTS images (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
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
    _migrate_to_projects(cur)
    _repair_annotations_fk(cur)
    # Ensure at least one project exists so the app has somewhere to put labels.
    # No classes are seeded: a fresh project has an empty, user-owned vocabulary.
    if cur.execute("SELECT COUNT(*) FROM projects").fetchone()[0] == 0:
        cur.execute(
            "INSERT INTO projects (name, task, created_at) VALUES (?,?,?)",
            (DEFAULT_PROJECT_NAME, "both", now()),
        )
    conn.commit()
    conn.close()


def default_project_id() -> int:
    conn = get_conn()
    row = conn.execute("SELECT id FROM projects ORDER BY id LIMIT 1").fetchone()
    conn.close()
    return row["id"] if row else 1


def _repair_annotations_fk(cur) -> None:
    """Self-heal DBs broken by the old migration bug.

    Earlier versions renamed `classes` -> `classes_old` without
    `legacy_alter_table`, which repointed `annotations.class_id`'s foreign key at
    `classes_old` before that table was dropped — so every annotation insert
    failed with "no such table: classes_old". If we detect that dangling
    reference in the stored `annotations` schema, rebuild the table with the
    correct FK, preserving all rows.
    """
    row = cur.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='annotations'"
    ).fetchone()
    if not row or not row["sql"] or "classes_old" not in row["sql"]:
        return
    cur.execute("PRAGMA foreign_keys=OFF")
    cur.execute("PRAGMA legacy_alter_table=ON")
    cur.executescript(
        """
        ALTER TABLE annotations RENAME TO annotations_broken;
        CREATE TABLE annotations (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id     INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
            class_id     INTEGER NOT NULL REFERENCES classes(id),
            bbox         TEXT NOT NULL,
            segmentation TEXT,
            source       TEXT NOT NULL DEFAULT 'manual',
            confidence   REAL,
            status       TEXT NOT NULL DEFAULT 'confirmed',
            round        INTEGER NOT NULL DEFAULT 0,
            created_at   REAL NOT NULL,
            updated_at   REAL NOT NULL
        );
        INSERT INTO annotations SELECT * FROM annotations_broken;
        DROP TABLE annotations_broken;
        """
    )
    cur.execute("PRAGMA legacy_alter_table=OFF")
    cur.execute("PRAGMA foreign_keys=ON")


def _migrate_to_projects(cur) -> None:
    """Upgrade an older DB (global classes/images, pre-projects) in place.

    Adds the projects table + project_id columns and backfills every existing
    row into a single default project, so an installed demo DB keeps its data.
    A fresh DB skips all of this (the CREATE TABLEs above already match).
    """
    def cols(table: str) -> set[str]:
        return {r["name"] for r in cur.execute(f"PRAGMA table_info({table})")}

    # Old `classes` had a global `UNIQUE(name)` and no project_id -> rebuild it.
    if "project_id" not in cols("classes"):
        cur.execute("INSERT INTO projects (name, task, created_at) VALUES (?,?,?)",
                    (DEFAULT_PROJECT_NAME, "both", now()))
        pid = cur.lastrowid
        # legacy_alter_table=ON so RENAME does NOT rewrite the foreign-key
        # references in *other* tables (annotations.class_id). Without it, modern
        # SQLite repoints annotations' FK at `classes_old`, which we then drop,
        # leaving every annotation insert failing with "no such table: classes_old".
        cur.execute("PRAGMA legacy_alter_table=ON")
        cur.executescript(
            """
            ALTER TABLE classes RENAME TO classes_old;
            CREATE TABLE classes (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                name       TEXT NOT NULL,
                coco_id    INTEGER,
                color      TEXT,
                UNIQUE(project_id, name)
            );
            """
        )
        cur.execute(
            "INSERT INTO classes (id, project_id, name, coco_id)"
            " SELECT id, ?, name, coco_id FROM classes_old", (pid,))
        cur.execute("DROP TABLE classes_old")
        cur.execute("PRAGMA legacy_alter_table=OFF")
        if "project_id" not in cols("images"):
            cur.execute("ALTER TABLE images ADD COLUMN project_id INTEGER")
            cur.execute("UPDATE images SET project_id=? WHERE project_id IS NULL", (pid,))

    # DBs created after projects but before colours: add the column.
    if "color" not in cols("classes"):
        cur.execute("ALTER TABLE classes ADD COLUMN color TEXT")

    # DBs created before per-label open-vocab search words: add the column.
    if "prompt" not in cols("classes"):
        cur.execute("ALTER TABLE classes ADD COLUMN prompt TEXT")

    # Backfill any missing colours deterministically (per-project cycle).
    for pr in cur.execute("SELECT id FROM projects").fetchall():
        rows = cur.execute("SELECT id FROM classes WHERE project_id=? AND color IS NULL"
                           " ORDER BY id", (pr["id"],)).fetchall()
        base = cur.execute("SELECT COUNT(*) FROM classes WHERE project_id=? AND color IS NOT NULL",
                           (pr["id"],)).fetchone()[0]
        for i, r in enumerate(rows):
            cur.execute("UPDATE classes SET color=? WHERE id=?", (pick_color(base + i), r["id"]))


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
