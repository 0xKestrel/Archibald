
import sqlite3
from datetime import datetime, timezone

from .config import (
    DATABASE_FILE,
    DATABASE_DIR,
    resolve_project_path,
)


# ---------------------------------------------------------
# ARCHIBALD: DATABASE
# ---------------------------------------------------------

DATABASE_SCHEMA_VERSION = 1


def current_timestamp() -> str:
    """Return the current UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def get_connection() -> sqlite3.Connection:
    """
    Create a database connection with useful safety settings.
    The database must remain inside the project directory.
    """

    database_path = resolve_project_path(DATABASE_FILE)

    connection = sqlite3.connect(
        database_path,
        timeout=30,
    )

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")

    return connection


def initialise_database() -> None:
    """Create Archibald's database tables if they do not exist."""

    resolve_project_path(DATABASE_DIR)
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    with get_connection() as connection:

        # Main video inventory.
        connection.execute("""
            CREATE TABLE IF NOT EXISTS reels (
                reel_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                relative_path TEXT NOT NULL UNIQUE,

                sha256 TEXT,
                size_bytes INTEGER,

                duration_seconds REAL,
                width INTEGER,
                height INTEGER,
                frame_rate TEXT,

                video_codec TEXT,
                audio_codec TEXT,

                status TEXT NOT NULL DEFAULT 'PENDING',
                processing_stage TEXT NOT NULL DEFAULT 'INVENTORIED',

                classification TEXT,
                markdown_path TEXT,
                archive_path TEXT,

                last_error TEXT,

                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        # Processing history and audit trail.
        connection.execute("""
            CREATE TABLE IF NOT EXISTS processing_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                reel_id TEXT NOT NULL,

                event_type TEXT NOT NULL,
                details TEXT,

                created_at TEXT NOT NULL,

                FOREIGN KEY (reel_id)
                    REFERENCES reels(reel_id)
            )
        """)

        # Useful indexes for future batch processing.
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_reels_status
            ON reels(status)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_reels_stage
            ON reels(processing_stage)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_reels_hash
            ON reels(sha256)
        """)

        # Record database schema version.
        connection.execute("""
            CREATE TABLE IF NOT EXISTS database_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)

        connection.execute("""
            INSERT INTO database_metadata (key, value)
            VALUES ('schema_version', ?)
            ON CONFLICT(key)
            DO UPDATE SET value = excluded.value
        """, (str(DATABASE_SCHEMA_VERSION),))

    print("Archibald database initialised successfully.")
    print("Database location:", DATABASE_FILE)


def get_inventory_count() -> int:
    """Return the number of videos recorded in the inventory."""

    with get_connection() as connection:
        result = connection.execute(
            "SELECT COUNT(*) FROM reels"
        ).fetchone()

    return result[0]


if __name__ == "__main__":
    initialise_database()

    print("Videos currently recorded:", get_inventory_count())
