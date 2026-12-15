
import sqlite3
from contextlib import contextmanager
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


@contextmanager
def get_connection():
    """
    Provide a transaction-managed SQLite connection.

    Commits on success, rolls back on failure, and always closes
    the connection.
    """

    database_directory = resolve_project_path(DATABASE_DIR)
    database_directory.mkdir(parents=True, exist_ok=True)

    database_path = resolve_project_path(DATABASE_FILE)

    connection = sqlite3.connect(
        database_path,
        timeout=30,
    )

    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")

        yield connection

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def initialise_database() -> None:
    """Create Archibald's database tables if they do not exist."""

    resolve_project_path(DATABASE_DIR)
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    with get_connection() as connection:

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

        connection.execute("""
            CREATE TABLE IF NOT EXISTS database_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)

        version_row = connection.execute(
            """
            SELECT value
            FROM database_metadata
            WHERE key = 'schema_version'
            """
        ).fetchone()

        if version_row is None:
            connection.execute(
                """
                INSERT INTO database_metadata (key, value)
                VALUES ('schema_version', ?)
                """,
                (str(DATABASE_SCHEMA_VERSION),),
            )

        else:
            stored_version = int(version_row["value"])

            if stored_version > DATABASE_SCHEMA_VERSION:
                raise RuntimeError(
                    "Database schema is newer than this version "
                    f"of Archibald. Database: {stored_version}, "
                    f"application: {DATABASE_SCHEMA_VERSION}."
                )

            if stored_version < DATABASE_SCHEMA_VERSION:
                raise RuntimeError(
                    "Database migration is required. "
                    f"Database: {stored_version}, "
                    f"application: {DATABASE_SCHEMA_VERSION}."
                )

    print("Archibald database initialised successfully.")
    print("Database location:", DATABASE_FILE)


def get_inventory_count() -> int:
    """Return the number of videos recorded in the inventory."""

    with get_connection() as connection:
        result = connection.execute(
            "SELECT COUNT(*) FROM reels"
        ).fetchone()

    return result[0]


def get_reel(reel_id: str):
    """Retrieve one Reel record by its ID."""

    with get_connection() as connection:
        return connection.execute(
            """
            SELECT *
            FROM reels
            WHERE reel_id = ?
            """,
            (reel_id,),
        ).fetchone()


if __name__ == "__main__":
    initialise_database()

    print(
        "Videos currently recorded:",
        get_inventory_count(),
    )
