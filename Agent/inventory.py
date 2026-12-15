
import csv
import hashlib
import json
import subprocess
import uuid

from pathlib import Path

from tqdm import tqdm

from .config import (
    PROJECT_ROOT,
    REELS_DIR,
    REPORTS_DIR,
    INVENTORY_CSV,
    resolve_project_path,
)

from .database import (
    get_connection,
    initialise_database,
    current_timestamp,
)


# ---------------------------------------------------------
# ARCHIBALD: INVENTORY ENGINE
# ---------------------------------------------------------

FFPROBE = "ffprobe"

SUPPORTED_EXTENSIONS = {".mp4"}

HASH_CHUNK_SIZE = 1024 * 1024

VIDEO_ID_NAMESPACE = uuid.UUID(
    "8c4f0d52-2d67-4c91-9c34-12e9f57b2a11"
)


def generate_reel_id(relative_path: str) -> str:
    """Generate a stable ID from a video's project-relative path."""

    return str(
        uuid.uuid5(
            VIDEO_ID_NAMESPACE,
            relative_path.casefold(),
        )
    )


def discover_videos() -> list[Path]:
    """Recursively discover MP4 files inside Reels."""

    root = resolve_project_path(REELS_DIR)

    if not root.is_dir():
        raise NotADirectoryError(root)

    discovered = []
    directories = [root]

    while directories:
        current_directory = directories.pop()
        safe_directory = resolve_project_path(current_directory)

        with _scan_directory(safe_directory) as entries:
            for entry in entries:
                entry_path = Path(entry.path)

                # Never follow links or junctions.
                if entry.is_symlink() or entry.is_junction():
                    continue

                if entry.is_dir(follow_symlinks=False):
                    safe_child = resolve_project_path(entry_path)
                    directories.append(safe_child)
                    continue

                if not entry.is_file(follow_symlinks=False):
                    continue

                if entry_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue

                safe_file = resolve_project_path(entry_path)

                if safe_file.is_file():
                    discovered.append(safe_file)

    return sorted(
        discovered,
        key=lambda path: str(path).casefold(),
    )


def _scan_directory(path: Path):
    """Open a directory iterator."""

    import os

    return os.scandir(path)


def calculate_sha256(file_path: Path) -> str:
    """Calculate SHA-256 without loading the entire file into RAM."""

    safe_path = resolve_project_path(file_path)

    if not safe_path.is_file():
        raise FileNotFoundError(safe_path)

    digest = hashlib.sha256()

    with safe_path.open("rb") as file:
        while chunk := file.read(HASH_CHUNK_SIZE):
            digest.update(chunk)

    return digest.hexdigest()


def extract_metadata(file_path: Path) -> dict:
    """Extract media metadata using FFprobe."""

    safe_path = resolve_project_path(file_path)

    if not safe_path.is_file():
        raise FileNotFoundError(safe_path)

    command = [
        FFPROBE,
        "-v", "error",
        "-show_entries",
        "format=duration:"
        "stream=codec_type,codec_name,width,height,avg_frame_rate",
        "-of", "json",
        str(safe_path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
        shell=False,
    )

    data = json.loads(result.stdout)

    metadata = {
        "duration_seconds": None,
        "width": None,
        "height": None,
        "frame_rate": None,
        "video_codec": None,
        "audio_codec": None,
    }

    for stream in data.get("streams", []):

        if stream.get("codec_type") == "video":
            metadata["width"] = stream.get("width")
            metadata["height"] = stream.get("height")
            metadata["frame_rate"] = stream.get("avg_frame_rate")
            metadata["video_codec"] = stream.get("codec_name")

        elif stream.get("codec_type") == "audio":
            metadata["audio_codec"] = stream.get("codec_name")

    duration = data.get("format", {}).get("duration")

    if duration is not None:
        metadata["duration_seconds"] = float(duration)

    return metadata


def _insert_event(
    connection,
    reel_id: str,
    event_type: str,
    details: str,
    timestamp: str,
) -> None:
    """Insert one processing-history event."""

    connection.execute(
        """
        INSERT INTO processing_events (
            reel_id,
            event_type,
            details,
            created_at
        )
        VALUES (?, ?, ?, ?)
        """,
        (
            reel_id,
            event_type,
            details,
            timestamp,
        ),
    )


def save_reel(
    file_path: Path,
    sha256: str,
    metadata: dict,
) -> str:
    """
    Insert or update a Reel.

    Unchanged videos do not generate duplicate inventory events.
    Changed videos are flagged for reprocessing.
    Existing generated outputs are never deleted.
    """

    safe_path = resolve_project_path(file_path)

    if not safe_path.is_file():
        raise FileNotFoundError(safe_path)

    relative_path = safe_path.relative_to(
        PROJECT_ROOT.resolve()
    ).as_posix()

    reel_id = generate_reel_id(relative_path)
    now = current_timestamp()
    file_size = safe_path.stat().st_size

    with get_connection() as connection:

        existing = connection.execute(
            """
            SELECT reel_id, sha256
            FROM reels
            WHERE relative_path = ?
            """,
            (relative_path,),
        ).fetchone()

        if existing is None:

            connection.execute(
                """
                INSERT INTO reels (
                    reel_id,
                    filename,
                    relative_path,
                    sha256,
                    size_bytes,
                    duration_seconds,
                    width,
                    height,
                    frame_rate,
                    video_codec,
                    audio_codec,
                    status,
                    processing_stage,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    reel_id,
                    safe_path.name,
                    relative_path,
                    sha256,
                    file_size,
                    metadata["duration_seconds"],
                    metadata["width"],
                    metadata["height"],
                    metadata["frame_rate"],
                    metadata["video_codec"],
                    metadata["audio_codec"],
                    "PENDING",
                    "INVENTORIED",
                    now,
                    now,
                ),
            )

            _insert_event(
                connection,
                reel_id,
                "INVENTORIED",
                "New video discovered. Metadata and SHA-256 recorded.",
                now,
            )

        else:

            previous_hash = existing["sha256"]
            content_changed = previous_hash != sha256

            if content_changed:

                connection.execute(
                    """
                    UPDATE reels
                    SET
                        filename = ?,
                        sha256 = ?,
                        size_bytes = ?,
                        duration_seconds = ?,
                        width = ?,
                        height = ?,
                        frame_rate = ?,
                        video_codec = ?,
                        audio_codec = ?,
                        status = 'PENDING',
                        processing_stage = 'INVENTORIED',
                        classification = NULL,
                        last_error = ?,
                        updated_at = ?
                    WHERE relative_path = ?
                    """,
                    (
                        safe_path.name,
                        sha256,
                        file_size,
                        metadata["duration_seconds"],
                        metadata["width"],
                        metadata["height"],
                        metadata["frame_rate"],
                        metadata["video_codec"],
                        metadata["audio_codec"],
                        (
                            "Source content changed. Previous generated "
                            "outputs have been retained and must not be "
                            "treated as current."
                        ),
                        now,
                        relative_path,
                    ),
                )

                _insert_event(
                    connection,
                    reel_id,
                    "SOURCE_CHANGED",
                    (
                        f"SHA-256 changed from {previous_hash} "
                        f"to {sha256}. Reprocessing required. "
                        "Previous outputs were retained."
                    ),
                    now,
                )

            else:

                # Metadata refresh only. Preserve processing state.
                connection.execute(
                    """
                    UPDATE reels
                    SET
                        filename = ?,
                        size_bytes = ?,
                        duration_seconds = ?,
                        width = ?,
                        height = ?,
                        frame_rate = ?,
                        video_codec = ?,
                        audio_codec = ?,
                        updated_at = ?
                    WHERE relative_path = ?
                    """,
                    (
                        safe_path.name,
                        file_size,
                        metadata["duration_seconds"],
                        metadata["width"],
                        metadata["height"],
                        metadata["frame_rate"],
                        metadata["video_codec"],
                        metadata["audio_codec"],
                        now,
                        relative_path,
                    ),
                )

    return reel_id


def export_csv() -> None:
    """Export the complete inventory to CSV."""

    output_path = resolve_project_path(INVENTORY_CSV)
    report_directory = resolve_project_path(REPORTS_DIR)

    report_directory.mkdir(parents=True, exist_ok=True)

    temporary_path = resolve_project_path(
        output_path.with_suffix(".tmp")
    )

    columns = [
        "reel_id",
        "filename",
        "relative_path",
        "sha256",
        "size_bytes",
        "duration_seconds",
        "width",
        "height",
        "frame_rate",
        "video_codec",
        "audio_codec",
        "status",
        "processing_stage",
    ]

    with get_connection() as connection:
        records = connection.execute(
            f"""
            SELECT {", ".join(columns)}
            FROM reels
            ORDER BY filename COLLATE NOCASE
            """
        ).fetchall()

    with temporary_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:

        writer = csv.writer(csv_file)
        writer.writerow(columns)

        for record in records:
            writer.writerow(
                [record[column] for column in columns]
            )

    temporary_path.replace(output_path)

    print(f"CSV report saved: {output_path}")


def run_inventory() -> None:
    """Run the complete read-only inventory operation."""

    print("\nARCHIBALD: INVENTORY ENGINE")
    print("=" * 45)

    resolve_project_path(REELS_DIR)
    resolve_project_path(REPORTS_DIR)

    initialise_database()

    subprocess.run(
        [FFPROBE, "-version"],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
        shell=False,
    )

    print("\nDiscovering MP4 files...")

    videos = discover_videos()

    print(f"Discovered {len(videos)} MP4 files.\n")

    successful = 0
    failed = []

    for video in tqdm(
        videos,
        desc="Inventorising",
        unit="video",
    ):
        try:
            safe_video = resolve_project_path(video)

            sha256 = calculate_sha256(safe_video)
            metadata = extract_metadata(safe_video)

            save_reel(
                safe_video,
                sha256,
                metadata,
            )

            successful += 1

        except Exception as error:
            failed.append({
                "filename": video.name,
                "error": str(error),
            })

    export_csv()

    print("\n" + "=" * 45)
    print("INVENTORY COMPLETE")
    print("=" * 45)

    print(f"Discovered: {len(videos)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(failed)}")

    if failed:
        print("\nFailed videos:")

        for item in failed:
            print(f"- {item['filename']}: {item['error']}")

    print("\nOriginal video files were not modified.")


if __name__ == "__main__":
    run_inventory()
