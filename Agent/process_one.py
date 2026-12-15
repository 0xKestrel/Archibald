
import json
import wave

from pathlib import Path, PurePosixPath

import cv2

from .config import (
    PROJECT_ROOT,
    AUDIO_DIR,
    FRAMES_DIR,
    TRANSCRIPTS_DIR,
    resolve_project_path,
)

from .database import (
    get_connection,
    current_timestamp,
)

from .inventory import calculate_sha256

from .media import (
    extract_audio,
    extract_frames,
)

from .transcription import transcribe_audio


# ---------------------------------------------------------
# ARCHIBALD: SINGLE-REEL PROCESSING PIPELINE
# ---------------------------------------------------------

FRAME_COUNT = 5


def validate_reel_id(reel_id: str) -> None:
    """Reject malformed Reel IDs."""

    if not reel_id or Path(reel_id).name != reel_id:
        raise ValueError("Invalid Reel ID.")


def get_reel_record(reel_id: str):
    """Retrieve one Reel record from SQLite."""

    validate_reel_id(reel_id)

    with get_connection() as connection:
        record = connection.execute(
            """
            SELECT *
            FROM reels
            WHERE reel_id = ?
            """,
            (reel_id,),
        ).fetchone()

    if record is None:
        raise LookupError(f"Reel not found in database: {reel_id}")

    return dict(record)


def resolve_source_path(relative_path: str) -> Path:
    """Resolve a database-relative path inside the project."""

    relative = PurePosixPath(relative_path)

    if relative.is_absolute() or ".." in relative.parts:
        raise PermissionError(
            f"Unsafe database path: {relative_path}"
        )

    if not relative.parts:
        raise ValueError("Empty Reel source path.")

    candidate = PROJECT_ROOT.joinpath(*relative.parts)
    source = resolve_project_path(candidate)

    if not source.is_file():
        raise FileNotFoundError(source)

    return source


def validate_audio_file(audio_path: Path) -> None:
    """Verify an existing extracted WAV file."""

    safe_path = resolve_project_path(audio_path)

    if not safe_path.is_file():
        raise FileNotFoundError(safe_path)

    try:
        with wave.open(str(safe_path), "rb") as audio:
            if audio.getnchannels() != 1:
                raise ValueError("Audio must be mono.")

            if audio.getframerate() != 16000:
                raise ValueError("Audio must be 16 kHz.")

            if audio.getsampwidth() != 2:
                raise ValueError("Audio must use 16-bit samples.")

            if audio.getnframes() <= 0:
                raise ValueError("Audio contains no frames.")

    except wave.Error as error:
        raise ValueError(
            f"Invalid WAV file: {safe_path}"
        ) from error


def validate_frame_directory(frame_directory: Path) -> list[Path]:
    """Validate previously extracted image frames."""

    safe_directory = resolve_project_path(frame_directory)

    if not safe_directory.is_dir():
        raise FileNotFoundError(safe_directory)

    frames = sorted(safe_directory.glob("frame_*.jpg"))

    if not frames:
        raise RuntimeError(
            f"No extracted frames found in: {safe_directory}"
        )
    if len(frames) != FRAME_COUNT:
        raise RuntimeError(
            f"Expected {FRAME_COUNT} frames, found {len(frames)}. "
            "Manual review is required."
        )

    for frame_path in frames:
        safe_frame = resolve_project_path(frame_path)

        if not safe_frame.is_file():
            raise FileNotFoundError(safe_frame)

        image = cv2.imread(str(safe_frame))

        if image is None:
            raise RuntimeError(
                f"Unreadable extracted frame: {safe_frame}"
            )

    return frames


def load_existing_transcript(
    json_path: Path,
    text_path: Path,
    reel_id: str,
) -> dict:
    """Validate and load an existing transcript pair."""

    safe_json = resolve_project_path(json_path)
    safe_text = resolve_project_path(text_path)

    if not safe_json.is_file() or not safe_text.is_file():
        raise FileNotFoundError(
            "Transcript output pair is incomplete."
        )

    with safe_json.open("r", encoding="utf-8") as file:
        result = json.load(file)

    text = safe_text.read_text(encoding="utf-8")

    if result.get("reel_id") != reel_id:
        raise ValueError("Transcript Reel ID does not match.")

    if result.get("text") != text:
        raise ValueError("Transcript JSON and TXT contents differ.")

    if not isinstance(result.get("segments"), list):
        raise ValueError("Transcript segments are missing or invalid.")

    return result


def record_stage(
    reel_id: str,
    stage: str,
    details: str,
) -> None:
    """Record a completed stage and its audit event."""

    now = current_timestamp()

    with get_connection() as connection:

        current = connection.execute(
            """
            SELECT processing_stage
            FROM reels
            WHERE reel_id = ?
            """,
            (reel_id,),
        ).fetchone()

        if current is None:
            raise LookupError(reel_id)

        previous_stage = current["processing_stage"]

        connection.execute(
            """
            UPDATE reels
            SET
                status = 'PROCESSING',
                processing_stage = ?,
                last_error = NULL,
                updated_at = ?
            WHERE reel_id = ?
            """,
            (stage, now, reel_id),
        )

        if previous_stage != stage:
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
                (reel_id, stage, details, now),
            )


def mark_failed(reel_id: str, error: Exception) -> None:
    """Record a failed processing attempt without deleting outputs."""

    now = current_timestamp()
    error_message = f"{type(error).__name__}: {error}"

    with get_connection() as connection:

        connection.execute(
            """
            UPDATE reels
            SET
                status = 'FAILED',
                last_error = ?,
                updated_at = ?
            WHERE reel_id = ?
            """,
            (error_message, now, reel_id),
        )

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
            (reel_id, "PROCESSING_FAILED", error_message, now),
        )


def mark_completed(reel_id: str) -> None:
    """Mark a Reel as fully processed through transcription."""

    now = current_timestamp()

    with get_connection() as connection:

        current = connection.execute(
            """
            SELECT status, processing_stage
            FROM reels
            WHERE reel_id = ?
            """,
            (reel_id,),
        ).fetchone()

        if current is None:
            raise LookupError(reel_id)

        already_completed = (
            current["status"] == "COMPLETED"
            and current["processing_stage"] == "TRANSCRIBED"
        )

        connection.execute(
            """
            UPDATE reels
            SET
                status = 'COMPLETED',
                processing_stage = 'TRANSCRIBED',
                last_error = NULL,
                updated_at = ?
            WHERE reel_id = ?
            """,
            (now, reel_id),
        )

        if not already_completed:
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
                    "PROCESSING_COMPLETED",
                    "Audio, representative frames, and transcript verified.",
                    now,
                ),
            )


def process_one(reel_id: str) -> dict:
    """
    Process one inventoried Reel.

    Existing valid outputs are reused.
    Existing incomplete or invalid outputs are never overwritten.
    Original video files are never moved or deleted.
    """

    validate_reel_id(reel_id)

    print("\nARCHIBALD: SINGLE-REEL PROCESSOR")
    print("=" * 50)

    record = get_reel_record(reel_id)
    if record["status"] == "COMPLETED":
        raise RuntimeError(
            f"Reel {reel_id} is already completed. "
            "Refusing to process it again."
        )

    source = resolve_source_path(record["relative_path"])

    # Verify that the video still matches its inventory record.
    actual_hash = calculate_sha256(source)

    if actual_hash != record["sha256"]:
        raise RuntimeError(
            "Source video hash differs from the inventory. "
            "Run inventory again before processing."
        )

    print("Reel:", record["filename"])
    print("ID:", reel_id)
    print("Duration:", record["duration_seconds"], "seconds")

    audio_path = resolve_project_path(
        AUDIO_DIR / f"{reel_id}.wav"
    )

    frame_directory = resolve_project_path(
        FRAMES_DIR / reel_id
    )

    transcript_json = resolve_project_path(
        TRANSCRIPTS_DIR / f"{reel_id}.json"
    )

    transcript_text = resolve_project_path(
        TRANSCRIPTS_DIR / f"{reel_id}.txt"
    )

    try:
        # -------------------------------------------------
        # STAGE 1: AUDIO EXTRACTION
        # -------------------------------------------------

        print("\n[1/3] Audio extraction")

        if audio_path.exists():
            validate_audio_file(audio_path)
            print("Using existing verified audio.")

        else:
            extract_audio(source, reel_id)
            validate_audio_file(audio_path)
            print("Audio extraction verified.")

        record_stage(
            reel_id,
            "AUDIO_EXTRACTED",
            f"Verified audio: {audio_path.relative_to(PROJECT_ROOT)}",
        )

        # -------------------------------------------------
        # STAGE 2: FRAME EXTRACTION
        # -------------------------------------------------

        print("\n[2/3] Frame extraction")

        if frame_directory.exists():
            frames = validate_frame_directory(frame_directory)
            print(f"Using {len(frames)} existing verified frames.")

        else:
            frames = extract_frames(
                source,
                reel_id,
                frame_count=FRAME_COUNT,
            )

            frames = validate_frame_directory(frame_directory)
            print(f"Extracted and verified {len(frames)} frames.")

        record_stage(
            reel_id,
            "FRAMES_EXTRACTED",
            f"Verified {len(frames)} representative frames.",
        )

        # -------------------------------------------------
        # STAGE 3: TRANSCRIPTION
        # -------------------------------------------------

        print("\n[3/3] Transcription")

        if transcript_json.exists() or transcript_text.exists():

            if not transcript_json.exists() or not transcript_text.exists():
                raise RuntimeError(
                    "Only part of the transcript output exists. "
                    "Manual review is required; nothing was overwritten."
                )

            transcript = load_existing_transcript(
                transcript_json,
                transcript_text,
                reel_id,
            )

            print("Using existing verified transcript.")

        else:
            partial_json = resolve_project_path(
                TRANSCRIPTS_DIR / f"{reel_id}.partial.json"
            )

            partial_text = resolve_project_path(
                TRANSCRIPTS_DIR / f"{reel_id}.partial.txt"
            )

            if partial_json.exists() or partial_text.exists():
                raise RuntimeError(
                    "Incomplete temporary transcript files exist. "
                    "Manual review is required."
                )

            transcript = transcribe_audio(
                audio_path,
                reel_id,
            )

            transcript = load_existing_transcript(
                transcript_json,
                transcript_text,
                reel_id,
            )

        record_stage(
            reel_id,
            "TRANSCRIBED",
            (
                f"Transcript verified. "
                f"Detected language: {transcript.get('language')}"
            ),
        )

        # -------------------------------------------------
        # COMPLETION
        # -------------------------------------------------

        mark_completed(reel_id)

        print("\n" + "=" * 50)
        print("REEL PROCESSING COMPLETED")
        print("=" * 50)

        print("Reel:", record["filename"])
        print("Language:", transcript.get("language"))
        print("Frames:", len(frames))
        print("Audio:", audio_path)
        print("Transcript:", transcript_text)

        preview = transcript.get("text", "")[:500]

        print("\nTRANSCRIPT PREVIEW")
        print("-" * 50)
        print(preview if preview else "[No speech detected]")

        return {
            "reel_id": reel_id,
            "status": "COMPLETED",
            "language": transcript.get("language"),
            "frame_count": len(frames),
            "audio_path": str(audio_path),
            "transcript_path": str(transcript_text),
        }

    except Exception as error:
        mark_failed(reel_id, error)
        print("\nPROCESSING FAILED")
        print(f"{type(error).__name__}: {error}")
        print("Existing files have been retained.")
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Process one Archibald Reel."
    )

    parser.add_argument(
        "reel_id",
        help="The Reel ID from the inventory CSV.",
    )

    arguments = parser.parse_args()

    process_one(arguments.reel_id)
