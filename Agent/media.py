import subprocess
from pathlib import Path

import cv2

from .config import (
    AUDIO_DIR,
    FRAMES_DIR,
    resolve_project_path,
)


def prepare_directories():
    """Create and validate Archibald's media-processing directories."""

    for directory in (AUDIO_DIR, FRAMES_DIR):
        safe_directory = resolve_project_path(directory)
        safe_directory.mkdir(parents=True, exist_ok=True)


def extract_audio(video_path: Path, reel_id: str) -> Path:
    """Extract mono 16 kHz WAV audio without modifying the source video."""

    if not reel_id or Path(reel_id).name != reel_id:
        raise ValueError("Invalid reel ID.")

    source = resolve_project_path(video_path)

    if not source.is_file():
        raise FileNotFoundError(source)

    output = resolve_project_path(AUDIO_DIR / f"{reel_id}.wav")
    temporary = resolve_project_path(AUDIO_DIR / f"{reel_id}.partial.wav")

    prepare_directories()

    if output.exists():
        raise FileExistsError(f"Audio output already exists: {output}")

    if temporary.exists():
        raise FileExistsError(
            f"Temporary audio output already exists: {temporary}"
        )

    command = [
        "ffmpeg",
        "-nostdin",
        "-v", "error",
        "-i", str(source),
        "-map", "0:a:0",
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        "-n",
        str(temporary),
    ]

    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=900,
            shell=False,
        )

        if not temporary.exists() or temporary.stat().st_size < 44:
            raise RuntimeError("Audio extraction produced an invalid WAV file.")

        if output.exists():
            raise FileExistsError(f"Refusing to overwrite audio: {output}")

        temporary.rename(output)
        return output

    except Exception:
        # Keep any failed temporary output for inspection.
        raise


def extract_frames(
    video_path: Path,
    reel_id: str,
    frame_count: int = 5,
) -> list[Path]:
    """Extract representative frames at evenly distributed timestamps."""

    if not reel_id or Path(reel_id).name != reel_id:
        raise ValueError("Invalid reel ID.")

    if frame_count < 1:
        raise ValueError("frame_count must be at least 1")

    source = resolve_project_path(video_path)

    if not source.is_file():
        raise FileNotFoundError(source)

    output_dir = resolve_project_path(FRAMES_DIR / reel_id)

    prepare_directories()

    if output_dir.exists():
        raise FileExistsError(
            f"Frame output directory already exists: {output_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(source))

    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {source.name}")

    try:
        frame_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if frame_total <= 0:
            raise RuntimeError("Video contains no readable frames.")

        positions = [
            int(frame_total * fraction / (frame_count + 1))
            for fraction in range(1, frame_count + 1)
        ]

        saved_frames = []

        for index, position in enumerate(positions, start=1):
            capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            success, frame = capture.read()

            if not success:
                continue

            output = resolve_project_path(
                output_dir / f"frame_{index:02d}.jpg"
            )

            if output.exists():
                raise FileExistsError(
                    f"Frame already exists: {output}"
                )

            if not cv2.imwrite(str(output), frame):
                raise RuntimeError(f"Could not save frame: {output}")

            saved_frames.append(output)

        if not saved_frames:
            raise RuntimeError("No video frames could be extracted.")

        return saved_frames

    finally:
        capture.release()
