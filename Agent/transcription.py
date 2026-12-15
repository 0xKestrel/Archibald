
import json
from pathlib import Path

from faster_whisper import WhisperModel

from .config import (
    PROJECT_ROOT,
    TRANSCRIPTS_DIR,
    WHISPER_MODEL_DIR,
    resolve_project_path,
)


# ---------------------------------------------------------
# ARCHIBALD: TRANSCRIPTION ENGINE
# ---------------------------------------------------------

MODEL_SIZE = "small"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"
CPU_THREADS = 4

_model = None


def load_model():
    """Load the multilingual Whisper model once."""

    global _model

    if _model is not None:
        return _model

    model_directory = resolve_project_path(WHISPER_MODEL_DIR)
    model_directory.mkdir(parents=True, exist_ok=True)

    print(f"Loading Whisper model: {MODEL_SIZE}")

    _model = WhisperModel(
        MODEL_SIZE,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
        cpu_threads=CPU_THREADS,
        num_workers=1,
        download_root=str(model_directory),
    )

    print("Whisper model loaded successfully.")

    return _model


def transcribe_audio(
    audio_path: Path,
    reel_id: str,
) -> dict:
    """Transcribe audio and preserve segment timestamps."""

    if not reel_id or Path(reel_id).name != reel_id:
        raise ValueError("Invalid reel ID.")

    safe_audio = resolve_project_path(audio_path)

    if not safe_audio.is_file():
        raise FileNotFoundError(safe_audio)

    output_directory = resolve_project_path(TRANSCRIPTS_DIR)
    output_directory.mkdir(parents=True, exist_ok=True)

    json_output = resolve_project_path(
        output_directory / f"{reel_id}.json"
    )

    text_output = resolve_project_path(
        output_directory / f"{reel_id}.txt"
    )

    if json_output.exists() or text_output.exists():
        raise FileExistsError(
            f"Transcript already exists for Reel {reel_id}. "
            "Refusing to overwrite it."
        )

    model = load_model()

    segments, information = model.transcribe(
        str(safe_audio),
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=True,
    )

    transcript_segments = []

    for segment in segments:
        transcript_segments.append({
            "start": round(segment.start, 3),
            "end": round(segment.end, 3),
            "text": segment.text.strip(),
        })

    full_text = " ".join(
        item["text"] for item in transcript_segments
    )

    result = {
        "reel_id": reel_id,
        "audio_file": safe_audio.relative_to(
            PROJECT_ROOT.resolve()
        ).as_posix(),
        "model": MODEL_SIZE,
        "language": information.language,
        "language_probability": information.language_probability,
        "duration_seconds": information.duration,
        "text": full_text,
        "segments": transcript_segments,
    }

    json_temporary = resolve_project_path(
        output_directory / f"{reel_id}.partial.json"
    )

    text_temporary = resolve_project_path(
        output_directory / f"{reel_id}.partial.txt"
    )

    # Write temporary outputs first.
    with json_temporary.open("x", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=2,
        )

    with text_temporary.open("x", encoding="utf-8") as file:
        file.write(full_text)

    # Publish only after both files have been written.
    if json_output.exists() or text_output.exists():
        raise FileExistsError(
            f"Refusing to overwrite transcript outputs for {reel_id}"
        )

    json_temporary.rename(json_output)
    text_temporary.rename(text_output)

    print(f"Detected language: {information.language}")
    print(f"Transcript saved: {text_output}")

    return result

