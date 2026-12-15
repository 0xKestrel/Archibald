import os
from pathlib import Path


# ---------------------------------------------------------
# ARCHIBALD: PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REELS_DIR = PROJECT_ROOT / "Reels"
DATABASE_DIR = PROJECT_ROOT / "Database"
REPORTS_DIR = PROJECT_ROOT / "Reports"
PROCESSING_DIR = PROJECT_ROOT / "Processing"

AUDIO_DIR = PROCESSING_DIR / "Audio"
FRAMES_DIR = PROCESSING_DIR / "Frames"
TRANSCRIPTS_DIR = PROCESSING_DIR / "Transcripts"
ANALYSES_DIR = PROCESSING_DIR / "Analyses"

WHISPER_MODEL_DIR = PROJECT_ROOT / "Models" / "Whisper"

DATABASE_FILE = DATABASE_DIR / "archibald.db"
INVENTORY_CSV = REPORTS_DIR / "inventory.csv"


def _is_link_or_junction(path: Path) -> bool:
    """Return whether a path is a symbolic link or Windows junction."""

    return path.is_symlink() or path.is_junction()


def resolve_project_path(path: Path) -> Path:
    """
    Resolve a path while enforcing the project boundary.

    Reject:
    - Paths outside PROJECT_ROOT.
    - Symbolic links in the requested path.
    - Windows junctions in the requested path.
    - Resolved destinations outside PROJECT_ROOT.
    """

    root = PROJECT_ROOT.resolve(strict=True)
    requested = Path(path)

    # Interpret relative paths from the project root, never the
    # caller's current working directory.
    if not requested.is_absolute():
        requested = root / requested

    # abspath normalises "." and ".." without following symlinks.
    lexical_path = Path(os.path.abspath(requested))

    try:
        relative = lexical_path.relative_to(root)
    except ValueError as error:
        raise PermissionError(
            f"Access outside project root forbidden: {lexical_path}"
        ) from error

    # Check the project root itself.
    if _is_link_or_junction(root):
        raise PermissionError(
            "Project root cannot be a symbolic link or junction."
        )

    # Inspect the original path components before resolving them.
    current = root

    for part in relative.parts:
        current = current / part

        if _is_link_or_junction(current):
            raise PermissionError(
                f"Symbolic links and junctions are forbidden: {current}"
            )

    # Resolve the final destination and enforce the boundary again.
    resolved = lexical_path.resolve(strict=False)

    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise PermissionError(
            f"Resolved path escapes project root: {resolved}"
        ) from error

    return resolved


def validate_project_directories() -> None:
    """Validate the essential project directories."""

    directories = (
        REELS_DIR,
        DATABASE_DIR,
        REPORTS_DIR,
        PROCESSING_DIR,
    )

    for directory in directories:
        safe_directory = resolve_project_path(directory)

        if not safe_directory.is_dir():
            raise NotADirectoryError(
                f"Required project directory is missing: {safe_directory}"
            )


def prepare_project_directories() -> None:
    """Create Archibald's required working directories."""

    directories = (
        AUDIO_DIR,
        FRAMES_DIR,
        TRANSCRIPTS_DIR,
        ANALYSES_DIR,
        WHISPER_MODEL_DIR,
    )

    for directory in directories:
        safe_directory = resolve_project_path(directory)
        safe_directory.mkdir(parents=True, exist_ok=True)

        if not safe_directory.is_dir():
            raise NotADirectoryError(
                f"Could not prepare directory: {safe_directory}"
            )


if __name__ == "__main__":
    print("Archibald project root:", PROJECT_ROOT)

    validate_project_directories()
    prepare_project_directories()

    print("\nProject directories validated successfully.")
    print("Reels:", resolve_project_path(REELS_DIR))
    print("Database:", resolve_project_path(DATABASE_DIR))
    print("Reports:", resolve_project_path(REPORTS_DIR))
    print("Processing:", resolve_project_path(PROCESSING_DIR))
    print("Whisper models:", resolve_project_path(WHISPER_MODEL_DIR))