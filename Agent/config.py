
from pathlib import Path


# ---------------------------------------------------------
# ARCHIBALD: PROJECT CONFIGURATION
# ---------------------------------------------------------

# The project root is determined from this file's location.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# Directories Archibald is permitted to use.
REELS_DIR = PROJECT_ROOT / "Reels"
DATABASE_DIR = PROJECT_ROOT / "Database"
REPORTS_DIR = PROJECT_ROOT / "Reports"

# Persistent inventory database.
DATABASE_FILE = DATABASE_DIR / "archibald.db"

# Inventory report.
INVENTORY_CSV = REPORTS_DIR / "inventory.csv"


def resolve_project_path(path: Path) -> Path:
    """
    Resolve a path and reject anything outside the project root.
    Also reject existing symbolic links and Windows junctions
    along the path.
    """

    root = PROJECT_ROOT.resolve()
    candidate = Path(path).resolve(strict=False)

    try:
        relative = candidate.relative_to(root)
    except ValueError:
        raise PermissionError(
            f"Access outside project root forbidden: {candidate}"
        )

    # Check each existing component for redirection.
    current = root

    if current.is_symlink() or current.is_junction():
        raise PermissionError("Project root cannot be a link or junction.")

    for part in relative.parts:
        current = current / part

        if current.is_symlink() or current.is_junction():
            raise PermissionError(
                f"Symbolic links and junctions are forbidden: {current}"
            )

    return candidate


def validate_project_directories() -> None:
    """
    Confirm the required project directories exist
    and remain within the permitted project boundary.
    """

    for directory in (REELS_DIR, DATABASE_DIR, REPORTS_DIR):
        resolved = resolve_project_path(directory)

        if not resolved.is_dir():
            raise NotADirectoryError(
                f"Required project directory is missing: {resolved}"
            )


if __name__ == "__main__":
    print("Archibald project root:", PROJECT_ROOT)

    validate_project_directories()

    print("Project directories validated successfully.")
    print("Reels:", resolve_project_path(REELS_DIR))
    print("Database:", resolve_project_path(DATABASE_DIR))
    print("Reports:", resolve_project_path(REPORTS_DIR))
