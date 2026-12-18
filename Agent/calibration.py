"""Human calibration workflow for Archibald's saved Reel analyses.

This module records corrections in an append-only JSONL file. It never
modifies analysis JSON, source videos, transcripts, or other originals.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .analysis import ReelAnalysis
from .config import ANALYSES_DIR, PROJECT_ROOT, resolve_project_path


CALIBRATION_FILE = ANALYSES_DIR / "calibration.jsonl"

TEXT_FIELDS = [
    "title",
    "summary",
    "visual_summary",
    "personal_relevance_reason",
    "decision_reason",
]

CHOICES = {
    "content_type": [
        "educational", "advice", "story", "comedy", "music",
        "visual", "news", "conversation", "other",
    ],
    "primary_category": [
        "Self_Improvement", "Finance", "Education", "Technology",
        "Health_Fitness", "Books_Reading", "Movies_TV",
        "Philosophy_Ideas", "History_Geography", "Science",
        "Business_Entrepreneurship", "News_Current_Affairs",
        "Language_Culture", "Miscellaneous",
    ],
    "usefulness": ["high", "medium", "low", "none"],
    "visual_value": ["unknown", "none", "low", "medium", "high"],
    "visual_dependence": ["none", "low", "medium", "high", "unknown"],
    "reconstruction_feasibility": [
        "complete", "partial", "poor", "not_applicable", "unknown",
    ],
    "personal_relevance": ["high", "medium", "low", "unknown"],
    "transcript_quality": ["reliable", "questionable", "unusable"],
    "recommended_action": [
        "KNOWLEDGE_BASE", "VISUAL_ARCHIVE", "SCRAP", "REVIEW",
    ],
}


def _load_calibrated_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()

    calibrated = set()
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Calibration log is invalid at line {line_number}."
                ) from error
            calibrated.add(record["reel_id"])
    return calibrated


def _load_analysis(reel_id: str) -> tuple[dict, Path]:
    if not reel_id or Path(reel_id).name != reel_id:
        raise ValueError("Invalid Reel ID.")

    path = resolve_project_path(ANALYSES_DIR / f"{reel_id}.json")
    if not path.is_file():
        raise FileNotFoundError(f"No saved analysis for Reel {reel_id}.")

    with path.open("r", encoding="utf-8") as file:
        result = json.load(file)

    if result.get("reel_id") != reel_id:
        raise ValueError("Saved analysis Reel ID does not match its filename.")

    # Older analysis JSON files predate vision and personal-relevance
    # fields. Supply explicit unknown/not-assessed values for calibration
    # without modifying the original saved analysis file.
    original_analysis = dict(result["analysis"])
    legacy_defaults = {
        "visual_summary": "Not assessed from sampled frames in this analysis version.",
        "visual_dependence": "unknown",
        "reconstruction_feasibility": "unknown",
        "personal_relevance": "unknown",
        "personal_relevance_reason": (
            "Not assessed in this analysis version."
        ),
    }
    missing_legacy_fields = [
        field for field in legacy_defaults
        if field not in original_analysis
    ]
    for field, default in legacy_defaults.items():
        original_analysis.setdefault(field, default)

    validated = ReelAnalysis.model_validate(original_analysis)
    result["analysis"] = validated.model_dump()
    result["_legacy_fields_defaulted"] = missing_legacy_fields
    return result, path


def list_pending_analyses() -> list[dict]:
    """Return saved analyses that do not yet have human calibration."""

    analysis_directory = resolve_project_path(ANALYSES_DIR)
    analysis_directory.mkdir(parents=True, exist_ok=True)
    log_path = resolve_project_path(CALIBRATION_FILE)
    calibrated = _load_calibrated_ids(log_path)

    pending = []
    for path in sorted(analysis_directory.glob("*.json")):
        if path.name.endswith(".partial.json"):
            continue
        safe_path = resolve_project_path(path)
        with safe_path.open("r", encoding="utf-8") as file:
            result = json.load(file)

        reel_id = result.get("reel_id")
        if reel_id and reel_id not in calibrated:
            pending.append({
                "reel_id": reel_id,
                "title": result.get("analysis", {}).get("title", "Untitled"),
                "effective_action": result.get("effective_action", "UNKNOWN"),
                "requires_review": result.get("requires_review", False),
                "path": safe_path,
            })

    return pending


def _prompt_choice(field: str, current: str) -> str:
    options = CHOICES[field]
    print(f"\n{field} (current: {current})")
    print("  " + " | ".join(options))
    while True:
        answer = input("Correction, or Enter to keep current: ").strip()
        if not answer:
            return current
        if answer in options:
            return answer
        print("Please enter one of the listed values, or press Enter.")


def review_reel(reel_id: str) -> dict:
    """Interactively review one analysis and append human corrections."""

    result, analysis_path = _load_analysis(reel_id)
    log_path = resolve_project_path(CALIBRATION_FILE)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    calibrated = _load_calibrated_ids(log_path)
    if reel_id in calibrated:
        raise ValueError(
            f"Reel {reel_id} already has a calibration record. "
            "The log is append-only; existing feedback will not be replaced."
        )

    original = result["analysis"]
    print("\nARCHIBALD: HUMAN CALIBRATION")
    print("=" * 58)
    print("Reel:", reel_id)
    print("Title:", original["title"])
    print("Summary:", original["summary"])
    print("AI action:", result.get("effective_action"))
    print("AI reason:", original["decision_reason"])
    print("Visual summary:", original["visual_summary"])
    print("Personal relevance:", original["personal_relevance"])
    print("Relevance reason:", original["personal_relevance_reason"])
    print("Transcript quality:", original["transcript_quality"])
    print("\nKey points:")
    for point in original["key_points"]:
        print(" -", point)
    print("\nReview reasons:")
    for reason in result.get("review_reasons", []):
        print(" -", reason)

    print("\nEnter corrected values. Press Enter to retain the AI value.")
    corrected = {
        field: _prompt_choice(field, original[field])
        for field in CHOICES
    }

    print("\nOptional written feedback")
    corrected_text = {}
    for field in TEXT_FIELDS:
        current = original[field]
        print(f"\\n{field} (current): {current}")
        answer = input("Replacement, or Enter to keep current: ").strip()
        corrected_text[field] = answer if answer else current

    notes = input("\\nAdditional correction notes (Enter for none): ").strip()

    agreement = {
        field: corrected[field] == original[field]
        for field in CHOICES
    }
    agreement.update({
        field: corrected_text[field] == original[field]
        for field in TEXT_FIELDS
    })

    record = {
        "reel_id": reel_id,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "analysis_file": analysis_path.relative_to(
            PROJECT_ROOT.resolve()
        ).as_posix(),
        "analysis_model": result.get("analysis_model"),
        "analysis_schema_version": result.get("analysis_schema_version", 1),
        "legacy_fields_defaulted": result.get("_legacy_fields_defaulted", []),
        "original_ai_analysis": original,
        "original_effective_action": result.get("effective_action"),
        "corrected_fields": corrected,
        "corrected_text_fields": corrected_text,
        "agreement_by_field": agreement,
        "agreed_with_all_fields": all(agreement.values()),
        "correction_notes": notes,
    }

    # Append one complete JSON line. Existing feedback is never overwritten.
    with log_path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()

    print("\nCalibration record appended:", log_path)
    print(
        "Fields changed:",
        sum(not value for value in agreement.values()),
        "of",
        len(agreement),
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Review Archibald analyses and record human corrections."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="List uncalibrated analyses.")
    group.add_argument("--review", metavar="REEL_ID", help="Review one Reel.")
    group.add_argument("--next", action="store_true", help="Review the next pending Reel.")
    args = parser.parse_args()

    if args.list:
        pending = list_pending_analyses()
        print(f"\nPending human reviews: {len(pending)}")
        for item in pending:
            marker = "REVIEW REQUIRED" if item["requires_review"] else item["effective_action"]
            print(f'{item["reel_id"]} | {marker} | {item["title"]}')
        return

    if args.review:
        review_reel(args.review)
        return

    pending = list_pending_analyses()
    if not pending:
        print("No uncalibrated analyses remain.")
        return
    review_reel(pending[0]["reel_id"])


if __name__ == "__main__":
    main()
