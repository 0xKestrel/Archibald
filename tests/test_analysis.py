import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from Agent.analysis import (
    EXPECTED_FRAME_COUNT,
    load_frame_images,
    CALIBRATION_MODE,
    MIN_ANALYSIS_CONFIDENCE,
    MIN_LANGUAGE_PROBABILITY,
    ReelAnalysis,
    apply_evidence_guard,
    evaluate_review_requirements,
)


def make_analysis(**overrides):
    """Create a valid analysis object for isolated tests."""

    data = {
        "title": "Example Reel",
        "content_type": "educational",
        "primary_category": "Education",
        "topic_tags": ["learning"],
        "usefulness": "high",
        "visual_value": "unknown",
        "visual_summary": "The sampled frames are unclear.",
        "visual_dependence": "unknown",
        "reconstruction_feasibility": "unknown",
        "personal_relevance": "unknown",
        "personal_relevance_reason": "No clear profile match.",
        "transcript_quality": "reliable",
        "transcript_issues": [],
        "spoken_language": "English",
        "summary": "An educational example.",
        "key_points": ["A supported key point."],
        "detailed_explanation": "An explanation supported by the transcript.",
        "examples": ["Example one."],
        "practical_takeaways": ["Review the concept."],
        "caveats": [],
        "claims_to_verify": [],
        "recommended_action": "KNOWLEDGE_BASE",
        "decision_reason": "Contains useful information.",
        "confidence": 0.90,
    }

    data.update(overrides)
    return ReelAnalysis.model_validate(data)


class TestEvidenceGuard(unittest.TestCase):

    def test_reliable_transcript_is_not_modified(self):
        analysis = make_analysis()
        transcript = {"language_probability": 0.99}

        guarded, applied = apply_evidence_guard(
            transcript, analysis
        )

        self.assertFalse(applied)
        self.assertIs(guarded, analysis)

    def test_low_language_confidence_forces_review(self):
        analysis = make_analysis()
        transcript = {"language_probability": 0.80}

        guarded, applied = apply_evidence_guard(
            transcript, analysis
        )

        self.assertTrue(applied)
        self.assertEqual(guarded.recommended_action, "REVIEW")
        self.assertEqual(guarded.confidence, 0.0)
        self.assertEqual(guarded.title, "Unverified Reel content")
        self.assertEqual(guarded.visual_value, "unknown")
        self.assertEqual(guarded.key_points, [])

    def test_unreliable_transcript_forces_review(self):
        analysis = make_analysis(
            transcript_quality="unusable"
        )
        transcript = {"language_probability": 0.99}

        guarded, applied = apply_evidence_guard(
            transcript, analysis
        )

        self.assertTrue(applied)
        self.assertEqual(guarded.recommended_action, "REVIEW")
        self.assertEqual(guarded.confidence, 0.0)

    def test_questionable_transcript_forces_review(self):
        analysis = make_analysis(
            transcript_quality="questionable"
        )
        transcript = {"language_probability": 0.99}

        guarded, applied = apply_evidence_guard(
            transcript, analysis
        )

        self.assertTrue(applied)
        self.assertEqual(guarded.recommended_action, "REVIEW")

    def test_guard_does_not_mutate_original_analysis(self):
        analysis = make_analysis()
        original_title = analysis.title

        guarded, applied = apply_evidence_guard(
            {"language_probability": 0.50},
            analysis,
        )

        self.assertTrue(applied)
        self.assertEqual(analysis.title, original_title)
        self.assertEqual(
            analysis.recommended_action,
            "KNOWLEDGE_BASE",
        )
        self.assertEqual(guarded.recommended_action, "REVIEW")

    def test_language_threshold_boundary(self):
        analysis = make_analysis()

        # Exactly at the threshold is currently accepted.
        guarded, applied = apply_evidence_guard(
            {"language_probability": MIN_LANGUAGE_PROBABILITY},
            analysis,
        )

        self.assertFalse(applied)

    def test_missing_language_probability_forces_review(self):
        analysis = make_analysis()

        guarded, applied = apply_evidence_guard({}, analysis)

        self.assertTrue(applied)
        self.assertEqual(guarded.recommended_action, "REVIEW")
        self.assertEqual(guarded.confidence, 0.0)


    def test_missing_language_probability_adds_review_reason(self):
        reasons = evaluate_review_requirements(
            {},
            make_analysis(),
        )

        self.assertTrue(reasons)
        self.assertTrue(
            any("missing or invalid" in reason for reason in reasons)
        )

        
    def test_invalid_language_probabilities_force_review(self):
        invalid_values = [
            None,
            "0.99",
            float("nan"),
            float("inf"),
            -0.1,
            1.1,
            True,
        ]

        for value in invalid_values:
            with self.subTest(value=value):
                guarded, applied = apply_evidence_guard(
                    {"language_probability": value},
                    make_analysis(),
                )

                self.assertTrue(applied)
                self.assertEqual(
                    guarded.recommended_action,
                    "REVIEW",
                )
    

class TestReviewRequirements(unittest.TestCase):

    def test_low_language_confidence_requires_review(self):
        reasons = evaluate_review_requirements(
            {"language_probability": 0.80},
            make_analysis(),
        )

        self.assertTrue(reasons)

    def test_questionable_transcript_requires_review(self):
        reasons = evaluate_review_requirements(
            {"language_probability": 0.99},
            make_analysis(transcript_quality="questionable"),
        )

        self.assertTrue(reasons)

    def test_low_ai_confidence_requires_review(self):
        reasons = evaluate_review_requirements(
            {"language_probability": 0.99},
            make_analysis(confidence=0.50),
        )

        self.assertTrue(reasons)

    def test_confidence_threshold_boundary(self):
        reasons = evaluate_review_requirements(
            {"language_probability": 0.99},
            make_analysis(confidence=MIN_ANALYSIS_CONFIDENCE),
        )

        self.assertFalse(reasons)

    def test_scrap_requires_approval_during_calibration(self):
        if not CALIBRATION_MODE:
            self.skipTest("Calibration mode is disabled.")

        reasons = evaluate_review_requirements(
            {"language_probability": 0.99},
            make_analysis(recommended_action="SCRAP"),
        )

        self.assertTrue(
            any("approval during calibration" in reason for reason in reasons)
        )

    def test_knowledge_base_does_not_trigger_scrap_restriction(self):
        reasons = evaluate_review_requirements(
            {"language_probability": 0.99},
            make_analysis(recommended_action="KNOWLEDGE_BASE"),
        )

        self.assertFalse(
            any("approval during calibration" in reason for reason in reasons)
        )

    def test_missing_language_probability_adds_review_reason(self):
        reasons = evaluate_review_requirements(
            {},
            make_analysis(),
        )

        self.assertTrue(reasons)
        self.assertTrue(
            any("missing or invalid" in reason for reason in reasons)
        )

class TestFrameLoading(unittest.TestCase):

    def create_test_jpeg(self, path):
        from io import BytesIO
        from PIL import Image

        image_buffer = BytesIO()
        Image.new("RGB", (16, 16), color="white").save(
            image_buffer,
            format="JPEG"
        )
        path.write_bytes(image_buffer.getvalue())

    def test_loads_exactly_five_project_local_jpegs(self):
        from Agent import analysis

        with tempfile.TemporaryDirectory(
            dir=analysis.PROJECT_ROOT
        ) as temporary:
            root = Path(temporary)
            frame_dir = root / "test-reel"
            frame_dir.mkdir()

            for index in range(1, EXPECTED_FRAME_COUNT + 1):
                self.create_test_jpeg(
                    frame_dir / f"frame_{index:02d}.jpg"
                )

            with patch.object(analysis, "FRAMES_DIR", root):
                images, metadata = load_frame_images("test-reel")

            self.assertEqual(len(images), EXPECTED_FRAME_COUNT)
            self.assertEqual(metadata["frame_count"], EXPECTED_FRAME_COUNT)
            self.assertEqual(len(metadata["frame_files"]), EXPECTED_FRAME_COUNT)

    def test_rejects_incomplete_frame_set(self):
        from Agent import analysis

        with tempfile.TemporaryDirectory(
            dir=analysis.PROJECT_ROOT
        ) as temporary:
            root = Path(temporary)
            frame_dir = root / "test-reel"
            frame_dir.mkdir()

            self.create_test_jpeg(frame_dir / "frame_01.jpg")

            with patch.object(analysis, "FRAMES_DIR", root):
                with self.assertRaises(ValueError):
                    load_frame_images("test-reel")

if __name__ == "__main__":
    unittest.main()
