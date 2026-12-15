import unittest

from Agent.analysis import (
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


if __name__ == "__main__":
    unittest.main()
