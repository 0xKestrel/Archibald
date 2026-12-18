import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Agent.calibration import _load_analysis
from Agent.analysis import ReelAnalysis
from Agent.config import PROJECT_ROOT
from tests.test_analysis import make_analysis


class TestLegacyCalibrationCompatibility(unittest.TestCase):

    def test_old_transcript_only_analysis_is_calibratable(self):
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as temporary:
            directory = Path(temporary)
            reel_id = "legacy-reel"
            analysis = make_analysis().model_dump()

            for field in (
                "visual_summary",
                "visual_dependence",
                "reconstruction_feasibility",
                "personal_relevance",
                "personal_relevance_reason",
            ):
                analysis.pop(field)

            original = {
                "reel_id": reel_id,
                "analysis": analysis,
                "effective_action": "REVIEW",
            }
            path = directory / f"{reel_id}.json"
            path.write_text(json.dumps(original), encoding="utf-8")

            with patch("Agent.calibration.ANALYSES_DIR", directory):
                loaded, loaded_path = _load_analysis(reel_id)

            self.assertEqual(loaded_path, path)
            self.assertEqual(
                loaded["analysis"]["visual_dependence"],
                "unknown",
            )
            self.assertEqual(
                loaded["analysis"]["personal_relevance"],
                "unknown",
            )
            self.assertEqual(
                len(loaded["_legacy_fields_defaulted"]),
                5,
            )

            # Compatibility defaults are in-memory only.
            disk_data = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("visual_dependence", disk_data["analysis"])


if __name__ == "__main__":
    unittest.main()
