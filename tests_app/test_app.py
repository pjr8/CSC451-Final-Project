"""Smoke checks for the forecast path and input errors."""

import hashlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from app import (APP_ROOT, PROGRESS, artifact_paths, expected_checksum, forecast, forecast_table,
                 load_model, read_history, verified_release_bytes)


class AppTests(unittest.TestCase):
    def test_demo_has_a_working_24_hour_forecast(self):
        checkpoint, sample, is_final = artifact_paths()
        history = read_history(sample)
        checksum_path = checkpoint.parent / "checkpoint.sha256"
        checksum = expected_checksum(checksum_path) if is_final and checksum_path.is_file() else None
        modified_ns = checkpoint.stat().st_mtime_ns if checkpoint.is_file() else None
        model, mean, scale, _ = load_model(checkpoint, modified_ns, checksum)
        prediction = forecast(history, model, mean, scale)
        self.assertEqual(len(prediction), 24)
        self.assertEqual(prediction.index[0] - history.index[-1], pd.Timedelta(hours=1))
        self.assertTrue(np.isfinite(prediction).all())
        bounds = forecast_table(prediction, (np.full(24, 2.0), 0.9, 1))
        np.testing.assert_allclose(bounds["upper_c"] - bounds["lower_c"], 4.0)

    def test_rejects_duplicate_and_short_history(self):
        _, sample, _ = artifact_paths()
        data = pd.read_csv(sample)
        data.loc[1, "timestamp_utc"] = data.loc[0, "timestamp_utc"]
        with self.assertRaisesRegex(ValueError, "consecutive timestamps"):
            read_history(io.StringIO(data.to_csv(index=False)))
        with self.assertRaisesRegex(ValueError, "exactly 336"):
            read_history(io.StringIO(data.iloc[:-1].to_csv(index=False)))

    def test_release_bytes_must_match_checksum(self):
        fixture = b"test checkpoint"
        with patch("app.urlopen", return_value=io.BytesIO(fixture)):
            self.assertEqual(verified_release_bytes(hashlib.sha256(fixture).hexdigest()), fixture)
        with patch("app.urlopen", return_value=io.BytesIO(fixture)):
            with self.assertRaisesRegex(ValueError, "failed its checksum"):
                verified_release_bytes("0" * 64)

    def test_verified_download_loads_as_cpu_model(self):
        local_file, _, _ = artifact_paths()
        if not local_file.is_file():
            local_file = PROGRESS / "sequence_checkpoint.pt"
        payload = local_file.read_bytes()
        checksum = hashlib.sha256(payload).hexdigest()
        with TemporaryDirectory() as directory:
            missing_file = Path(directory) / "sequence_checkpoint.pt"
            with patch("app.urlopen", return_value=io.BytesIO(payload)) as request:
                model, _, _, _ = load_model(missing_file, None, checksum)
                request.assert_called_once()
        self.assertEqual(next(model.parameters()).device.type, "cpu")
        self.assertFalse(model.training)

    def test_missing_model_offline_shows_restore_hint(self):
        with TemporaryDirectory() as directory:
            missing_file = Path(directory) / "sequence_checkpoint.pt"
            with patch("app.urlopen", side_effect=OSError("offline")):
                with self.assertRaisesRegex(ValueError, "Place the release checkpoint in results/final"):
                    load_model(missing_file, None, "0" * 64)

    def test_render_demo_without_streamlit_errors(self):
        app = AppTest.from_file(str(APP_ROOT / "app.py"), default_timeout=30).run()
        self.assertEqual(list(app.error), [])
        self.assertEqual(list(app.exception), [])
        self.assertIn("Forecast low", " ".join(element.value for element in app.markdown))


if __name__ == "__main__":
    unittest.main()
