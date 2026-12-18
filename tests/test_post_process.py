import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Prevent Qt/PySide6 GUI hook errors when running in VS Code

import numpy as np

from flutter_nastran.post_process import (
    get_flutter_onset,
    load_flutter_csv,
    make_vf_vg_plot,
)


class TestPostProcess(unittest.TestCase):
    """Unit tests for load_flutter_csv, get_flutter_onset, and make_vf_vg_plot."""

    def setUp(self):
        # Locate tests/Data/flutter_data_export.csv relative to this test file
        tests_dir = Path(__file__).resolve().parent
        self.csv_path = tests_dir / "Data" / "flutter_data_export.csv"
        if not self.csv_path.is_file():
            self.fail(f"Test CSV not found: {self.csv_path}")

        self.temp_dir = tempfile.TemporaryDirectory(prefix="post_process_test_")
        self.plot_save_base = Path(self.temp_dir.name) / "vf_vg_test_plot"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_load_flutter_csv_get_onset_and_plot(self):
        # 1. Test load_flutter_csv
        vf_vg_data = load_flutter_csv(self.csv_path)

        self.assertIsInstance(vf_vg_data, dict)
        self.assertGreater(len(vf_vg_data), 0, "Expected at least one mode in CSV")
        self.assertIn("Mode 1", vf_vg_data)

        expected_keys = {"Mach", "keas", "ktas", "frequency Hz", "damping g"}
        for mode_key, mode_data in vf_vg_data.items():
            self.assertEqual(set(mode_data.keys()), expected_keys, f"Bad keys for {mode_key}")
            n_pts = len(mode_data["Mach"])
            self.assertGreater(n_pts, 1, f"Not enough data points for {mode_key}")
            for k, arr in mode_data.items():
                self.assertEqual(len(arr), n_pts, f"Length mismatch for {mode_key} -> {k}")

        # 2. Test get_flutter_onset (using 0.0 and 0.03 damping thresholds)
        for threshold in (0.0, 0.03):
            with self.subTest(damping_threshold=threshold):
                crossings = get_flutter_onset(vf_vg_data=vf_vg_data, damping_threshold=threshold)
                self.assertIsInstance(crossings, list)
                for c in crossings:
                    self.assertEqual(
                        set(c.keys()),
                        {"mode", "mach_cross", "ktas_cross", "keas_cross", "f_v0", "upward"},
                    )
                    self.assertIn(c["mode"], vf_vg_data)
                    self.assertTrue(np.isfinite(c["mach_cross"]))
                    self.assertTrue(np.isfinite(c["ktas_cross"]))
                    self.assertTrue(np.isfinite(c["keas_cross"]))

        # 3. Test make_vf_vg_plot
        damping_threshold = 0.03
        make_vf_vg_plot(
            vf_vg_data=vf_vg_data,
            suptitle=self.csv_path.name,
            mode_floor_Hz=0.1,
            damping_threshold=damping_threshold,
            xaxes=["keas", "ktas", "Mach"],
            xaxes_labels=["KEAS", "KTAS", "MACH"],
            figure_savepath=self.plot_save_base,
        )

        expected_png = self.plot_save_base.with_suffix(".png")
        self.assertTrue(expected_png.is_file(), f"Plot was not saved to {expected_png}")
        self.assertGreater(expected_png.stat().st_size, 0, "Saved plot file is empty")


if __name__ == "__main__":
    unittest.main(verbosity=2)