import math
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Must be called before importing post_process / pyplot

import numpy as np

from flutter_nastran import stdatm1976 as atm
from flutter_nastran.bdf import (
    add_whirl_flutter_dmig_to_bdf,
    flutter_card,
    generate_sol145_master_bdf,
    split_nastran_deck,
    update_struct_bdf_hub_grid,
)
from flutter_nastran.rotor import generate_whirl_flutter_dictionaries
from flutter_nastran.runner import run_nastran


def add_symmetry_terms(coeffs: dict) -> dict:
    """Rodden & Rose Eqs. (14)-(21) symmetry relationships."""
    coeffs["C_z_psi"] = coeffs["C_y_theta"]
    coeffs["C_m_psi"] = -coeffs["C_n_theta"]
    coeffs["C_y_psi"] = -coeffs["C_z_theta"]
    coeffs["C_n_psi"] = coeffs["C_m_theta"]
    coeffs["C_z_r"] = coeffs["C_y_q"]
    coeffs["C_m_r"] = -coeffs["C_n_q"]
    coeffs["C_y_r"] = -coeffs["C_z_q"]
    coeffs["C_n_r"] = coeffs["C_m_q"]
    return coeffs


class TestWhirlFlutterComplexE2E(unittest.TestCase):
    """End-to-end single-point complex mode whirl flutter test using NASA TN D-1807."""

    def setUp(self):
        # Update this path (or set NASTRAN_EXE env var) to your local nastran.exe
        self.nastran_path = Path(
            os.environ.get("NASTRAN_EXE", r"C:\FEMAPv1101\nastran\bin\nastran.exe")
        )
        # Repo top-level Data/D1807_mesh_export.bdf
        self.repo_root = Path(__file__).resolve().parent
        self.seed_bdf = self.repo_root / "Data" / "D1807_mesh_export.bdf"

        # Save original cwd so we can restore it before cleanup
        self.orig_cwd = Path.cwd()
        self.temp_dir = Path(tempfile.mkdtemp(prefix="d1807_whirl_complex_test_"))

    def tearDown(self):
        # Always restore working directory and remove all generated files
        os.chdir(self.orig_cwd)
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_d1807_whirl_flutter_complex_single_point(self):
        if not self.seed_bdf.is_file():
            self.fail(f"Seed BDF not found: {self.seed_bdf}")
        if not self.nastran_path.is_file():
            self.skipTest(f"NASTRAN executable not found: {self.nastran_path}")

        # 1. Input parameters matching NASA D-1807 (single velocity point)
        base_title = "NASA D1807 Complex"
        hub_grid_id = 999
        x_vector = [-1, 0, 0]
        z_vector = [0, 0, -1]

        altitude_ft = 4000.0
        Mach_sweep = [0.05]  # Single velocity point: len(Mach_sweep) == 1
        spc_id = 1
        ref_chord = 4.375
        flutter_freq_interval = [0.002, 15.0]
        flutter_freq_max = 15.0

        R_ft = 0.8438
        I_xx_slug_ft2 = 0.00858
        I_xx_slinch_in2 = 12.0 * I_xx_slug_ft2
        Omega_rad_sec = 2304.0 * 2.0 * math.pi / 60.0

        # Beta_0.75R = 35 deg case (Table 3)
        Czth, Cmth, Cmq, Czpsi, Cmpsi = -0.418, 0.0362, -0.1391, 0.1106, 0.1373
        coeffs = add_symmetry_terms(
            {
                "C_z_theta": Czth,
                "C_m_theta": Cmth,
                "C_y_theta": Czpsi,
                "C_n_theta": -Cmpsi,
                "C_z_q": -2.0 * Cmth,
                "C_m_q": Cmq,
                "C_y_q": -2.0 * Cmpsi,
                "C_n_q": 0.0,
            }
        )

        # 2. Build DMIG matrices for the single Mach point
        a_in_s = atm.sonic_speed(h_ft=altitude_ft) * 12.0
        rho_slinch_in3 = atm.air_density(h_ft=altitude_ft) / 12.0 / (12.0**3)
        D_in = R_ft * 2.0 * 12.0

        C_k = {
            (2, 5): coeffs["C_y_theta"],
            (2, 6): coeffs["C_y_psi"],
            (3, 5): coeffs["C_z_theta"],
            (3, 6): coeffs["C_z_psi"],
            (5, 5): coeffs["C_m_theta"],
            (5, 6): coeffs["C_m_psi"],
            (6, 5): coeffs["C_n_theta"],
            (6, 6): coeffs["C_n_psi"],
        }
        C_b = {
            (2, 2): coeffs["C_y_psi"],
            (2, 3): coeffs["C_y_theta"],
            (2, 5): coeffs["C_y_q"],
            (2, 6): coeffs["C_y_r"],
            (3, 2): coeffs["C_z_psi"],
            (3, 3): coeffs["C_z_theta"],
            (3, 5): coeffs["C_z_q"],
            (3, 6): coeffs["C_z_r"],
            (5, 2): coeffs["C_m_psi"],
            (5, 3): coeffs["C_m_theta"],
            (5, 5): coeffs["C_m_q"],
            (5, 6): coeffs["C_m_r"],
            (6, 2): coeffs["C_n_psi"],
            (6, 3): coeffs["C_n_theta"],
            (6, 5): coeffs["C_n_q"],
            (6, 6): coeffs["C_n_r"],
        }

        mach_matrices = {}
        for m in Mach_sweep:
            v_in_s = float(m) * a_in_s
            mach_matrices[float(m)] = generate_whirl_flutter_dictionaries(
                omega=Omega_rad_sec,
                Ixx=I_xx_slinch_in2,
                rho=rho_slinch_in3,
                V=v_in_s,
                D=D_in,
                C_k=C_k,
                C_b=C_b,
            )

        # 3. Copy seed BDF into temp dir (split_nastran_deck expects relative filename in cwd)
        local_seed = self.temp_dir / self.seed_bdf.name
        shutil.copy2(self.seed_bdf, local_seed)
        os.chdir(self.temp_dir)

        run_dir = self.temp_dir / f"{self.seed_bdf.stem}_{int(altitude_ft / 1000)}kft_complex"
        run_dir.mkdir(parents=True, exist_ok=True)
        run_dir_str = run_dir.as_posix()

        # 4. Generate BDF deck with complex_mode_output=True
        struc_path, aero_path = split_nastran_deck(
            input_bdf_path=local_seed.name,
            output_dir=run_dir_str,
        )
        struc_path = update_struct_bdf_hub_grid(
            struct_bdf_filepath=struc_path,
            hub_grid_id=hub_grid_id,
            x_vector=x_vector,
            z_vector=z_vector,
        )
        flutter_path = flutter_card(
            altitude_ft=altitude_ft,
            Mach_sweep=Mach_sweep,
            freq_interval_Hz=flutter_freq_interval,
            reference_chord=ref_chord,
            output_dir=run_dir_str,
            complex_mode_output=True,
            base_speed_unit="in/sec",
        )
        run_file = generate_sol145_master_bdf(
            flutter_card_path=flutter_path,
            struct_card_path=struc_path,
            aero_card_path=aero_path,
            base_title=base_title,
            output_dir=run_dir_str,
            spc_id=spc_id,
            max_freq_Hz=flutter_freq_max,
            mach_list=Mach_sweep,
            complex_mode_output=True,
            wtmass=0.00259,
        )
        whirl_bdf = add_whirl_flutter_dmig_to_bdf(
            xRUN_bdf_filepath=run_file,
            hub_grid_id=hub_grid_id,
            mach_matrices=mach_matrices,
        )

        # 5. Execute NASTRAN (runner.py)
        try:
            res = run_nastran(bdf_path=whirl_bdf,
                                nastran_path=self.nastran_path)
            print("NASTRAN execution completed successfully.")
            print("STDOUT:\n", res.stdout)
        except subprocess.CalledProcessError as err:
            print(f"NASTRAN run failed with return code {err.returncode}")
            print("STDERR:\n", err.stderr)
            print("STDOUT:\n", err.stdout)

        # 6. Verify .f06 file exists, is non-empty, and has no fatal errors
        f06_files = list(run_dir.glob("*.f06"))
        self.assertEqual(len(f06_files), 1, f"Expected 1 .f06 file, found: {f06_files}")
        f06_path = f06_files[0]
        self.assertGreater(f06_path.stat().st_size, 0, f".f06 file is empty: {f06_path}")

        f06_text = f06_path.read_text(encoding="utf-8", errors="ignore")
        fatal_markers = ("USER FATAL MESSAGE", "SYSTEM FATAL MESSAGE")
        found_fatals = [marker for marker in fatal_markers if marker in f06_text]
        self.assertEqual(
            found_fatals,
            [],
            f"Fatal error(s) detected in {f06_path.name}: {found_fatals}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)