import math
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from flutter_nastran.bdf import (
    generate_sol107_master_bdf,
    split_nastran_deck,
    update_struct_bdf_hub_grid,
)
from flutter_nastran.runner import run_nastran


class TestSol107E2E(unittest.TestCase):
    """End-to-end test for generate_sol107_master_bdf using NASA TN D-1807."""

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
        self.temp_dir = Path(tempfile.mkdtemp(prefix="d1807_sol107_test_"))

    def tearDown(self):
        # Always restore working directory and remove all generated files
        os.chdir(self.orig_cwd)
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_generate_sol107_master_bdf_and_run_nastran(self):
        if not self.seed_bdf.is_file():
            self.fail(f"Seed BDF not found: {self.seed_bdf}")
        if not self.nastran_path.is_file():
            self.skipTest(f"NASTRAN executable not found: {self.nastran_path}")

        # 1. Inputs matching the SOL 107 notebook + D1807_mesh_export.bdf hub grid
        hub_grid_id = 999  # Hub grid ID in D1807_mesh_export.bdf
        x_vector = [-1, 0, 0]
        z_vector = [0, 0, -1]
        spc_id = 1
        wtmass = 0.00259

        # NASA TN D-1807 polar moment of inertia & spin speed from the notebook
        I_xx_slug_ft2 = 0.00858
        I_xx_slinch_in2 = 12.0 * I_xx_slug_ft2  # WTMASS does not touch DMIG entries
        omega_rpm = 5000.0
        omega_rad_s = omega_rpm * 2.0 * math.pi / 60.0

        gyro_dict = {
            (5, 6): I_xx_slinch_in2 * omega_rad_s,
            (6, 5): -I_xx_slinch_in2 * omega_rad_s,
        }
        dmig = {
            "matrix": gyro_dict,
            "grid_id": hub_grid_id,
        }

        # 2. Copy seed BDF into temp dir (split_nastran_deck expects relative filename in cwd)
        local_seed = self.temp_dir / self.seed_bdf.name
        shutil.copy2(self.seed_bdf, local_seed)
        os.chdir(self.temp_dir)

        run_dir = self.temp_dir / f"{self.seed_bdf.stem}_sol107"
        run_dir.mkdir(parents=True, exist_ok=True)
        run_dir_str = run_dir.as_posix()

        # 3. Split combined BDF into structural deck and align hub GRID local coordinate system
        struc_path, _aero_path = split_nastran_deck(
            input_bdf_path=local_seed.name,
            output_dir=run_dir_str,
        )
        struc_path = update_struct_bdf_hub_grid(
            struct_bdf_filepath=struc_path,
            hub_grid_id=hub_grid_id,
            x_vector=x_vector,
            z_vector=z_vector,
        )

        # 4. Generate SOL 107 master BDF with gyroscopic DMIG
        run_file = generate_sol107_master_bdf(
            struct_card_path=struc_path,
            output_dir=run_dir_str,
            spc_id=spc_id,
            base_title="D1807",
            num_roots=2,
            wtmass=wtmass,
            DMIG=dmig,
        )
        self.assertTrue(Path(run_file).is_file(), f"SOL 107 BDF not created: {run_file}")

        # 5. Execute NASTRAN (runner.py)
        try:
            res = run_nastran(bdf_path=run_file,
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