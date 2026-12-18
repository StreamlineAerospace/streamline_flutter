import math
import unittest

from flutter_nastran.stdatm1976 import air_density, air_temp, dynamic_visc, sonic_speed


class TestStdAtm1976(unittest.TestCase):
    """Unit tests for the 1976 Standard Atmosphere functions in stdatm1976.py."""

    # --- air_temp (K) ---
    def test_air_temp_sea_level(self):
        self.assertAlmostEqual(air_temp(0.0), 288.15, places=4)

    def test_air_temp_troposphere(self):
        # 20,000 ft: 288.15 - 1.9812e-3 * 20000 = 248.526 K
        self.assertAlmostEqual(air_temp(20000.0), 248.526, places=3)

    def test_air_temp_tropopause_and_stratosphere(self):
        self.assertAlmostEqual(air_temp(36089.2), 216.65, places=4)
        self.assertAlmostEqual(air_temp(50000.0), 216.65, places=4)
        # Check continuity just below the tropopause
        self.assertAlmostEqual(air_temp(36089.19), 216.65, delta=0.01)

    def test_air_temp_out_of_range(self):
        self.assertIsNone(air_temp(-1.0))
        self.assertIsNone(air_temp(65616.8))
        self.assertIsNone(air_temp(80000.0))

    # --- air_density (slug/ft^3) ---
    def test_air_density_sea_level(self):
        # Standard sea-level density ~ 0.0023769 slug/ft^3
        self.assertAlmostEqual(air_density(0.0), 2.3769e-3, delta=1e-6)

    def test_air_density_troposphere(self):
        # 20,000 ft ~ 0.001267 slug/ft^3
        self.assertAlmostEqual(air_density(20000.0), 1.267e-3, delta=1e-5)

    def test_air_density_stratosphere(self):
        # 36,089.2 ft (tropopause) ~ 7.061e-4 slug/ft^3
        self.assertAlmostEqual(air_density(36089.2), 7.061e-4, delta=1e-5)
        # 50,000 ft ~ 3.639e-4 slug/ft^3
        self.assertAlmostEqual(air_density(50000.0), 3.639e-4, delta=1e-5)

    def test_air_density_temperature_offset(self):
        rho_std = air_density(0.0, dT_C=0.0)
        # ISA + 15 C should reduce density by 1 / (1 + 15 / 288.15)
        rho_hot = air_density(0.0, dT_C=15.0)
        self.assertAlmostEqual(rho_hot, rho_std / (1.0 + 15.0 / 288.15), places=8)
        self.assertLess(rho_hot, rho_std)

        # ISA - 10 C should increase density
        rho_cold = air_density(0.0, dT_C=-10.0)
        self.assertAlmostEqual(rho_cold, rho_std / (1.0 - 10.0 / 288.15), places=8)
        self.assertGreater(rho_cold, rho_std)

    def test_air_density_out_of_range(self):
        self.assertIsNone(air_density(-1.0))
        self.assertIsNone(air_density(65616.8))

    # --- dynamic_visc (lbf*s/ft^2) ---
    def test_dynamic_visc_sea_level(self):
        # Standard sea-level dynamic viscosity ~ 3.737e-7 lbf*s/ft^2
        # Note: stdatm1976.py uses 0.0209 conversion factor
        expected_mu_ns_m2 = 1.716e-5 * (288.15 / 273.15) ** 1.5 * (273.15 + 110.4) / (288.15 + 110.4)
        expected = expected_mu_ns_m2 * 0.0209
        self.assertAlmostEqual(dynamic_visc(0.0), expected, places=11)

    def test_dynamic_visc_stratosphere_constant(self):
        # Since T is constant in [36089.2, 65616.8), viscosity should also be constant
        self.assertAlmostEqual(dynamic_visc(36089.2), dynamic_visc(50000.0), places=12)

    def test_dynamic_visc_decreases_in_troposphere(self):
        self.assertGreater(dynamic_visc(0.0), dynamic_visc(20000.0))
        self.assertGreater(dynamic_visc(20000.0), dynamic_visc(36089.2))

    def test_dynamic_visc_out_of_range(self):
        # air_temp() returns None outside [0, 65616.8), causing a TypeError in arithmetic
        with self.assertRaises(TypeError):
            dynamic_visc(-1.0)
        with self.assertRaises(TypeError):
            dynamic_visc(70000.0)

    # --- sonic_speed (ft/s) ---
    def test_sonic_speed_sea_level(self):
        # Standard sea-level speed of sound ~ 1116.45 ft/s
        expected = math.sqrt(1.4 * 287.05 * 288.15) * 3.28084
        self.assertAlmostEqual(sonic_speed(0.0), expected, places=4)
        self.assertAlmostEqual(sonic_speed(0.0), 1116.45, delta=0.1)

    def test_sonic_speed_stratosphere_constant(self):
        # Speed of sound depends only on T, so it is constant in the isothermal layer
        self.assertAlmostEqual(sonic_speed(36089.2), sonic_speed(60000.0), places=8)
        self.assertAlmostEqual(sonic_speed(36089.2), 968.08, delta=0.1)

    def test_sonic_speed_out_of_range(self):
        # air_temp() returns None outside [0, 65616.8), causing a TypeError in arithmetic
        with self.assertRaises(TypeError):
            sonic_speed(-1.0)
        with self.assertRaises(TypeError):
            sonic_speed(70000.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)