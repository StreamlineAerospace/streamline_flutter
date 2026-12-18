import math
import unittest

import numpy as np

from flutter_nastran.rotor import (
    generate_whirl_flutter_dictionaries,
    get_propeller_coeffs_bet,
    get_propeller_integrals,
)


class TestRotor(unittest.TestCase):
    """Unit tests for rotor.py including generate_whirl_flutter_dictionaries."""

    def setUp(self):
        # NASA TN D-1807 geometry and baseline parameters (Tables 1 & 2, p. 10-11)
        self.eta_sweep = [0.17, 0.20, 0.21, 0.22, 0.23, 0.24, 0.25, 0.27, 1.0]
        self.c_cr_sweep = [0.25, 0.33, 0.40, 0.50, 0.70, 0.80, 0.90, 1.0, 1.0]
        self.c_cr_func = lambda eta: np.interp(eta, self.eta_sweep, self.c_cr_sweep)

        self.N_b = 4
        self.R_ft = 10.1256 / 12.0
        self.D_ft = 2.0 * self.R_ft
        self.c_r_ft = 4.3752 / 12.0
        self.eta_0 = 0.17
        self.Omega_rad_s = 1800.0 * 2.0 * math.pi / 60.0
        self.a_sound_ft_s = 1116.0
        self.A_table3 = 3.47

        # Table 1 & Table 3: (beta_75R_deg, V_ft_s, Cz_theta, Cm_theta, Cm_q, Cz_psi, Cm_psi)
        self.table3_cases = [
            (25, 63.28, -0.331, 0.0400, -0.2160, 0.0877, 0.1506),
            (35, 91.13, -0.418, 0.0362, -0.1391, 0.1106, 0.1373),
            (46, 134.16, -0.512, 0.0304, -0.0833, 0.1320, 0.1188),
            (52, 168.08, -0.566, 0.0264, -0.0603, 0.1408, 0.1067),
            (58, 212.64, -0.619, 0.0221, -0.0422, 0.1461, 0.0937),
        ]

    # --- get_propeller_integrals ---
    def test_integrals_steady_has_zero_lag(self):
        mu = 91.13 / (self.Omega_rad_s * self.R_ft)
        res = get_propeller_integrals(
            N_b=self.N_b,
            R=self.R_ft,
            c_r=self.c_r_ft,
            mu=mu,
            c_cr_func=self.c_cr_func,
            M=0.0,
            eta_0=self.eta_0,
            unsteady=False,
            A=self.A_table3,
        )
        self.assertEqual(set(res.keys()), {"I_1", "J_1", "I_2", "J_2", "I_3", "J_3"})
        self.assertEqual(res["J_1"], 0.0)
        self.assertEqual(res["J_2"], 0.0)
        self.assertEqual(res["J_3"], 0.0)
        self.assertGreater(res["I_1"], 0.0)
        self.assertGreater(res["I_2"], 0.0)
        self.assertGreater(res["I_3"], 0.0)

    def test_integrals_unsteady_nonzero_lag_and_auto_aspect_ratio(self):
        mu = 91.13 / (self.Omega_rad_s * self.R_ft)
        res = get_propeller_integrals(
            N_b=self.N_b,
            R=self.R_ft,
            c_r=self.c_r_ft,
            mu=mu,
            c_cr_func=self.c_cr_func,
            M=91.13 / self.a_sound_ft_s,
            eta_0=self.eta_0,
            unsteady=True,
            A=None,
        )
        self.assertGreater(res["I_1"], 0.0)
        self.assertGreater(res["I_2"], 0.0)
        self.assertGreater(res["I_3"], 0.0)
        self.assertLess(res["J_1"], 0.0)
        self.assertLess(res["J_2"], 0.0)
        self.assertLess(res["J_3"], 0.0)

    def test_integrals_mach_cutoff_prevents_nan(self):
        mu = 0.5
        res = get_propeller_integrals(
            N_b=self.N_b,
            R=self.R_ft,
            c_r=self.c_r_ft,
            mu=mu,
            c_cr_func=self.c_cr_func,
            M=1.2,
            eta_0=self.eta_0,
            unsteady=True,
            A=self.A_table3,
        )
        for key, val in res.items():
            self.assertTrue(math.isfinite(val), f"{key} was not finite at M=1.2: {val}")

    # --- get_propeller_coeffs_bet ---
    def test_coeffs_keys_and_symmetry(self):
        res = get_propeller_coeffs_bet(
            N_b=self.N_b,
            Omega_rad_s=self.Omega_rad_s,
            V_inf=134.16,
            R=self.R_ft,
            c_r=self.c_r_ft,
            c_cr_func=self.c_cr_func,
            M=134.16 / self.a_sound_ft_s,
            eta_0=self.eta_0,
            unsteady=True,
            A=self.A_table3,
        )
        self.assertEqual(len(res), 16)
        self.assertAlmostEqual(res["C_z_psi"], res["C_y_theta"], places=12)
        self.assertAlmostEqual(res["C_m_psi"], -res["C_n_theta"], places=12)
        self.assertAlmostEqual(res["C_y_psi"], -res["C_z_theta"], places=12)
        self.assertAlmostEqual(res["C_n_psi"], res["C_m_theta"], places=12)
        self.assertAlmostEqual(res["C_z_r"], res["C_y_q"], places=12)
        self.assertAlmostEqual(res["C_m_r"], -res["C_n_q"], places=12)
        self.assertAlmostEqual(res["C_y_r"], -res["C_z_q"], places=12)
        self.assertAlmostEqual(res["C_n_r"], res["C_m_q"], places=12)

    def test_coeffs_vs_paper_table_3(self):
        for beta, v_inf, exp_cz_t, exp_cm_t, exp_cm_q, exp_cz_p, exp_cm_p in self.table3_cases:
            with self.subTest(beta_75R_deg=beta, V_ft_s=v_inf):
                res = get_propeller_coeffs_bet(
                    N_b=self.N_b,
                    Omega_rad_s=self.Omega_rad_s,
                    V_inf=v_inf,
                    R=self.R_ft,
                    c_r=self.c_r_ft,
                    c_cr_func=self.c_cr_func,
                    M=v_inf / self.a_sound_ft_s,
                    eta_0=self.eta_0,
                    unsteady=True,
                    A=self.A_table3,
                )
                self.assertAlmostEqual(res["C_z_theta"], exp_cz_t, delta=0.015)
                self.assertAlmostEqual(res["C_m_theta"], exp_cm_t, delta=0.005)
                self.assertAlmostEqual(res["C_m_q"], exp_cm_q, delta=0.01)
                self.assertAlmostEqual(res["C_z_psi"], exp_cz_p, delta=0.01)
                self.assertAlmostEqual(res["C_m_psi"], exp_cm_p, delta=0.01)

    # --- generate_whirl_flutter_dictionaries ---
    def test_generate_whirl_flutter_dictionaries_nasa_d1807(self):
        # NASA TN D-1807 flutter correlation case (p. 11 & p. 15)
        rpm = 2304.0
        omega = rpm * 2.0 * math.pi / 60.0  # 241.2743 rad/s
        Ixx = 0.00858                        # slug-ft^2
        rho = 0.00211                        # slug/ft^3
        V = 120.0                            # ft/s (experimental flutter speed)
        D = self.D_ft                        # 1.6876 ft

        coeffs = get_propeller_coeffs_bet(
            N_b=self.N_b,
            Omega_rad_s=omega,
            V_inf=V,
            R=self.R_ft,
            c_r=self.c_r_ft,
            c_cr_func=self.c_cr_func,
            M=V / self.a_sound_ft_s,
            eta_0=self.eta_0,
            unsteady=True,
            A=self.A_table3,
        )

        # Map non-dimensional derivatives to (row_dof, col_dof) dictionaries
        # DOFs: 2=y, 3=z, 5=theta (pitch), 6=psi (yaw)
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
            # Translational rate damping (dot_y -> col 2, dot_z -> col 3)
            (2, 2): coeffs["C_y_psi"],
            (2, 3): coeffs["C_y_theta"],
            (3, 2): coeffs["C_z_psi"],
            (3, 3): coeffs["C_z_theta"],
            (5, 2): coeffs["C_m_psi"],
            (5, 3): coeffs["C_m_theta"],
            (6, 2): coeffs["C_n_psi"],
            (6, 3): coeffs["C_n_theta"],
            # Angular rate damping (q -> col 5, r -> col 6)
            (2, 5): coeffs["C_y_q"],
            (2, 6): coeffs["C_y_r"],
            (3, 5): coeffs["C_z_q"],
            (3, 6): coeffs["C_z_r"],
            (5, 5): coeffs["C_m_q"],
            (5, 6): coeffs["C_m_r"],
            (6, 5): coeffs["C_n_q"],
            (6, 6): coeffs["C_n_r"],
        }

        gyro_dict, aero_damping_dict, aero_stiff_dict = generate_whirl_flutter_dictionaries(
            omega=omega, Ixx=Ixx, rho=rho, V=V, D=D, C_k=C_k, C_b=C_b
        )

        # Flight condition scalars
        q = 0.5 * rho * V**2
        S = math.pi * (D / 2.0) ** 2

        # 1. Gyroscopic matrix is skew-symmetric: (5,6) = +Ixx*omega, (6,5) = -Ixx*omega
        self.assertEqual(set(gyro_dict.keys()), {(5, 6), (6, 5)})
        self.assertAlmostEqual(gyro_dict[(5, 6)], Ixx * omega, places=10)
        self.assertAlmostEqual(gyro_dict[(6, 5)], -Ixx * omega, places=10)

        # 2. Aerodynamic stiffness scaling (forces: q*S, moments: q*S*D)
        self.assertEqual(set(aero_stiff_dict.keys()), set(C_k.keys()))
        self.assertAlmostEqual(aero_stiff_dict[(3, 5)], coeffs["C_z_theta"] * q * S, places=10)
        self.assertAlmostEqual(aero_stiff_dict[(5, 5)], coeffs["C_m_theta"] * q * S * D, places=10)
        self.assertAlmostEqual(aero_stiff_dict[(5, 6)], coeffs["C_m_psi"] * q * S * D, places=10)

        # 3. Aerodynamic damping scaling
        self.assertEqual(set(aero_damping_dict.keys()), set(C_b.keys()))
        # col == 2 applies n = -1 sign flip
        self.assertAlmostEqual(aero_damping_dict[(3, 2)], -coeffs["C_z_psi"] * (q * S) / V, places=10)
        self.assertAlmostEqual(aero_damping_dict[(5, 2)], -coeffs["C_m_psi"] * (q * S * D) / V, places=10)
        # col == 3 applies n = +1
        self.assertAlmostEqual(aero_damping_dict[(3, 3)], coeffs["C_z_theta"] * (q * S) / V, places=10)
        self.assertAlmostEqual(aero_damping_dict[(5, 3)], coeffs["C_m_theta"] * (q * S * D) / V, places=10)
        # Angular rates (col in [4, 5, 6])
        self.assertAlmostEqual(aero_damping_dict[(3, 5)], coeffs["C_z_q"] * (q * S * D) / (2.0 * V), places=10)
        self.assertAlmostEqual(aero_damping_dict[(5, 5)], coeffs["C_m_q"] * (q * S * D**2) / (2.0 * V), places=10)
        self.assertAlmostEqual(aero_damping_dict[(6, 6)], coeffs["C_n_r"] * (q * S * D**2) / (2.0 * V), places=10)


if __name__ == "__main__":
    unittest.main(verbosity=2)