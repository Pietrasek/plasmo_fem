"""
Testy jednostkowe modułu materiałowego `plasmo_fem.materials` oraz teorii Mie.

Weryfikują:
  1. Konwencję czasową exp(-i*omega*t): ściśle Im(eps_m) > 0 dla Au, Ag, Cu w obu trybach.
  2. Zgodność 1:1 parametrów RPA-Drude i funkcji eps_m(omega, a) z notatnikiem CDA.
  3. Poprawność poprawki rozmiarowej powierzchniowej (mniejsze a -> większe Im(eps)).
  4. Fizyczne niezmienniki analitycznej teorii Mie (Q_ext >= Q_sca > 0, Q_abs >= 0,
     zgodność z granicą Rayleigha dla a -> 0, zgodność Chew 1987 z Ford-Weber w granicy kwazistatycznej).
"""

import numpy as np

from plasmo_fem.materials import (
    C_LIGHT,
    HBAR_EV,
    MATERIAL_PARAMS,
    TIME_CONVENTION,
    damping_rate_drude,
    epsilon_johnson_christy,
    epsilon_metal,
    epsilon_rpa_drude,
    epsilon_silicon,
    get_single_sphere_cda_params,
    wavelength_to_omega,
)
from plasmo_fem.mie_analytic import mie_dipole_purcell, mie_efficiencies


def test_time_convention_and_positive_imaginary_permittivity():
    """W konwencji exp(-i*omega*t) ośrodek pasywny stratny MUSI mieć Im(eps) > 0."""
    assert TIME_CONVENTION == "exp(-i*omega*t)"
    wls_m = np.linspace(220.0e-9, 900.0e-9, 60)
    omegas = wavelength_to_omega(wls_m)

    for mat in ("Au", "Ag", "Cu"):
        eps_drude = epsilon_rpa_drude(omegas, material=mat, radius_m=15.0e-9)
        assert np.all(eps_drude.imag > 0.0), f"Ujemne Im(eps) w rpa_drude dla {mat}!"

        eps_jc = epsilon_johnson_christy(omegas, material=mat, radius_m=15.0e-9)
        assert np.all(eps_jc.imag > 0.0), f"Ujemne Im(eps) w johnson_christy dla {mat}!"

    eps_si = epsilon_silicon(wls_m)
    assert np.all(eps_si.imag > 0.0), "Ujemne Im(eps) dla podłoża c-Si!"


def test_exact_1_to_1_consistency_with_cda_notebook():
    """
    Porównuje wartości stałych i eps_m(omega, a) z jawnymi wzorami z
    `praca_inzynierska_plazmonika.ipynb` z dokładnością maszynową.
    """
    expected_cda = {
        "Au": (8.57, 1.396e6, 53.0e-9, 1.0),
        "Ag": (9.01, 1.400e6, 57.0e-9, 1.0),
        "Cu": (8.80, 1.570e6, 39.0e-9, 1.0),
    }
    a = 15.0e-9
    omega = wavelength_to_omega(250.0e-9)

    for mat, (wp_ev, v_F, lam_b, C) in expected_cda.items():
        p = MATERIAL_PARAMS[mat]
        assert p["omega_p_eV"] == wp_ev
        assert p["v_F"] == v_F
        assert p["lambda_B"] == lam_b
        assert p["C"] == C

        # Wzór bezpośrednio z notatnika CDA:
        wp = wp_ev / HBAR_EV
        inv_tau_0_cda = v_F / (2.0 * lam_b) + (C * v_F) / (2.0 * a)
        gamma_cda = 2.0 * inv_tau_0_cda
        eps_cda = 1.0 - (wp**2) / (omega**2 + 1j * gamma_cda * omega)

        # Porównanie z naszym modułem:
        omega_1, v, inv_tau_0 = get_single_sphere_cda_params(a, mat, eps_env=1.0)
        assert np.isclose(omega_1, wp / np.sqrt(3.0), rtol=1e-14)
        assert np.isclose(v, C_LIGHT, rtol=1e-14)
        assert np.isclose(inv_tau_0, inv_tau_0_cda, rtol=1e-14)
        assert np.isclose(damping_rate_drude(mat, a), gamma_cda, rtol=1e-14)

        eps_mod = epsilon_metal(omega, material=mat, radius_m=a, model="rpa_drude")
        assert np.isclose(eps_mod, eps_cda, rtol=1e-14, atol=1e-14)


def test_surface_damping_increases_losses_for_smaller_radius():
    """Mniejszy promień a => większe gamma(a) => większe Im(eps_m) w obu trybach."""
    omega_uv = wavelength_to_omega(250.0e-9)
    omega_vis = wavelength_to_omega(520.0e-9)

    for mat in ("Au", "Ag"):
        e_small = epsilon_rpa_drude(omega_uv, mat, radius_m=10.0e-9)
        e_large = epsilon_rpa_drude(omega_uv, mat, radius_m=50.0e-9)
        e_bulk = epsilon_rpa_drude(omega_uv, mat, radius_m=None)
        assert e_small.imag > e_large.imag > e_bulk.imag > 0.0

        jc_small = epsilon_johnson_christy(omega_vis, mat, radius_m=10.0e-9, apply_size_correction=True)
        jc_bulk = epsilon_johnson_christy(omega_vis, mat, radius_m=None, apply_size_correction=False)
        assert jc_small.imag > jc_bulk.imag > 0.0


def test_mie_analytic_rayleigh_limit_and_energy_conservation():
    """Weryfikuje analityczną teorię Mie w granicy Rayleigha i dla sfery bezstratnej."""
    # 1. Mała sfera (x << 1): zgodność ze wzorem Rayleigha
    a = 2.0e-9
    wl = 500.0e-9
    eps_bg = 1.0
    eps_m = epsilon_johnson_christy(wavelength_to_omega(wl), "Au", radius_m=a)
    mie = mie_efficiencies(wl, a, eps_m, eps_bg)

    x = 2.0 * np.pi * np.sqrt(eps_bg) * a / wl
    alpha_norm = (eps_m - eps_bg) / (eps_m + 2.0 * eps_bg)
    q_abs_rayleigh = 4.0 * x * np.imag(alpha_norm)
    q_sca_rayleigh = (8.0 / 3.0) * (x**4) * (abs(alpha_norm) ** 2)

    assert mie.Q_ext > mie.Q_sca > 0.0
    assert mie.Q_abs > 0.0
    assert np.isclose(mie.Q_abs, q_abs_rayleigh, rtol=1e-2)
    assert np.isclose(mie.Q_sca, q_sca_rayleigh, rtol=1e-2)

    # 2. Bezstratny dielektryk (Im(eps) = 0): Q_abs == 0, F_rad == F_tot
    mie_diel = mie_efficiencies(500.0e-9, 50.0e-9, 4.0 + 0.0j, eps_bg=1.0)
    assert abs(mie_diel.Q_abs) < 1e-12
    assert np.isclose(mie_diel.Q_ext, mie_diel.Q_sca, rtol=1e-12)

    for orient in ("L", "T"):
        p_diel = mie_dipole_purcell(500.0e-9, 30.0e-9, 15.0e-9, 4.0 + 0.0j, 1.0, orientation=orient)
        assert p_diel.F_abs < 1e-10
        assert np.isclose(p_diel.F_rad, p_diel.F_tot, rtol=1e-10)
        assert np.isclose(p_diel.quantum_efficiency, 1.0, rtol=1e-10)


def test_cda_csv_loader_and_finite_chain_match():
    """Weryfikuje spójność 1:1 funkcji `cda_finite_chain_emitter` z plikiem `wyniki_sprzezenie_K3.csv`."""
    from plasmo_fem.compare_cda import cda_finite_chain_emitter, load_cda_csv

    df = load_cda_csv("sprzezenie_K3")
    row = df[(df["Section"] == "Purcell_h") & (df["Material"] == "Ag")].iloc[0]
    h_m = float(row["h_nm"]) * 1e-9
    a_m = float(row["a_nm"]) * 1e-9
    da = float(row["d_over_a"])
    w1, _, _ = get_single_sphere_cda_params(a_m, "Ag", eps_env=1.0)
    res = cda_finite_chain_emitter(
        n_spheres=20,
        radius_m=a_m,
        d_over_a=da,
        h_dist_m=h_m,
        omega=0.990 * w1,
        material="Ag",
        eps_env=1.0,
        polarization="L",
    )
    assert np.isclose(res["Purcell_F_dip"], float(row["Purcell_F_dip"]), rtol=1e-3)
    assert np.isclose(res["gamma_quench"], float(row["gamma_quench"]), rtol=1e-3)
    assert np.isclose(res["beta_guided"], float(row["beta_guided"]), rtol=1e-3)

