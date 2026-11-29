"""
ZŁOTY TEST WALIDACYJNY: Pełnofalowy 3D FEM (NGSolve HCurl) vs dokładna analityczna teoria Mie.

Weryfikuje:
  1. Zgodność Q_ext, Q_sca (objętościowo i ze strumienia Poyntinga) oraz Q_abs z dokładną
     teorią Mie (< 2% błędu na rezonansie plazmonowym RPA-Drude i w widmie widzialnym J-C).
  2. Znak fazy fali wychodzącej d(arg E_sc)/dr > 0 (exp(+i*k*r)) oraz wykładniczy zanik
     amplitudy w warstwie PML (konwencja czasowa exp(-i*omega*t)).
  3. Zgodność czynnika Purcella F_tot, F_rad i F_abs z dokładną pełnofalową teorią
     dipola przy sferze (Chew 1987) dla polaryzacji radialnej (L) i stycznej (T).
"""

import numpy as np
import pytest

from plasmo_fem.geometry import build_single_sphere_mesh
from plasmo_fem.materials import epsilon_metal, wavelength_to_omega
from plasmo_fem.mie_analytic import mie_dipole_purcell, mie_efficiencies
from plasmo_fem.postprocess import (
    compute_emitter_metrics,
    compute_scattering_metrics,
    sample_pml_radial_profile,
)
from plasmo_fem.solver import PlasmonicFEMSolver


@pytest.fixture(scope="module")
def single_sphere_quarter_bundle():
    """Wspólna siatka 1/4 dla testów Mie i PML (a = 15 nm, sferyczny PML z alpha = +1.0j)."""
    return build_single_sphere_mesh(
        radius_nm=15.0,
        symmetry="quarter_xy",
        h_metal_nm=15.0 / 4.5,
        h_near_nm=15.0 / 3.0,
        h_air_nm=20.0,
        h_pml_nm=20.0,
        r_mon_nm=65.0,
        r_pml_in_nm=105.0,
        r_pml_out_nm=215.0,
        pml_alpha=1.0j,
        curve_order=3,
    )


def test_mie_plane_wave_benchmark_and_pml_sign(single_sphere_quarter_bundle):
    """Sprawdza Q_ext, Q_sca, Q_abs vs Mie, bilans Poyntinga oraz zanik + znak fazy w PML."""
    a_nm = 15.0
    wl_nm = 242.0  # Blisko ostrego rezonansu LSP srebra w RPA-Drude
    eps_bg = 1.0
    eps_m = complex(epsilon_metal(wavelength_to_omega(wl_nm * 1e-9), "Ag", a_nm * 1e-9, "rpa_drude"))
    mie = mie_efficiencies(wl_nm * 1e-9, a_nm * 1e-9, eps_m, eps_bg)

    solver = PlasmonicFEMSolver(single_sphere_quarter_bundle, order=2, eliminate_internal=True)
    sol = solver.solve_plane_wave(wl_nm, eps_m, eps_bg=eps_bg, polarization="T")
    met = compute_scattering_metrics(sol)

    # 1. Ścisła dodatniość absorpcji i rozpraszania (potwierdzenie znaku Im(eps) > 0)
    assert met.Q_ext > 0.0 and met.Q_abs > 0.0 and met.Q_sca_vol > 0.0
    assert met.Q_sca_poynting is not None and met.Q_sca_poynting > 0.0

    # 2. Zgodność z dokładną teorią Mie < 2% na ostrym rezonansie
    err_ext = abs(met.Q_ext - mie.Q_ext) / mie.Q_ext
    err_sca = abs(met.Q_sca_vol - mie.Q_sca) / mie.Q_sca
    err_abs = abs(met.Q_abs - mie.Q_abs) / mie.Q_abs
    err_poynt = abs(met.Q_sca_poynting - mie.Q_sca) / mie.Q_sca
    assert err_ext < 0.02, f"Błąd Q_ext = {100*err_ext:.2f}% >= 2%"
    assert err_sca < 0.02, f"Błąd Q_sca = {100*err_sca:.2f}% >= 2%"
    assert err_abs < 0.02, f"Błąd Q_abs = {100*err_abs:.2f}% >= 2%"
    assert err_poynt < 0.025, f"Błąd Q_sca (Poynting) = {100*err_poynt:.2f}% >= 2.5%"

    # 3. Bilans energii: twierdzenie optyczne vs strumień Poyntinga
    assert met.energy_balance_rel_diff is not None and met.energy_balance_rel_diff < 0.02

    # 4. Weryfikacja PML: fala wychodząca exp(+i*k*r) -> d(phi)/dr > 0 i silne tłumienie w PML!
    pml = sample_pml_radial_profile(sol, n_points=50, direction=(0.0, 0.0, 1.0))
    k_expected = 2.0 * np.pi / wl_nm
    assert pml["dphi_dr_nm_inv"] > 0.5 * k_expected, (
        f"Zły znak fazy w polu rozproszonym: dphi/dr={pml['dphi_dr_nm_inv']:.4f}, oczekiwano ~+{k_expected:.4f}"
    )
    assert 0.0 < pml["pml_attenuation_ratio"] < 0.05, (
        f"Nieprawidłowe tłumienie w PML: ratio={pml['pml_attenuation_ratio']:.4f}"
    )
    pml_mask = pml["r_nm"] >= pml["R_pml_in_nm"]
    pml_amps = pml["E_sc_abs"][pml_mask]
    assert np.all(np.diff(pml_amps) <= 1e-6), "Amplituda w warstwie PML nie zanika monotonicznie!"


def test_mie_johnson_christy_visible_gold(single_sphere_quarter_bundle):
    """Walidacja trybu tablicowego `johnson_christy` w zakresie widzialnym (Au, lambda=520 nm)."""
    a_nm = 15.0
    wl_nm = 520.0
    eps_bg = 1.0
    eps_m = complex(
        epsilon_metal(
            wavelength_to_omega(wl_nm * 1e-9),
            material="Au",
            radius_m=a_nm * 1e-9,
            model="johnson_christy",
            apply_size_correction=True,
        )
    )
    assert eps_m.imag > 0.0 and eps_m.real < 0.0
    mie = mie_efficiencies(wl_nm * 1e-9, a_nm * 1e-9, eps_m, eps_bg)

    solver = PlasmonicFEMSolver(single_sphere_quarter_bundle, order=2, eliminate_internal=True)
    sol = solver.solve_plane_wave(wl_nm, eps_m, eps_bg=eps_bg, polarization="T")
    met = compute_scattering_metrics(sol)

    err_ext = abs(met.Q_ext - mie.Q_ext) / mie.Q_ext
    err_abs = abs(met.Q_abs - mie.Q_abs) / mie.Q_abs
    assert err_ext < 0.02, f"Błąd Q_ext (Au J-C 520 nm) = {100*err_ext:.2f}%"
    assert err_abs < 0.02, f"Błąd Q_abs (Au J-C 520 nm) = {100*err_abs:.2f}%"


@pytest.mark.parametrize("polarization", ["L", "T"])
def test_mie_dipole_purcell_chew_benchmark(single_sphere_quarter_bundle, polarization):
    """Porównuje 3D FEM `scattered_dipole` z dokładną teorią Chew (1987) dla L i T."""
    a_nm = 15.0
    h_nm = 10.0
    wl_nm = 242.0
    eps_bg = 1.0
    eps_m = complex(epsilon_metal(wavelength_to_omega(wl_nm * 1e-9), "Ag", a_nm * 1e-9, "rpa_drude"))
    chew = mie_dipole_purcell(wl_nm * 1e-9, a_nm * 1e-9, h_nm * 1e-9, eps_m, eps_bg, orientation=polarization)

    solver = PlasmonicFEMSolver(single_sphere_quarter_bundle, order=2, eliminate_internal=True)
    sol = solver.solve_dipole_scattered(
        wavelength_nm=wl_nm,
        eps_metal=eps_m,
        dipole_pos_nm=(0.0, 0.0, a_nm + h_nm),
        eps_bg=eps_bg,
        polarization=polarization,
    )
    em = compute_emitter_metrics(sol)

    err_tot = abs(em.F_tot - chew.F_tot) / chew.F_tot
    err_abs = abs(em.F_abs - chew.F_abs) / chew.F_abs
    err_rad = abs(em.F_rad - chew.F_rad) / chew.F_rad
    assert err_tot < 0.025, f"Pol {polarization}: błąd F_tot={100*err_tot:.2f}% (FEM={em.F_tot:.3f}, Chew={chew.F_tot:.3f})"
    assert err_abs < 0.025, f"Pol {polarization}: błąd F_abs={100*err_abs:.2f}% (FEM={em.F_abs:.3f}, Chew={chew.F_abs:.3f})"
    assert err_rad < 0.03, f"Pol {polarization}: błąd F_rad={100*err_rad:.2f}% (FEM={em.F_rad:.3f}, Chew={chew.F_rad:.3f})"
    # Pojedyncza sfera (N=1) MUSI mieć beta_guided == 0!
    assert em.beta_guided == 0.0


@pytest.mark.parametrize("orientation", ["L", "T"])
def test_mie_dipole_purcell_small_h_no_overflow(orientation):
    """
    Test regresyjny: sprawdza brak przepełnienia float64 (NaN/Inf) w `mie_dipole_purcell`
    dla małej odległości h = 2.5 nm (domyślne n_max=None) oraz zbieżność multipolową.
    """
    a_m = 15.0e-9
    h_m = 2.5e-9
    wl_m = 254.65e-9
    eps_m = complex(epsilon_metal(wavelength_to_omega(wl_m), "Ag", a_m, "rpa_drude"))

    res_auto = mie_dipole_purcell(wl_m, a_m, h_m, eps_m, eps_bg=1.0, orientation=orientation, n_max=None)
    res_n35 = mie_dipole_purcell(wl_m, a_m, h_m, eps_m, eps_bg=1.0, orientation=orientation, n_max=35)
    res_n55 = mie_dipole_purcell(wl_m, a_m, h_m, eps_m, eps_bg=1.0, orientation=orientation, n_max=55)

    for val in (res_auto.F_tot, res_auto.F_rad, res_auto.F_abs, res_auto.quantum_efficiency, res_auto.F_abs_higher_multipoles):
        assert np.isfinite(val) and val > 0.0

    # Pełna zbieżność bez utraty rzędów n=36..55 (< 1e-6 względem n_max=55)
    assert abs(res_auto.F_tot - res_n55.F_tot) / res_n55.F_tot < 1.0e-6
    assert abs(res_auto.F_abs - res_n55.F_abs) / res_n55.F_abs < 2.0e-6
    # Zgodność fizyczna względem uciętej sumy n_max=35 (wyższe multipole dają niewielki dodatni wkład ~1e-4)
    assert res_auto.F_tot >= res_n35.F_tot
    assert abs(res_auto.F_tot - res_n35.F_tot) / res_n35.F_tot < 5.0e-4
    # Dodatkowy skrajny test dla h = 1.0 nm — również brak NaN/Inf
    res_1nm = mie_dipole_purcell(wl_m, a_m, 1.0e-9, eps_m, eps_bg=1.0, orientation=orientation, n_max=None)
    assert np.isfinite(res_1nm.F_tot) and res_1nm.F_tot > res_auto.F_tot

