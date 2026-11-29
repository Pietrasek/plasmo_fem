"""
Testy porównawcze redukcji symetrii 1/4 geometrii (PEC/PMC) względem pełnego modelu 3D.

Weryfikują:
  1. N=1 (pojedyncza nanosfera): fala płaska T (`quarter_xy`: x=0 PEC, y=0 PMC) oraz
     fala płaska L (`quarter_yz`: y=0 PMC, z=0 PEC) dają te same Q_ext, Q_sca, Q_abs
     co pełna siatka 3D przy ~4-krotnej redukcji liczby stopni swobody (DOF).
  2. N=3 (krótki nanołańcuch): dipol elektryczny podłużny L (`quarter_xy`: PMC/PMC)
     oraz poprzeczny T (`quarter_xy`: PEC/PMC) dają identyczne F_tot, F_abs, beta_guided
     i rozkład mocy na 3 nanosferach co pełna geometria 3D.
"""

import numpy as np
import pytest

from plasmo_fem.geometry import build_chain_mesh, build_single_sphere_mesh
from plasmo_fem.materials import epsilon_metal, wavelength_to_omega
from plasmo_fem.postprocess import compute_emitter_metrics, compute_scattering_metrics
from plasmo_fem.solver import PlasmonicFEMSolver


def test_single_sphere_quarter_vs_full_plane_wave_T_and_L():
    """Porównanie 1/4 symetrii (quarter_xy i quarter_yz) vs pełne 3D dla N=1 (fala płaska)."""
    a_nm = 15.0
    wl_nm = 252.0  # Lekko poza maksimum piku (stabilne porównanie na umiarkowanej siatce)
    eps_m = complex(epsilon_metal(wavelength_to_omega(wl_nm * 1e-9), "Au", a_nm * 1e-9, "rpa_drude"))

    common = dict(
        radius_nm=a_nm,
        h_metal_nm=a_nm / 3.5,
        h_near_nm=a_nm / 2.5,
        h_air_nm=26.0,
        h_pml_nm=28.0,
        r_mon_nm=60.0,
        r_pml_in_nm=95.0,
        r_pml_out_nm=180.0,
        pml_alpha=1.1j,
        curve_order=2,
    )

    b_full = build_single_sphere_mesh(symmetry="full", **common)
    b_qxy = build_single_sphere_mesh(symmetry="quarter_xy", **common)
    b_qyz = build_single_sphere_mesh(symmetry="quarter_yz", **common)

    sol_full_T = PlasmonicFEMSolver(b_full, order=2).solve_plane_wave(wl_nm, eps_m, 1.0, "T")
    sol_qxy_T = PlasmonicFEMSolver(b_qxy, order=2).solve_plane_wave(wl_nm, eps_m, 1.0, "T")
    sol_qyz_L = PlasmonicFEMSolver(b_qyz, order=2).solve_plane_wave(wl_nm, eps_m, 1.0, "L")

    m_full = compute_scattering_metrics(sol_full_T)
    m_qxy = compute_scattering_metrics(sol_qxy_T)
    m_qyz = compute_scattering_metrics(sol_qyz_L)

    # Sprawdzenie redukcji stopni swobody (~3.3x..4.2x)
    assert sol_full_T.ndof / sol_qxy_T.ndof > 3.0
    assert sol_full_T.ndof / sol_qyz_L.ndof > 3.0

    # Zgodność przekrojów czynnych < 2% (niezależne siatki 3D)
    assert abs(m_qxy.Q_ext - m_full.Q_ext) / m_full.Q_ext < 0.02
    assert abs(m_qxy.Q_abs - m_full.Q_abs) / m_full.Q_abs < 0.02
    assert abs(m_qyz.Q_ext - m_full.Q_ext) / m_full.Q_ext < 0.02
    assert abs(m_qyz.Q_abs - m_full.Q_abs) / m_full.Q_abs < 0.02


@pytest.fixture(scope="module")
def chain_N3_setup():
    """
    Wspólne siatki N=3 (full vs quarter_xy) z kubiczną krzywizną sfer (curve_order=3)
    oraz jednorazowo sfaktoryzowaną macierzą pełnego 3D (wspólną dla pol. L i T).
    """
    a_nm = 15.0
    wl_nm = 265.0
    eps_m = complex(epsilon_metal(wavelength_to_omega(wl_nm * 1e-9), "Au", a_nm * 1e-9, "rpa_drude"))
    common = dict(
        n_spheres=3,
        radius_nm=a_nm,
        d_over_a=3.0,
        anchor_mode="origin",
        h_metal_nm=a_nm / 3.0,
        h_near_nm=a_nm / 1.8,
        h_air_nm=36.0,
        h_pml_nm=40.0,
        r_near_xy_nm=a_nm + 6.0,
        pad_xy_nm=60.0,
        pad_z_nm=60.0,
        extra_z_neg_nm=22.0,
        extra_z_pos_nm=16.0,
        pml_thickness_nm=60.0,
        pml_alpha=1.2j,
        curve_order=3,
        grading=0.55,
    )
    b_full = build_chain_mesh(symmetry="full", **common)
    b_qxy = build_chain_mesh(symmetry="quarter_xy", **common)
    slv_full = PlasmonicFEMSolver(b_full, order=2, eliminate_internal=True)
    # W pełnym 3D warunek brzegowy ('outer') jest identyczny dla L i T -> 1 faktoryzacja!
    fact_full = slv_full.assemble_and_factorize(wl_nm, eps_m, 1.0, "dipole", "L")
    return b_full, b_qxy, slv_full, fact_full, wl_nm, eps_m


@pytest.mark.parametrize("polarization", ["L", "T"])
def test_chain_N3_quarter_vs_full_dipole_emitter(chain_N3_setup, polarization):
    """Porównanie 1/4 geometrii (PEC/PMC) vs pełne 3D dla łańcucha N=3 z dipolem L i T."""
    a_nm = 15.0
    h_nm = 12.0
    dipole_pos = (0.0, 0.0, -(a_nm + h_nm))
    b_full, b_qxy, slv_full, fact_full, wl_nm, eps_m = chain_N3_setup

    sol_full = slv_full.solve_dipole_scattered(
        wl_nm, eps_m, dipole_pos, eps_bg=1.0, polarization=polarization, factorized=fact_full
    )
    sol_qxy = PlasmonicFEMSolver(b_qxy, order=2, eliminate_internal=True).solve_dipole_scattered(
        wl_nm, eps_m, dipole_pos, eps_bg=1.0, polarization=polarization
    )

    em_full = compute_emitter_metrics(sol_full)
    em_qxy = compute_emitter_metrics(sol_qxy)

    assert sol_full.ndof / sol_qxy.ndof > 3.2
    assert abs(em_qxy.F_tot - em_full.F_tot) / em_full.F_tot < 0.015, (
        f"Pol {polarization}: F_tot quarter={em_qxy.F_tot:.3f} vs full={em_full.F_tot:.3f}"
    )
    assert abs(em_qxy.F_abs - em_full.F_abs) / em_full.F_abs < 0.02
    assert abs(em_qxy.beta_guided - em_full.beta_guided) < 0.015
    assert np.allclose(em_qxy.F_abs_per_sphere, em_full.F_abs_per_sphere, rtol=0.03)
