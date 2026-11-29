"""
Testy jednostkowe postprocessingu (dopasowanie L_prop, detekcja fali stojącej, FWHM)
oraz modułu podłoża K6 (`build_substrate_chain_mesh`, `solve_dipole_regularized`,
wykluczenie `substrate_near` ze źródła prądowego i dodatniość strat P_Si, P_metal).
"""

import numpy as np

from plasmo_fem.geometry import build_substrate_chain_mesh
from plasmo_fem.materials import epsilon_metal, epsilon_silicon, wavelength_to_omega
from plasmo_fem.postprocess import (
    analyze_chain_decay,
    compute_sphere_absorption_profile,
    compute_substrate_absorption,
    fit_propagation_length_um,
)
from plasmo_fem.solver import PlasmonicFEMSolver


def test_fit_propagation_length_and_standing_wave_detection():
    """Sprawdza dokładność `fit_propagation_length_um` i `analyze_chain_decay`."""
    # 1. Czysty zanik wykładniczy: L_true = 0.250 um => dokładne odtworzenie i R^2 = 1.0
    z_nm = np.arange(10, dtype=float) * 45.0
    L_true_um = 0.250
    y_exp = np.exp(-z_nm / (L_true_um * 1e3))

    L_fit, r2 = fit_propagation_length_um(z_nm, y_exp, start_index=1, end_index=9)
    assert np.isclose(L_fit, L_true_um, rtol=1e-12)
    assert np.isclose(r2, 1.0, atol=1e-12)

    dec_exp = analyze_chain_decay(z_nm, y_exp, start_index=1, end_index=9)
    assert dec_exp["regime_flag"] == "exponential"
    assert np.isclose(dec_exp["L_prop_ols_um"], L_true_um, rtol=1e-12)
    assert np.isclose(dec_exp["fit_r2"], 1.0, atol=1e-12)

    # 2. Silna fala stojąca Fabry'ego–Pérota (naprzemienne strzałki i węzły na obwiedni 0.300 um)
    L_env_true = 0.300
    envelope = np.exp(-z_nm / (L_env_true * 1e3))
    modulation = np.array([1.0, 0.30, 1.0, 0.25, 1.0, 0.22, 1.0, 0.20, 1.0, 0.18])
    y_sw = envelope * modulation
    dec_sw = analyze_chain_decay(z_nm, y_sw, start_index=1, end_index=9)
    assert dec_sw["regime_flag"] == "standing_wave"
    assert dec_sw["fit_r2"] < 0.50
    assert dec_sw["n_peaks_env"] >= 3
    assert np.isclose(dec_sw["L_prop_env_um"], L_env_true, rtol=1e-6)
    assert dec_sw["env_r2"] > 0.999

    # 3. Profil niezanikający (jak w CDA przy d/a=2.2) musi zwracać flagę 'non_decaying'
    y_grow = np.array([1.0, 4.42, 2.57, 2.18, 4.64, 0.41, 5.39])
    dec_nd = analyze_chain_decay(np.arange(7, dtype=float) * 33.0, y_grow, start_index=1, end_index=6)
    assert dec_nd["regime_flag"] == "non_decaying"


def test_solve_dipole_regularized_excludes_substrate_and_gives_positive_losses():
    """
    Weryfikuje geometrię z podłożem c-Si (`build_substrate_chain_mesh`) i solver
    `solve_dipole_regularized`:
      1. Domena `substrate_near` NIE może znaleźć się w domenach całkowania źródła Gaussa.
      2. Dla pojedynczej sfery Ag nad c-Si w SiO2: P_metal > 0, P_Si > 0, skończone.
    """
    a_nm = 15.0
    wl_nm = 342.72
    eps_sio2 = 2.10
    eps_m = complex(epsilon_metal(wavelength_to_omega(wl_nm * 1e-9), "Ag", a_nm * 1e-9, "rpa_drude"))
    eps_si = complex(epsilon_silicon(wl_nm * 1e-9))

    bundle = build_substrate_chain_mesh(
        n_spheres=1,
        radius_nm=a_nm,
        d_over_a=3.0,
        h_spacer_nm=10.0,
        symmetry="half_x",
        h_metal_nm=a_nm / 2.5,
        h_near_nm=a_nm / 1.8,
        h_host_nm=38.0,
        h_sub_near_nm=8.0,
        h_sub_nm=24.0,
        h_pml_nm=44.0,
        h_pml_sub_nm=28.0,
        pad_xy_nm=52.0,
        pad_z_nm=52.0,
        sub_depth_nm=35.0,
        extra_z_neg_nm=22.0,
        pml_thickness_nm=50.0,
        curve_order=2,
        grading=0.60,
    )
    solver = PlasmonicFEMSolver(bundle, order=2, eliminate_internal=True)

    # Krytyczna asercja z audytu: źródło Gaussa NIGDY nie obejmuje `substrate_near`!
    src_mats = solver.get_regularized_source_materials()
    assert "host_near" in src_mats
    assert all("substrate" not in m for m in src_mats)
    assert "substrate_near" in set(bundle.mesh.GetMaterials())

    sol = solver.solve_dipole_regularized(
        wavelength_nm=wl_nm,
        eps_metal=eps_m,
        dipole_pos_nm=(0.0, 0.0, -(a_nm + 12.0)),
        eps_bg=eps_sio2,
        polarization="L",
        eps_substrate=eps_si,
        sigma_nm=2.8,
    )
    p_metal = float(np.sum(compute_sphere_absorption_profile(sol)))
    p_si = compute_substrate_absorption(sol)

    assert np.isfinite(p_metal) and p_metal > 0.0
    assert np.isfinite(p_si) and p_si > 0.0
    assert 0.05 < (p_si / p_metal) < 5.0
