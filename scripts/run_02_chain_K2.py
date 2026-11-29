#!/usr/bin/env python3
"""
Skrypt 02 — Pełnofalowe symulacje referencyjne 3D FEM (zastępujące COMSOL)
dla skończonych metalicznych nanołańcuchów Ag i Au.

Warianty referencyjne (symetria 1/4 PEC/PMC):
  1. Ag, a = 15 nm, d/a = 3.0, N = 10, pol. L  (wariant flagowy: mapa dipolowa,
     mapa fali płaskiej |E|/|E_0|, widmo Q_ext(lambda) oraz profil poprzeczny FWHM vs lambda/2)
  2. Ag, a = 15 nm, d/a = 3.0, N = 10, pol. T  (kontrast polaryzacji L vs T w pełnym 3D FEM)
  3. Au, a = 15 nm, d/a = 3.0, N = 10, pol. L  (wariant rekomendowany technologicznie)
  4. Ag, a = 20 nm, d/a = 3.0, N = 10, pol. L  (większy promień — silniejsza retardacja)
  5. Ag, a = 15 nm, d/a = 2.2, N = 7,  pol. L  (ciasna szczelina 3 nm z lokalnym zagęszczeniem
     `h_gap <= 1.5 nm` + test zbieżności wzmocnienia hot-spotu)

Wyniki zapisywane są do:
  - outputs/dane_csv_fem/k2_summary_fem_vs_cda.csv
  - outputs/dane_csv_fem/k2_sphere_decay_profiles.csv
  - outputs/dane_csv_fem/k2_transverse_profiles_fwhm.csv
  - outputs/dane_csv_fem/k2_chain_spectrum_Ag_a15_da3_N10.csv
  - outputs/dane_csv_fem/k2_gap_convergence_da22.csv
  - outputs/wykresy_fem/R5_mapa_pola_*.png (300 DPI, fizyczna normalizacja)
  - outputs/wykresy_fem/K2_fala_plaska_mapa_i_widmo_Ag_a15_da3_N10.png (300 DPI)
  - outputs/wykresy_fem/K2_porownanie_FEM_vs_CDA.png (300 DPI)
"""

from __future__ import annotations

import gc
from pathlib import Path
import time

import numpy as np
import pandas as pd

from plasmo_fem.compare_cda import cda_finite_chain_emitter, load_cda_csv
from plasmo_fem.geometry import build_chain_mesh
from plasmo_fem.materials import (
    MATERIAL_PARAMS,
    epsilon_metal,
    get_single_sphere_cda_params,
    omega_to_wavelength,
    wavelength_to_omega,
)
from plasmo_fem.mie_analytic import mie_dipole_resonance_wavelength_m
from plasmo_fem.plotting import (
    plot_chain_field_and_decay,
    plot_k2_summary_comparison,
    plot_plane_wave_map_and_spectrum,
)
from plasmo_fem.postprocess import (
    analyze_chain_decay,
    compute_emitter_metrics,
    compute_scattering_metrics,
    sample_field_slice_2d,
    sample_gap_hotspots,
    sample_transverse_profile,
)
from plasmo_fem.solver import PlasmonicFEMSolver, eval_analytic_dipole_field_np


def _round_or_nan(val: float, ndigits: int = 4) -> float:
    return round(float(val), ndigits) if np.isfinite(val) else np.nan


def main() -> None:
    t0_all = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    csv_dir = root / "outputs" / "dane_csv_fem"
    fig_dir = root / "outputs" / "wykresy_fem"
    csv_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_rec = load_cda_csv("rekomendacje")

    configs = [
        {"tag": "Ag_a15_da3_N10_L", "material": "Ag", "a_nm": 15.0, "d_over_a": 3.0, "N": 10, "pol": "L", "make_map": True, "do_spectrum": True},
        {"tag": "Ag_a15_da3_N10_T", "material": "Ag", "a_nm": 15.0, "d_over_a": 3.0, "N": 10, "pol": "T", "make_map": False, "do_spectrum": False},
        {"tag": "Au_a15_da3_N10_L", "material": "Au", "a_nm": 15.0, "d_over_a": 3.0, "N": 10, "pol": "L", "make_map": True, "do_spectrum": False},
        {"tag": "Ag_a20_da3_N10_L", "material": "Ag", "a_nm": 20.0, "d_over_a": 3.0, "N": 10, "pol": "L", "make_map": False, "do_spectrum": False},
        {"tag": "Ag_a15_da22_N7_L", "material": "Ag", "a_nm": 15.0, "d_over_a": 2.2, "N": 7,  "pol": "L", "make_map": True, "do_spectrum": False},
    ]

    h_emit_nm = 12.0
    eps_bg = 1.0

    print("=" * 78)
    print("[02] PEŁNOFALOWE SYMULACJE 3D FEM NANOŁAŃCUCHÓW (ZAMIENNIK COMSOL)")
    print("=" * 78)

    summary_rows = []
    decay_rows = []
    transverse_rows = []
    gap_conv_rows = []

    # Bufor siatki dla pary Ag_a15_da3_N10 (pol. L i T dzielą tę samą geometrię quarter_xy!)
    shared_ag_n10_bundle = None

    for cfg in configs:
        tag = str(cfg["tag"])
        mat = str(cfg["material"])
        a_nm = float(cfg["a_nm"])
        da = float(cfg["d_over_a"])
        N = int(cfg["N"])
        pol = str(cfg["pol"])
        d_nm = da * a_nm
        freq_frac = 0.990 if pol == "L" else 0.975

        # 1) Częstość w modelu CDA: 0.990*omega_1 (L) lub 0.975*omega_1 (T)
        omega_1, _, _ = get_single_sphere_cda_params(a_nm * 1e-9, mat, eps_bg)
        omega_cda = freq_frac * omega_1
        wl_cda_nm = float(omega_to_wavelength(omega_cda) * 1e9)

        # 2) Częstość pełnofalowa FEM: to samo odstrojenie względne względem pełnofalowego rezonansu Mie
        wl_mie_res_m = mie_dipole_resonance_wavelength_m(a_nm * 1e-9, mat, eps_bg, model="rpa_drude")
        omega_mie = float(wavelength_to_omega(wl_mie_res_m))
        omega_fem = freq_frac * omega_mie
        wl_nm = float(omega_to_wavelength(omega_fem) * 1e9)
        redshift_nm = wl_nm - wl_cda_nm
        eps_m = complex(epsilon_metal(omega_fem, mat, a_nm * 1e-9, model="rpa_drude"))

        print(
            f"\n--- [{tag}] {mat}, a={a_nm:.0f} nm, d/a={da:.1f}, N={N}, pol={pol} | "
            f"lambda_FEM={wl_nm:.2f} nm (lambda_CDA={wl_cda_nm:.2f} nm, redshift={redshift_nm:+.2f} nm) ---"
        )

        # ------------------------------------------------------------------
        # (A) POBUDZENIE LOKALNYM DIPOLEM (quarter_xy: PMC/PMC dla L, PEC/PMC dla T)
        # ------------------------------------------------------------------
        if da < 2.5:
            # Ciasna szczelina (3.0 nm): lokalne zagęszczenie szczelin h_gap = 1.45 nm (>= 2 el./szczelinę)
            h_metal = 2.9
            h_near = 5.0
            h_gap = 1.45
        else:
            h_metal = a_nm / 3.4
            h_near = a_nm / 2.2
            h_gap = None

        if tag == "Ag_a15_da3_N10_T" and shared_ag_n10_bundle is not None:
            b_dip = shared_ag_n10_bundle
            shared_ag_n10_bundle = None
        else:
            b_dip = build_chain_mesh(
                n_spheres=N,
                radius_nm=a_nm,
                d_over_a=da,
                symmetry="quarter_xy",
                anchor_mode="origin",
                h_metal_nm=h_metal,
                h_near_nm=h_near,
                h_gap_nm=h_gap,
                h_air_nm=35.0,
                h_pml_nm=40.0,
                r_near_xy_nm=a_nm + 5.5,
                pad_xy_nm=82.0,
                pad_z_nm=82.0,
                extra_z_neg_nm=h_emit_nm + 14.0,
                extra_z_pos_nm=18.0,
                pml_thickness_nm=78.0,
                pml_alpha=1.2j,
                curve_order=3,
                grading=0.52,
            )
            if tag == "Ag_a15_da3_N10_L":
                shared_ag_n10_bundle = b_dip

        slv_dip = PlasmonicFEMSolver(b_dip, order=2, eliminate_internal=True)
        z_A = -(a_nm + h_emit_nm)
        z_B = (N - 1) * d_nm + a_nm + h_emit_nm

        fact_dip = slv_dip.assemble_and_factorize(
            wavelength_nm=wl_nm,
            eps_metal=eps_m,
            eps_bg=eps_bg,
            excitation="dipole",
            polarization=pol,
        )
        sol_dip = slv_dip.solve_dipole_scattered(
            wavelength_nm=wl_nm,
            eps_metal=eps_m,
            dipole_pos_nm=(0.0, 0.0, z_A),
            eps_bg=eps_bg,
            polarization=pol,
            factorized=fact_dip,
        )
        em_fem = compute_emitter_metrics(sol_dip, emitter_B_pos_nm=(0.0, 0.0, z_B))
        ndof_dip = int(sol_dip.ndof)

        cda_fin = cda_finite_chain_emitter(
            n_spheres=N,
            radius_m=a_nm * 1e-9,
            d_over_a=da,
            h_dist_m=h_emit_nm * 1e-9,
            omega=omega_cda,
            material=mat,
            eps_env=eps_bg,
            polarization=pol,
        )

        p_fem_norm = em_fem.F_abs_per_sphere / max(float(em_fem.F_abs_per_sphere[0]), 1e-30)
        p_cda_norm = np.asarray(cda_fin["P_abs_spheres_norm"], dtype=float)
        z_spheres = b_dip.sphere_centers_nm[:, 2].copy()

        dec_fem = analyze_chain_decay(z_spheres, p_fem_norm, start_index=1, end_index=N - 1)
        dec_cda = analyze_chain_decay(z_spheres, p_cda_norm, start_index=1, end_index=N - 1)

        rec_match = df_rec[
            (df_rec["Material"] == mat)
            & (np.isclose(df_rec["a_nm"], a_nm))
            & (np.isclose(df_rec["d_over_a"], da))
            & (df_rec["Otoczenie"] == "Powietrze")
            & (df_rec["Polaryzacja"] == pol)
        ]
        L_cda_inf_um = float(rec_match["max_L_prop_um"].iloc[0]) if len(rec_match) > 0 else np.nan

        e_ref_dip = float(
            np.linalg.norm(
                eval_analytic_dipole_field_np(
                    (0.0, 0.0, z_A + d_nm), (0.0, 0.0, z_A), sol_dip.k0_nm, eps_bg, pol
                )
            )
        )

        print(
            f"  [Dipol {pol}] tets={b_dip.mesh.ne}, DOFs={ndof_dip}, t={fact_dip.factorize_time_s + sol_dip.solve_time_s:.2f}s | "
            f"F_tot={em_fem.F_tot:.2f} (CDA={cda_fin['Gamma_tot']:.2f}) | "
            f"beta_g={em_fem.beta_guided:.3f} (CDA={cda_fin['beta_guided']:.3f}) | T_end={dec_fem['T_end']:.3f}"
        )
        print(
            f"            L_OLS FEM={dec_fem['L_prop_ols_um']:.3f} um (R^2={dec_fem['fit_r2']:.3f}, {dec_fem['regime_flag']}) | "
            f"L_env={dec_fem['L_prop_env_um']:.3f} um (R^2={dec_fem['env_r2']:.3f}) | CDA(N=inf)={L_cda_inf_um:.3f} um"
        )

        # Profil poprzeczny i konfinacja poddyfrakcyjna FWHM vs lambda/2
        mid_gap_idx = N // 2 - 1
        z_mid_gap = 0.5 * float(z_spheres[mid_gap_idx] + z_spheres[mid_gap_idx + 1])
        z_mid_sph = float(z_spheres[mid_gap_idx + 1])
        prof_gap = sample_transverse_profile(sol_dip, z_pos_nm=z_mid_gap, t_max_nm=75.0, n_half_points=101, axis="x")
        prof_sph = sample_transverse_profile(sol_dip, z_pos_nm=z_mid_sph, t_max_nm=75.0, n_half_points=101, axis="x")

        print(
            f"            [FWHM @ z_gap={z_mid_gap:.1f} nm] FWHM_|E|^2 = {prof_gap['fwhm_I_nm']:.1f} nm, "
            f"FWHM_|E| = {prof_gap['fwhm_E_nm']:.1f} nm vs lambda/2 = {prof_gap['diffraction_limit_nm']:.1f} nm "
            f"(konfinacja {prof_gap['confinement_ratio_I']:.1f}x)"
        )

        if tag in ("Ag_a15_da3_N10_L", "Ag_a15_da3_N10_T", "Au_a15_da3_N10_L"):
            for loc_name, prof in [("mid_gap", prof_gap), ("mid_sphere", prof_sph)]:
                for tv, ea, en, inorm in zip(prof["t_nm"], prof["E_abs"], prof["E_norm"], prof["I_norm"]):
                    transverse_rows.append({
                        "Tag": tag,
                        "Material": mat,
                        "Polarization": pol,
                        "Location": loc_name,
                        "z_pos_nm": round(float(prof["z_pos_nm"]), 2),
                        "wavelength_nm": round(wl_nm, 2),
                        "t_nm": round(float(tv), 3),
                        "E_abs": float(ea),
                        "E_norm": float(en),
                        "I_norm": float(inorm),
                        "fwhm_E_nm": round(float(prof["fwhm_E_nm"]), 3),
                        "fwhm_I_nm": round(float(prof["fwhm_I_nm"]), 3),
                        "diffraction_limit_nm": round(float(prof["diffraction_limit_nm"]), 2),
                        "confinement_ratio_E": round(float(prof["confinement_ratio_E"]), 3),
                        "confinement_ratio_I": round(float(prof["confinement_ratio_I"]), 3),
                    })

        # Generowanie mapy 2D |E| / |E_dip,vac(d)| PRZED zwolnieniem pamięci `sol_dip`!
        if cfg["make_map"]:
            z_lo = float(z_A - 18.0)
            z_hi = float(z_spheres[-1] + a_nm + 28.0)
            t_max = float(max(3.2 * a_nm, 48.0))
            x_arr, z_arr, e_mag = sample_field_slice_2d(
                sol_dip,
                z_range_nm=(z_lo, z_hi),
                transverse_range_nm=(-t_max, t_max),
                nz=200,
                nt=75,
                plane="xz",
                use_total_field=True,
                exclude_dipole_radius_nm=2.2,
            )
            e_norm = e_mag / max(e_ref_dip, 1e-30)
            vmin_map = 0.05 if da < 2.5 else 0.35
            fig_path = fig_dir / f"R5_mapa_pola_{tag}.png"
            plot_chain_field_and_decay(
                x_grid_nm=x_arr,
                z_grid_nm=z_arr,
                e_norm_2d=e_norm,
                sphere_centers_z_nm=z_spheres,
                radius_nm=a_nm,
                sphere_indices=np.arange(1, N + 1),
                fem_decay_norm=p_fem_norm,
                cda_decay_norm=p_cda_norm,
                L_prop_fem_um=float(dec_fem["L_prop_ols_um"]),
                L_prop_cda_um=float(dec_cda["L_prop_ols_um"]),
                out_path=fig_path,
                title=(
                    rf"Rozkład pola 3D FEM i propagacja plazmono-polarytonu — "
                    rf"{MATERIAL_PARAMS[mat]['name']}, $a={a_nm:.0f}$ nm, $d/a={da:.1f}$, "
                    rf"$N={N}$, pol. {pol} ($\lambda={wl_nm:.1f}$ nm)"
                ),
                vmin=vmin_map,
                vmax=max(float(np.percentile(e_norm, 99.4)), 12.0),
                dipole_z_nm=z_A,
                plane_axis_label=r"Współrzędna poprzeczna $x$ [nm]",
                panel_a_title=r"A. Mapa 2D pola $|\mathbf{E}| / |\mathbf{E}_{\mathrm{dip,vac}}(d)|$ i hot-spoty w szczelinach",
                colorbar_label=r"$|\mathbf{E}| / |\mathbf{E}_{\mathrm{dip,vac}}(d)|$ (skala log.)",
                R2_fem=float(dec_fem["fit_r2"]),
                L_prop_env_fem_um=float(dec_fem["L_prop_env_um"]),
                env_r2_fem=float(dec_fem["env_r2"]),
                regime_fem=str(dec_fem["regime_flag"]),
                regime_cda=str(dec_cda["regime_flag"]),
            )
            print(f"  [OK] Zapisano mapę pola (300 DPI): {fig_path}")

        # ------------------------------------------------------------------
        # (B) POBUDZENIE FALĄ PŁASKĄ (zwolnienie faktoryzacji dipolowej przed L!)
        # ------------------------------------------------------------------
        if pol == "T":
            b_pw = b_dip
            slv_pw = slv_dip
            sol_pw = slv_pw.solve_plane_wave(wl_nm, eps_m, eps_bg=eps_bg, polarization="T", factorized=fact_dip)
            del fact_dip, sol_dip
        else:
            del fact_dip, sol_dip, slv_dip
            if tag != "Ag_a15_da3_N10_L":
                del b_dip
            gc.collect()
            b_pw = build_chain_mesh(
                n_spheres=N,
                radius_nm=a_nm,
                d_over_a=da,
                symmetry="quarter_yz",
                anchor_mode="centered",
                h_metal_nm=h_metal,
                h_near_nm=h_near,
                h_gap_nm=h_gap,
                h_air_nm=35.0,
                h_pml_nm=40.0,
                r_near_xy_nm=a_nm + 5.5,
                pad_xy_nm=68.0,
                pad_z_nm=68.0,
                extra_z_neg_nm=18.0,
                extra_z_pos_nm=18.0,
                pml_thickness_nm=66.0,
                pml_alpha=1.2j,
                curve_order=3,
                grading=0.52,
            )
            slv_pw = PlasmonicFEMSolver(b_pw, order=2, eliminate_internal=True)
            sol_pw = slv_pw.solve_plane_wave(wl_nm, eps_m, eps_bg=eps_bg, polarization="L")

        met_pw = compute_scattering_metrics(sol_pw)
        hot = sample_gap_hotspots(sol_pw, n_points_per_gap=25)
        ndof_pw = int(sol_pw.ndof)
        print(
            f"  [Fala  {pol}] tets={b_pw.mesh.ne}, DOFs={ndof_pw}, t={sol_pw.solve_time_s:.2f}s | "
            f"Q_ext={met_pw.Q_ext:.3f}, Q_abs={met_pw.Q_abs:.3f} | "
            f"Hot-spot max |E|/|E0| = {hot['hotspot_max']:.2f}x (środek szczeliny: {hot['gap_center_mean']:.2f}x)"
        )

        # Test zbieżności hot-spotu dla ciasnej szczeliny d/a = 2.2
        if tag == "Ag_a15_da22_N7_L":
            ne_ref = int(b_pw.mesh.ne)
            del slv_pw, sol_pw, b_pw
            gc.collect()
            b_pw_coarse = build_chain_mesh(
                n_spheres=N,
                radius_nm=a_nm,
                d_over_a=da,
                symmetry="quarter_yz",
                anchor_mode="centered",
                h_metal_nm=a_nm / 3.7,
                h_near_nm=5.2,
                h_gap_nm=None,
                h_air_nm=35.0,
                h_pml_nm=40.0,
                r_near_xy_nm=a_nm + 5.5,
                pad_xy_nm=68.0,
                pad_z_nm=68.0,
                extra_z_neg_nm=18.0,
                extra_z_pos_nm=18.0,
                pml_thickness_nm=66.0,
                pml_alpha=1.2j,
                curve_order=3,
                grading=0.52,
            )
            sol_pw_c = PlasmonicFEMSolver(b_pw_coarse, order=2, eliminate_internal=True).solve_plane_wave(
                wl_nm, eps_m, eps_bg=eps_bg, polarization="L"
            )
            met_c = compute_scattering_metrics(sol_pw_c)
            hot_c = sample_gap_hotspots(sol_pw_c, n_points_per_gap=25)
            for lbl_g, hm_g, hg_g, ne_g, nd_g, mt_g, ht_g in [
                ("coarse_no_gap_zone", a_nm / 3.7, np.nan, int(b_pw_coarse.mesh.ne), int(sol_pw_c.ndof), met_c, hot_c),
                ("refined_gap_1.45nm", h_metal, h_gap, ne_ref, ndof_pw, met_pw, hot),
            ]:
                gap_conv_rows.append({
                    "mesh_label": lbl_g,
                    "h_metal_nm": round(float(hm_g), 3),
                    "h_gap_nm": round(float(hg_g), 3) if np.isfinite(hg_g) else np.nan,
                    "n_tets": ne_g,
                    "ndof": nd_g,
                    "Q_ext_pw_L": round(mt_g.Q_ext, 4),
                    "Q_abs_pw_L": round(mt_g.Q_abs, 4),
                    "hotspot_enhancement_max": round(ht_g["hotspot_max"], 3),
                    "gap_center_enhancement_mean": round(ht_g["gap_center_mean"], 3),
                })
            rel_hot = 100.0 * abs(hot["hotspot_max"] - hot_c["hotspot_max"]) / max(hot["hotspot_max"], 1e-12)
            print(
                f"  [Zbieżność szczeliny d/a=2.2] coarse={hot_c['hotspot_max']:.2f}x ({sol_pw_c.ndof} DOF) "
                f"vs refined(h_gap=1.45nm)={hot['hotspot_max']:.2f}x ({ndof_pw} DOF) | diff={rel_hot:.2f}%"
            )
            del b_pw_coarse, sol_pw_c
            gc.collect()
        elif cfg["do_spectrum"]:
            # Dla wariantu flagowego: mapa 2D fali płaskiej |E|/|E0| + pełne widmo odpowiedzi łańcucha (236..296 nm)
            print(f"  [Widmo łańcucha {tag}] Obliczanie widma Q_ext(lambda) i mapy 2D fali płaskiej |E|/|E0|...")
            spec_wls = [236.0, 246.0, round(wl_nm, 2), 264.0, 272.0, 280.0, 288.0, 296.0]
            chain_spec_rows = []
            for wl_s in spec_wls:
                if abs(wl_s - wl_nm) < 0.05:
                    mt_s = met_pw
                    ht_s = hot
                    t_s = sol_pw.solve_time_s
                else:
                    om_s = float(wavelength_to_omega(wl_s * 1e-9))
                    eps_s = complex(epsilon_metal(om_s, mat, a_nm * 1e-9, "rpa_drude"))
                    sol_s = slv_pw.solve_plane_wave(float(wl_s), eps_s, eps_bg=eps_bg, polarization="L")
                    mt_s = compute_scattering_metrics(sol_s)
                    ht_s = sample_gap_hotspots(sol_s, n_points_per_gap=21)
                    t_s = sol_s.solve_time_s
                    del sol_s
                chain_spec_rows.append({
                    "wavelength_nm": float(wl_s),
                    "Q_ext": round(mt_s.Q_ext, 4),
                    "Q_sca": round(mt_s.Q_sca_vol, 4),
                    "Q_abs": round(mt_s.Q_abs, 4),
                    "hotspot_max": round(ht_s["hotspot_max"], 3),
                    "solve_time_s": round(t_s, 2),
                })
                print(
                    f"    lambda={wl_s:6.2f} nm | Q_ext={mt_s.Q_ext:6.3f}, Q_abs={mt_s.Q_abs:5.3f}, "
                    f"hot-spot={ht_s['hotspot_max']:5.2f}x (t={t_s:.1f}s)"
                )
            chain_spec_df = pd.DataFrame(chain_spec_rows).sort_values("wavelength_nm")
            chain_spec_df.to_csv(csv_dir / "k2_chain_spectrum_Ag_a15_da3_N10.csv", index=False)

            z_c_pw = b_pw.sphere_centers_nm[:, 2]
            y_pw, z_pw, e_pw_2d = sample_field_slice_2d(
                sol_pw,
                z_range_nm=(float(z_c_pw[0] - a_nm - 22.0), float(z_c_pw[-1] + a_nm + 22.0)),
                transverse_range_nm=(-48.0, 48.0),
                nz=200,
                nt=75,
                plane="yz",
                use_total_field=True,
            )
            pw_fig = plot_plane_wave_map_and_spectrum(
                x_grid_nm=y_pw,
                z_grid_nm=z_pw,
                e_enh_2d=e_pw_2d,
                sphere_centers_z_nm=z_c_pw,
                radius_nm=a_nm,
                spectrum_df=chain_spec_df,
                wl_oper_nm=wl_nm,
                wl_mie_nm=float(wl_mie_res_m * 1e9),
                out_path=fig_dir / "K2_fala_plaska_mapa_i_widmo_Ag_a15_da3_N10.png",
                material=mat,
                d_over_a=da,
                n_spheres=N,
            )
            print(f"  [OK] Zapisano mapę fali płaskiej i widmo (300 DPI): {pw_fig}")
            del b_pw, slv_pw, sol_pw
            gc.collect()
        else:
            del b_pw, slv_pw, sol_pw
            gc.collect()

        summary_rows.append({
            "Tag": tag,
            "Material": mat,
            "Polarization": pol,
            "a_nm": a_nm,
            "d_over_a": da,
            "N_spheres": N,
            "wavelength_fem_nm": round(wl_nm, 2),
            "wavelength_cda_nm": round(wl_cda_nm, 2),
            "redshift_ret_nm": round(redshift_nm, 2),
            "ndof_dipole": ndof_dip,
            "ndof_planewave": ndof_pw,
            "E_ref_dipole_vac_d": float(e_ref_dip),
            "L_prop_fem_um": _round_or_nan(float(dec_fem["L_prop_ols_um"]), 4),
            "fit_r2_fem": round(float(dec_fem["fit_r2"]), 4),
            "L_prop_env_fem_um": _round_or_nan(float(dec_fem["L_prop_env_um"]), 4),
            "env_r2_fem": round(float(dec_fem["env_r2"]), 4),
            "regime_fem": str(dec_fem["regime_flag"]),
            "T_end_fem": round(float(dec_fem["T_end"]), 4),
            "T_far_half_fem": round(float(dec_fem["T_far_half"]), 4),
            "L_prop_cda_finite_um": _round_or_nan(float(dec_cda["L_prop_ols_um"]), 4),
            "fit_r2_cda": round(float(dec_cda["fit_r2"]), 4),
            "L_prop_env_cda_um": _round_or_nan(float(dec_cda["L_prop_env_um"]), 4),
            "regime_cda": str(dec_cda["regime_flag"]),
            "T_end_cda": round(float(dec_cda["T_end"]), 4),
            "L_prop_cda_inf_um": round(L_cda_inf_um, 4) if np.isfinite(L_cda_inf_um) else np.nan,
            "F_tot_fem": round(em_fem.F_tot, 3),
            "Gamma_tot_cda": round(float(cda_fin["Gamma_tot"]), 3),
            "beta_guided_fem": round(em_fem.beta_guided, 4),
            "beta_guided_cda": round(float(cda_fin["beta_guided"]), 4),
            "J_AB_fem": round(em_fem.J_AB, 4) if em_fem.J_AB is not None else np.nan,
            "J_AB_cda": round(float(cda_fin["J_AB"]), 4),
            "Gamma_AB_fem": round(em_fem.Gamma_AB, 4) if em_fem.Gamma_AB is not None else np.nan,
            "Gamma_AB_cda": round(float(cda_fin["Gamma_AB"]), 4),
            "Q_ext_pw": round(met_pw.Q_ext, 4),
            "Q_abs_pw": round(met_pw.Q_abs, 4),
            "hotspot_enhancement_max": round(hot["hotspot_max"], 3),
            "gap_center_enhancement_mean": round(hot["gap_center_mean"], 3),
            "fwhm_gap_E_nm": round(float(prof_gap["fwhm_E_nm"]), 2),
            "fwhm_gap_I_nm": round(float(prof_gap["fwhm_I_nm"]), 2),
            "diffraction_limit_nm": round(float(prof_gap["diffraction_limit_nm"]), 2),
            "confinement_ratio_I": round(float(prof_gap["confinement_ratio_I"]), 2),
        })

        for l_idx in range(N):
            decay_rows.append({
                "Tag": tag,
                "Material": mat,
                "Polarization": pol,
                "a_nm": a_nm,
                "d_over_a": da,
                "N_spheres": N,
                "sphere_index": l_idx + 1,
                "z_nm": float(z_spheres[l_idx]),
                "P_abs_norm_fem": float(p_fem_norm[l_idx]),
                "P_abs_norm_cda": float(p_cda_norm[l_idx]),
                "F_abs_sphere_fem": float(em_fem.F_abs_per_sphere[l_idx]),
            })

    summary_df = pd.DataFrame(summary_rows)
    decay_df = pd.DataFrame(decay_rows)
    transverse_df = pd.DataFrame(transverse_rows)
    gap_conv_df = pd.DataFrame(gap_conv_rows)

    summary_df.to_csv(csv_dir / "k2_summary_fem_vs_cda.csv", index=False)
    decay_df.to_csv(csv_dir / "k2_sphere_decay_profiles.csv", index=False)
    transverse_df.to_csv(csv_dir / "k2_transverse_profiles_fwhm.csv", index=False)
    gap_conv_df.to_csv(csv_dir / "k2_gap_convergence_da22.csv", index=False)

    flag_trans = transverse_df[transverse_df["Tag"] == "Ag_a15_da3_N10_L"]
    comp_fig = plot_k2_summary_comparison(summary_df, flag_trans, fig_dir / "K2_porownanie_FEM_vs_CDA.png")
    print(f"\n[OK] Zapisano wykres zbiorczy (300 DPI): {comp_fig}")
    print(f"[OK] Całkowity czas Modułu K2: {time.perf_counter() - t0_all:.1f} s")


if __name__ == "__main__":
    main()
