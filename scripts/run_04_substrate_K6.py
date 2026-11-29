#!/usr/bin/env python3
"""
Skrypt 04 — Pełnofalowa weryfikacja 3D FEM wpływu absorbującego podłoża
krzemowego (c-Si) oraz grubości warstwy dystansowej SiO2 (h_spacer) na straty
niepromieniste i transmisję wzdłuż metalicznego nanołańcucha.

Porównuje wyniki pełnofalowe 3D FEM (sformułowanie pola całkowitego ze zregularyzowanym
dipolem prądowym wykluczającym domeny krzemu, symetria 1/2 `half_x` z PMC na x=0)
z modelem FGR Jacaka (2019) zapisanym w `wyniki_podloze_K6.csv`.

Uwagi metodyczne:
  1. W równaniach Maxwella z modelem Drudego (eps_inf = 1) zanurzonym w SiO2 (eps_d = 2.10),
     pełnofalowy rezonans dipolowy Mie nanosfery Ag (a = 15 nm) leży przy ~339.3 nm,
     a częstość robocza w paśmie prowadzonym wynosi omega = 0.990 * omega_mie (lambda = 342.72 nm).
  2. Przy lambda = 342.72 nm krzem c-Si ma n + ik = 5.29 + 3.03i (lambda_Si = 64.8 nm,
     głębokość wnikania mocy delta_I = 9.0 nm). Siatka finalna spełnia:
     h_sub_near <= 5.0 nm, h_sub <= 16.0 nm, h_pml_sub <= 20.0 nm, co weryfikuje
     3-poziomowy test zbieżności zapisywany do `val_04_k6_si_mesh_convergence.csv`.
  3. Dla h_spacer = 0 nm geometria wprowadza minimalny odstęp numeryczny h_eff = 0.5 nm
     zapobiegający zdegenerowanym czworościanom przy punktowym styku sfery z płaszczyzną.

Wyniki:
  - outputs/dane_csv_fem/val_04_k6_si_mesh_convergence.csv
  - outputs/dane_csv_fem/k6_substrate_fem_vs_cda.csv
  - outputs/wykresy_fem/K6_weryfikacja_FEM_podloze_Si.png (300 DPI)
"""

from __future__ import annotations

import gc
from pathlib import Path
import time

import numpy as np
import pandas as pd

from plasmo_fem.compare_cda import load_cda_csv
from plasmo_fem.geometry import build_chain_mesh, build_substrate_chain_mesh
from plasmo_fem.materials import (
    epsilon_metal,
    epsilon_silicon,
    omega_to_wavelength,
    wavelength_to_omega,
)
from plasmo_fem.mie_analytic import mie_dipole_resonance_wavelength_m
from plasmo_fem.plotting import plot_substrate_k6_comparison
from plasmo_fem.postprocess import (
    analyze_chain_decay,
    compute_sphere_absorption_profile,
    compute_substrate_absorption,
)
from plasmo_fem.solver import PlasmonicFEMSolver


def main() -> None:
    t0_all = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    csv_dir = root / "outputs" / "dane_csv_fem"
    fig_dir = root / "outputs" / "wykresy_fem"
    csv_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cda_k6_df = load_cda_csv("podloze_K6")

    material = "Ag"
    a_nm = 15.0
    da = 3.0
    N = 5  # Zbieżne siatkowo N=5 (h_sub_near <= 5 nm, h_sub <= 16 nm, h_pml_sub <= 20 nm w budżecie RAM)
    eps_sio2 = 2.10
    h_emit_nm = 12.0
    dipole_pos = (0.0, 0.0, -(a_nm + h_emit_nm))

    wl_mie_sio2_m = mie_dipole_resonance_wavelength_m(a_nm * 1e-9, material, eps_bg=eps_sio2, model="rpa_drude")
    omega_mie = float(wavelength_to_omega(wl_mie_sio2_m))
    omega = 0.990 * omega_mie
    wl_nm = float(omega_to_wavelength(omega) * 1e9)
    eps_m = complex(epsilon_metal(omega, material, a_nm * 1e-9, model="rpa_drude"))
    eps_si = complex(epsilon_silicon(wl_nm * 1e-9))
    n_si = np.sqrt(eps_si)
    delta_I_nm = wl_nm / (4.0 * np.pi * n_si.imag)
    wl_si_nm = wl_nm / n_si.real

    print("=" * 78)
    print(f"[04] WERYFIKACJA 3D FEM PODŁOŻA c-Si + SPACERU SiO2 ({material}, N={N})")
    print(
        f"     lambda={wl_nm:.2f} nm | eps_Si={eps_si.real:.2f}+{eps_si.imag:.2f}j "
        f"(lambda_Si={wl_si_nm:.1f} nm, delta_I={delta_I_nm:.1f} nm)"
    )
    print("=" * 78)

    # Docelowe, zbieżne parametry siatki c-Si (spełniają: sub_near<=5, sub<=16, pml_sub<=20 nm)
    final_mesh_cfg = dict(
        h_metal_nm=a_nm / 2.8,
        h_near_nm=a_nm / 2.1,
        h_host_nm=40.0,
        h_sub_near_nm=5.0,
        h_sub_nm=16.0,
        h_pml_nm=46.0,
        h_pml_sub_nm=20.0,
        pad_xy_nm=46.0,
        pad_z_nm=46.0,
        sub_depth_nm=32.0,
        sub_near_depth_nm=14.0,
        extra_z_neg_nm=24.0,
        pml_thickness_nm=46.0,
        pml_alpha=1.2j,
        curve_order=3,
        grading=0.56,
    )

    # --------------------------------------------------------------------------
    # 1. TEST ZBIEŻNOŚCI SIATKI W c-Si (h_spacer = 0 nm — przypadek najbardziej wymagający)
    # --------------------------------------------------------------------------
    print("\n[1/3] Test zbieżności siatki w absorbującym podłożu c-Si (h_spacer = 0 nm)...")
    conv_levels = [
        ("coarse_si", dict(h_metal_nm=a_nm / 2.8, h_near_nm=a_nm / 2.0, h_sub_near_nm=10.0, h_sub_nm=28.0, h_pml_sub_nm=40.0)),
        ("medium_si", dict(h_metal_nm=a_nm / 2.8, h_near_nm=a_nm / 2.1, h_sub_near_nm=5.8, h_sub_nm=18.0, h_pml_sub_nm=22.0)),
        ("converged_si", dict(h_metal_nm=final_mesh_cfg["h_metal_nm"], h_near_nm=final_mesh_cfg["h_near_nm"], h_sub_near_nm=final_mesh_cfg["h_sub_near_nm"], h_sub_nm=final_mesh_cfg["h_sub_nm"], h_pml_sub_nm=final_mesh_cfg["h_pml_sub_nm"])),
    ]
    conv_rows = []
    cached_h0_data = None

    for lbl, ov in conv_levels:
        cfg_i = {**final_mesh_cfg, **ov}
        b_c = build_substrate_chain_mesh(
            n_spheres=N,
            radius_nm=a_nm,
            d_over_a=da,
            h_spacer_nm=0.0,
            symmetry="half_x",
            **cfg_i,
        )
        slv_c = PlasmonicFEMSolver(b_c, order=2, eliminate_internal=True)
        sol_c = slv_c.solve_dipole_regularized(
            wavelength_nm=wl_nm,
            eps_metal=eps_m,
            dipole_pos_nm=dipole_pos,
            eps_bg=eps_sio2,
            polarization="L",
            eps_substrate=eps_si,
            sigma_nm=2.8,
        )
        p_sp = compute_sphere_absorption_profile(sol_c)
        p_m = float(np.sum(p_sp))
        p_s = compute_substrate_absorption(sol_c)
        rat = p_s / max(p_m, 1e-30)
        rec = 100.0 * p_m / max(p_m + p_s, 1e-30)
        ndof_c = int(sol_c.ndof)
        t_c = float(sol_c.solve_time_s)
        z_sp_c = b_c.sphere_centers_nm[:, 2].copy()
        conv_rows.append({
            "mesh_label": lbl,
            "h_metal_nm": round(float(cfg_i["h_metal_nm"]), 3),
            "h_near_nm": round(float(cfg_i["h_near_nm"]), 3),
            "h_sub_near_nm": float(cfg_i["h_sub_near_nm"]),
            "h_sub_nm": float(cfg_i["h_sub_nm"]),
            "h_pml_sub_nm": float(cfg_i["h_pml_sub_nm"]),
            "n_tets": int(b_c.mesh.ne),
            "ndof": ndof_c,
            "solve_time_s": round(t_c, 2),
            "P_metal": p_m,
            "P_Si": p_s,
            "ratio_P_Si_to_P_metal": round(rat, 4),
            "recovery_energy_balance_pct": round(rec, 2),
        })
        if lbl == "converged_si":
            cached_h0_data = (z_sp_c, ndof_c, t_c, p_sp.copy(), p_m, p_s)
        print(
            f"  {lbl:13s} (sub_near={cfg_i['h_sub_near_nm']:4.1f}, sub={cfg_i['h_sub_nm']:4.1f}, pml_sub={cfg_i['h_pml_sub_nm']:4.1f} nm) | "
            f"DOFs={ndof_c:6d}, t={t_c:5.1f}s | P_Si/P_metal={rat:.4f}, rec={rec:.2f}%"
        )
        del b_c, slv_c, sol_c
        gc.collect()

    conv_df = pd.DataFrame(conv_rows)
    r_prev = float(conv_df["ratio_P_Si_to_P_metal"].iloc[-2])
    r_fin = float(conv_df["ratio_P_Si_to_P_metal"].iloc[-1])
    conv_df["rel_change_vs_prev_pct"] = [
        np.nan,
        round(100.0 * (conv_df["ratio_P_Si_to_P_metal"].iloc[1] - conv_df["ratio_P_Si_to_P_metal"].iloc[0]) / conv_df["ratio_P_Si_to_P_metal"].iloc[0], 2),
        round(100.0 * (r_fin - r_prev) / r_prev, 2),
    ]
    conv_df.to_csv(csv_dir / "val_04_k6_si_mesh_convergence.csv", index=False)
    print(f"  [Zbieżność c-Si] Zmiana P_Si/P_metal (medium -> converged): {100.0*(r_fin - r_prev)/r_prev:+.2f}% (cel < 5%)")

    # --------------------------------------------------------------------------
    # 2. POZIOM ODNIESIENIA: CZYSTA SiO2 (brak podłoża Si, ta sama siatka metal/near!)
    # --------------------------------------------------------------------------
    print("\n[2/3] Obliczanie poziomu odniesienia w czystej SiO2 (bez podłoża Si)...")
    b_clean = build_chain_mesh(
        n_spheres=N,
        radius_nm=a_nm,
        d_over_a=da,
        symmetry="half_x",
        anchor_mode="origin",
        h_metal_nm=final_mesh_cfg["h_metal_nm"],
        h_near_nm=final_mesh_cfg["h_near_nm"],
        h_air_nm=final_mesh_cfg["h_host_nm"],
        h_pml_nm=final_mesh_cfg["h_pml_nm"],
        r_near_xy_nm=a_nm + 7.0,
        pad_xy_nm=final_mesh_cfg["pad_xy_nm"],
        pad_z_nm=final_mesh_cfg["pad_z_nm"],
        extra_z_neg_nm=final_mesh_cfg["extra_z_neg_nm"],
        extra_z_pos_nm=18.0,
        pml_thickness_nm=final_mesh_cfg["pml_thickness_nm"],
        pml_alpha=1.2j,
        curve_order=3,
        grading=0.55,
    )
    sol_clean = PlasmonicFEMSolver(b_clean, order=2, eliminate_internal=True).solve_dipole_regularized(
        wavelength_nm=wl_nm,
        eps_metal=eps_m,
        dipole_pos_nm=dipole_pos,
        eps_bg=eps_sio2,
        polarization="L",
        sigma_nm=2.8,
    )
    p_clean = compute_sphere_absorption_profile(sol_clean)
    T_clean_dist = float(np.sum(p_clean[2:]) / max(float(p_clean[0]), 1e-30))
    print(
        f"  Czysta SiO2: DOFs={sol_clean.ndof}, t={sol_clean.solve_time_s:.2f}s | "
        f"T_dist_clean = sum(P_3..5)/P_1 = {T_clean_dist:.4f}"
    )
    del b_clean, sol_clean
    gc.collect()

    # --------------------------------------------------------------------------
    # 3. SKAN GRUBOŚCI WARSTWY DYSTANSOWEJ SiO2 NAD PODŁOŻEM c-Si (zbieżna siatka!)
    # --------------------------------------------------------------------------
    print("\n[3/3] Skan grubości spaceru SiO2 (h_spacer = 0..40 nm) na zbieżnej siatce c-Si...")
    h_spacers_nm = [0.0, 4.0, 8.0, 15.0, 25.0, 40.0]
    rows = []
    cda_ag = cda_k6_df[cda_k6_df["Material"] == material]

    for h_sp in h_spacers_nm:
        if h_sp == 0.0 and cached_h0_data is not None:
            z_centers_sub, ndof_sub, t_sub, p_spheres, p_metal_tot, p_sub = cached_h0_data
        else:
            b_sub = build_substrate_chain_mesh(
                n_spheres=N,
                radius_nm=a_nm,
                d_over_a=da,
                h_spacer_nm=h_sp,
                symmetry="half_x",
                **final_mesh_cfg,
            )
            sol_sub = PlasmonicFEMSolver(b_sub, order=2, eliminate_internal=True).solve_dipole_regularized(
                wavelength_nm=wl_nm,
                eps_metal=eps_m,
                dipole_pos_nm=dipole_pos,
                eps_bg=eps_sio2,
                polarization="L",
                eps_substrate=eps_si,
                sigma_nm=2.8,
            )
            z_centers_sub = b_sub.sphere_centers_nm[:, 2].copy()
            ndof_sub = int(sol_sub.ndof)
            t_sub = float(sol_sub.solve_time_s)
            p_spheres = compute_sphere_absorption_profile(sol_sub)
            p_metal_tot = float(np.sum(p_spheres))
            p_sub = compute_substrate_absorption(sol_sub)
            del b_sub, sol_sub
            gc.collect()

        # 1) Bilans strat w układzie metal + c-Si (bez P_rad)
        p_sub_frac = 100.0 * p_sub / max(p_metal_tot + p_sub, 1e-30)
        rec_energy_pct = 100.0 * p_metal_tot / max(p_metal_tot + p_sub, 1e-30)
        ratio_si_metal = p_sub / max(p_metal_tot, 1e-30)

        # 2) Transmisja względna do dalszej części łańcucha (sfery 3..N) vs czysta SiO2 — BEZ sztucznego obcinania!
        T_sub_dist = float(np.sum(p_spheres[2:]) / max(float(p_spheres[0]), 1e-30))
        trans_rec_pct = 100.0 * T_sub_dist / max(T_clean_dist, 1e-30)
        T_end_sub = float(p_spheres[-1] / max(float(p_spheres[0]), 1e-30))

        # 3) Spójna z K2 analiza zaniku (start_index=1, end_index=N-1; L_prop raportowane tylko dla R^2 >= 0.70!)
        dec_sub = analyze_chain_decay(z_centers_sub, p_spheres, start_index=1, end_index=N - 1)
        l_valid = (
            round(float(dec_sub["L_prop_ols_um"]), 4)
            if (np.isfinite(dec_sub["L_prop_ols_um"]) and float(dec_sub["fit_r2"]) >= 0.70)
            else np.nan
        )

        # Interpolacja referencji CDA dla danego h_spacer
        cda_rec = float(np.interp(h_sp, cda_ag["h_spacer_nm"], cda_ag["Recovery_pct"]))
        cda_ratio = float(
            np.interp(
                h_sp,
                cda_ag["h_spacer_nm"],
                cda_ag["gamma_Si_FGR_norm"] / cda_ag["gamma_ohm_norm"],
            )
        )

        rows.append({
            "Material": material,
            "a_nm": a_nm,
            "d_over_a": da,
            "N_spheres": N,
            "wavelength_nm": round(wl_nm, 2),
            "h_spacer_nm": h_sp,
            "h_eff_nm": max(h_sp, 0.5),
            "ndof": ndof_sub,
            "solve_time_s": round(t_sub, 2),
            "P_sub_fraction_pct": round(p_sub_frac, 2),
            "ratio_P_Si_to_P_metal": round(ratio_si_metal, 4),
            "ratio_cda_FGR": round(cda_ratio, 4),
            "recovery_energy_balance_pct": round(rec_energy_pct, 2),
            "transmission_recovery_pct": round(trans_rec_pct, 2),
            "T_end_sub": round(T_end_sub, 4),
            "recovery_cda_FGR_pct": round(cda_rec, 2),
            "L_prop_fem_um": l_valid,
            "fit_r2": round(float(dec_sub["fit_r2"]), 4),
            "regime_flag": str(dec_sub["regime_flag"]),
        })
        print(
            f"  h_spacer={h_sp:4.1f} nm | DOFs={ndof_sub:6d}, t={t_sub:5.1f}s | "
            f"P_m/(P_m+P_Si)={rec_energy_pct:5.1f}% (T={trans_rec_pct:5.1f}%) vs CDA FGR={cda_rec:5.1f}% | "
            f"P_Si/P_m={ratio_si_metal:.2f} (FGR={cda_ratio:.2f})"
        )

    sub_df = pd.DataFrame(rows)
    sub_df.to_csv(csv_dir / "k6_substrate_fem_vs_cda.csv", index=False)

    out_fig = plot_substrate_k6_comparison(
        fem_sub_df=sub_df,
        cda_k6_df=cda_k6_df,
        out_path=fig_dir / "K6_weryfikacja_FEM_podloze_Si.png",
        material=material,
    )
    print(f"\n[OK] Zapisano test zbieżności c-Si: {csv_dir / 'val_04_k6_si_mesh_convergence.csv'}")
    print(f"[OK] Zapisano wyniki K6: {csv_dir / 'k6_substrate_fem_vs_cda.csv'}")
    print(f"[OK] Zapisano wykres K6 (300 DPI): {out_fig}")
    print(f"[OK] Całkowity czas Modułu K6: {time.perf_counter() - t0_all:.1f} s")


if __name__ == "__main__":
    main()
