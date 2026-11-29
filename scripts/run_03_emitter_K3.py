#!/usr/bin/env python3
"""
Skrypt 03 — Moduł K3: Pełnofalowa weryfikacja 3D FEM sprzężenia emitera kwantowego
z metalicznym nanołańcuchem względem wyników CDA (`wyniki_sprzezenie_K3.csv`).

Dla materiałów Ag oraz Au (a = 15 nm, d/a = 3.0, N = 7, polaryzacja L, omega = 0.990*omega_1):
  1. Jednokrotna faktoryzacja macierzy sztywności A(omega) w symetrii 1/4 (PMC/PMC).
  2. Szybki skan odległości emitera h in [2.5, 4, 6, 8, 10, 12, 15, 20, 25, 30, 35] nm
     (bez ponownej faktoryzacji — pełna precyzja bez osobliwości 1/r^3):
       - Całkowity czynnik Purcella F_tot(h) (uwzględnia automatycznie WSZYSTKIE multipole l >= 1!),
       - Dekompozycja F_rad(h) i F_abs(h) (bilans mocy promienistej i strat/prowadzenia),
       - Sprawność sprzężenia beta_guided(h) = P_chain(l>=2) / P_tot oraz beta_nonrad(h),
       - Sprzężenie koherentne J_AB(h) i dyssypatywne Gamma_AB(h) dla dwóch emiterów A i B.
  3. Kontrola kontrastu polaryzacji L vs T przy h = 12 nm (omega_T = 0.975*omega_1).

Wyniki:
  - outputs/dane_csv_fem/k3_emitter_fem_vs_cda.csv
  - outputs/dane_csv_fem/k3_pol_L_vs_T_fem_vs_cda.csv
  - outputs/wykresy_fem/K3_weryfikacja_FEM_Ag.png (300 DPI)
  - outputs/wykresy_fem/K3_weryfikacja_FEM_Au.png (300 DPI)
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd

from plasmo_fem.compare_cda import cda_finite_chain_emitter, load_cda_csv
from plasmo_fem.geometry import build_chain_mesh
from plasmo_fem.materials import (
    epsilon_metal,
    get_single_sphere_cda_params,
    omega_to_wavelength,
    wavelength_to_omega,
)
from plasmo_fem.mie_analytic import mie_dipole_resonance_wavelength_m
from plasmo_fem.plotting import plot_emitter_k3_comparison
from plasmo_fem.postprocess import compute_emitter_metrics
from plasmo_fem.solver import PlasmonicFEMSolver


def main() -> None:
    t0_all = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    csv_dir = root / "outputs" / "dane_csv_fem"
    fig_dir = root / "outputs" / "wykresy_fem"
    csv_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cda_k3_df = load_cda_csv("sprzezenie_K3")

    a_nm = 15.0
    da = 3.0
    N = 7
    eps_bg = 1.0
    h_scan_nm = np.array([2.5, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 35.0], dtype=float)

    print("=" * 78)
    print(f"[03] MODUŁ K3 — WERYFIKACJA 3D FEM CZYNNIKA PURCELLA F_P(h) I BETA(h) (N={N})")
    print("=" * 78)

    # Wspólna siatka 3D dla całego skanu h (obejmuje h aż do 35 nm w strefie near_box!)
    # Zastosowanie drobnej siatki na pierwszej sferze i w pobliżu emitera gwarantuje
    # poprawność wielomultipolowego quenchingu już od h = 2.5 nm!
    bundle = build_chain_mesh(
        n_spheres=N,
        radius_nm=a_nm,
        d_over_a=da,
        symmetry="quarter_xy",
        anchor_mode="origin",
        h_metal_nm=a_nm / 3.6,
        h_near_nm=a_nm / 2.4,
        h_air_nm=35.0,
        h_pml_nm=40.0,
        r_near_xy_nm=a_nm + 5.5,
        pad_xy_nm=82.0,
        pad_z_nm=82.0,
        extra_z_neg_nm=38.0,
        extra_z_pos_nm=20.0,
        pml_thickness_nm=78.0,
        pml_alpha=1.2j,
        curve_order=3,
        grading=0.52,
    )
    print(f"Siatka 1/4 geometrii (N={N}, a={a_nm:.0f} nm, d=3a): {bundle.mesh.ne} czworościanów")

    solver = PlasmonicFEMSolver(bundle, order=2, eliminate_internal=True)
    all_rows = []
    pol_rows = []

    for mat in ("Ag", "Au"):
        omega_1, _, _ = get_single_sphere_cda_params(a_nm * 1e-9, mat, eps_bg)
        omega_L_cda = 0.990 * omega_1
        wl_mie_m = mie_dipole_resonance_wavelength_m(a_nm * 1e-9, mat, eps_bg, model="rpa_drude")
        omega_mie = float(wavelength_to_omega(wl_mie_m))
        omega_L = 0.990 * omega_mie
        wl_L_nm = float(omega_to_wavelength(omega_L) * 1e9)
        wl_L_cda_nm = float(omega_to_wavelength(omega_L_cda) * 1e9)
        eps_L = complex(epsilon_metal(omega_L, mat, a_nm * 1e-9, model="rpa_drude"))

        print(
            f"\n--- [{mat}, pol. L] lambda_FEM={wl_L_nm:.2f} nm (CDA={wl_L_cda_nm:.2f} nm, "
            f"redshift={wl_L_nm - wl_L_cda_nm:+.2f} nm), eps_m={eps_L.real:.3f}+{eps_L.imag:.4f}j ---"
        )
        fact_L = solver.assemble_and_factorize(
            wavelength_nm=wl_L_nm,
            eps_metal=eps_L,
            eps_bg=eps_bg,
            excitation="dipole",
            polarization="L",
        )
        print(
            f"  Faktoryzacja (jednorazowa): DOFs={fact_L.ndof} (free={fact_L.ndof_free}), "
            f"asemblacja={fact_L.assemble_time_s:.2f}s, faktoryzacja={fact_L.factorize_time_s:.2f}s"
        )

        mat_rows = []
        z_last = (N - 1) * da * a_nm
        for h_nm in h_scan_nm:
            z_A = -(a_nm + h_nm)
            z_B = z_last + (a_nm + h_nm)
            sol = solver.solve_dipole_scattered(
                wavelength_nm=wl_L_nm,
                eps_metal=eps_L,
                dipole_pos_nm=(0.0, 0.0, z_A),
                eps_bg=eps_bg,
                polarization="L",
                factorized=fact_L,
            )
            em = compute_emitter_metrics(sol, emitter_B_pos_nm=(0.0, 0.0, z_B))
            cda = cda_finite_chain_emitter(
                n_spheres=N,
                radius_m=a_nm * 1e-9,
                d_over_a=da,
                h_dist_m=h_nm * 1e-9,
                omega=omega_L_cda,
                material=mat,
                eps_env=eps_bg,
                polarization="L",
            )
            row = {
                "Material": mat,
                "a_nm": a_nm,
                "d_over_a": da,
                "N_spheres": N,
                "Polarization": "L",
                "wavelength_nm": round(wl_L_nm, 2),
                "wavelength_cda_nm": round(wl_L_cda_nm, 2),
                "h_nm": float(h_nm),
                "F_tot_fem": round(em.F_tot, 4),
                "F_tot_point_fem": round(em.F_tot_point, 4) if em.F_tot_point is not None else np.nan,
                "F_rad_fem": round(em.F_rad, 4),
                "F_abs_fem": round(em.F_abs, 4),
                "beta_guided_fem": round(em.beta_guided, 4),
                "beta_nonrad_fem": round(em.beta_nonrad, 4),
                "J_AB_fem": round(em.J_AB, 4) if em.J_AB is not None else np.nan,
                "Gamma_AB_fem": round(em.Gamma_AB, 4) if em.Gamma_AB is not None else np.nan,
                "Purcell_F_dip_cda_sameN": round(float(cda["Purcell_F_dip"]), 4),
                "gamma_quench_cda_sameN": round(float(cda["gamma_quench"]), 4),
                "Gamma_tot_cda_sameN": round(float(cda["Gamma_tot"]), 4),
                "beta_dip_cda_sameN": round(float(cda["beta_dip"]), 4),
                "beta_guided_cda_sameN": round(float(cda["beta_guided"]), 4),
                "J_AB_cda_sameN": round(float(cda["J_AB"]), 4),
                "Gamma_AB_cda_sameN": round(float(cda["Gamma_AB"]), 4),
            }
            mat_rows.append(row)
            all_rows.append(row)
            print(
                f"  h={h_nm:4.1f} nm | F_tot FEM={em.F_tot:7.2f} vs CDA={cda['Gamma_tot']:7.2f} | "
                f"F_rad={em.F_rad:6.2f}, F_abs={em.F_abs:6.2f} | "
                f"beta_g FEM={em.beta_guided:.3f} vs CDA={cda['beta_guided']:.3f} | t={sol.solve_time_s:.2f}s"
            )

        mat_df = pd.DataFrame(mat_rows)
        fig_out = plot_emitter_k3_comparison(
            fem_h_df=mat_df,
            cda_k3_df=cda_k3_df,
            out_path=fig_dir / f"K3_weryfikacja_FEM_{mat}.png",
            material=mat,
            radius_nm=a_nm,
            d_over_a=da,
            n_spheres=N,
        )
        print(f"  [OK] Zapisano wykres K3 (300 DPI): {fig_out}")

        # Kontrola kontrastu polaryzacji L vs T przy h = 12 nm
        omega_T_cda = 0.975 * omega_1
        omega_T = 0.975 * omega_mie
        wl_T_nm = float(omega_to_wavelength(omega_T) * 1e9)
        eps_T = complex(epsilon_metal(omega_T, mat, a_nm * 1e-9, model="rpa_drude"))
        sol_T = solver.solve_dipole_scattered(
            wavelength_nm=wl_T_nm,
            eps_metal=eps_T,
            dipole_pos_nm=(0.0, 0.0, -(a_nm + 12.0)),
            eps_bg=eps_bg,
            polarization="T",
        )
        em_T = compute_emitter_metrics(sol_T, emitter_B_pos_nm=(0.0, 0.0, z_last + a_nm + 12.0))
        cda_T = cda_finite_chain_emitter(N, a_nm * 1e-9, da, 12.0e-9, omega_T_cda, mat, eps_bg, "T")
        row_L_12 = next(r for r in mat_rows if abs(r["h_nm"] - 12.0) < 1e-6)
        pol_rows.append({
            "Material": mat, "Polarization": "L", "h_nm": 12.0, "wavelength_nm": round(wl_L_nm, 2),
            "F_tot_fem": row_L_12["F_tot_fem"], "Gamma_tot_cda": row_L_12["Gamma_tot_cda_sameN"],
            "beta_guided_fem": row_L_12["beta_guided_fem"], "beta_guided_cda": row_L_12["beta_guided_cda_sameN"],
            "abs_J_AB_fem": abs(row_L_12["J_AB_fem"]), "abs_J_AB_cda": abs(row_L_12["J_AB_cda_sameN"]),
        })
        pol_rows.append({
            "Material": mat, "Polarization": "T", "h_nm": 12.0, "wavelength_nm": round(wl_T_nm, 2),
            "F_tot_fem": round(em_T.F_tot, 4), "Gamma_tot_cda": round(float(cda_T["Gamma_tot"]), 4),
            "beta_guided_fem": round(em_T.beta_guided, 4), "beta_guided_cda": round(float(cda_T["beta_guided"]), 4),
            "abs_J_AB_fem": round(abs(em_T.J_AB), 4) if em_T.J_AB is not None else np.nan,
            "abs_J_AB_cda": round(abs(float(cda_T["J_AB"])), 4),
        })
        print(
            f"  [Kontrola T @ h=12nm] F_tot FEM={em_T.F_tot:.2f} (CDA={cda_T['Gamma_tot']:.2f}) | "
            f"beta_g FEM={em_T.beta_guided:.3f} (CDA={cda_T['beta_guided']:.3f}) << L ({row_L_12['beta_guided_fem']:.3f})"
        )

    pd.DataFrame(all_rows).to_csv(csv_dir / "k3_emitter_fem_vs_cda.csv", index=False)
    pd.DataFrame(pol_rows).to_csv(csv_dir / "k3_pol_L_vs_T_fem_vs_cda.csv", index=False)
    print(f"\n[OK] Zakończono Moduł K3 w {time.perf_counter() - t0_all:.1f} s.")


if __name__ == "__main__":
    main()
