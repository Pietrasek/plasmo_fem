#!/usr/bin/env python3
"""
Skrypt 01 — Pełna, w 100% odtwarzalna walidacja solvera 3D FEM (NGSolve HCurl):
  1. Złoty benchmark: widmo Q_ext, Q_sca, Q_abs vs dokładna analityczna teoria Mie
     (Ag, a = 15 nm, model RPA–Drude, z punktami kontrolnymi w piku kwadrupolowym
     ~221 nm oraz dipolowym 252 nm).
  2. Test zbieżności siatki w metalu (h = a/3, a/5, a/7) dokładnie w maksimum piku
     rezonansowego Ag (lambda = 252.0 nm, Q_ext = 30.29).
  3. Jawny test wrażliwości na promień i grubość domeny PML (t_PML = 70, 108, 125 nm)
     oraz weryfikacja profilu radialnego PML (zanik |E_sc| i znak fazy exp(+ikr)).
  4. Przejście z modelu RPA–Drude (UV) do tablicowych danych Johnsona–Christy'ego (VIS)
     z punktami kontrolnymi FEM dokładnie w maksimach rezonansów (252, 263, 355, 520 nm).

Wyniki zapisywane są do:
  - outputs/dane_csv_fem/val_01_mie_spectrum.csv
  - outputs/dane_csv_fem/val_01_mesh_convergence.csv
  - outputs/dane_csv_fem/val_01_pml_convergence.csv
  - outputs/dane_csv_fem/val_01_pml_profile.csv
  - outputs/dane_csv_fem/val_01_drude_vs_jc.csv
  - outputs/wykresy_fem/walidacja_Mie_siatka_PML.png (300 DPI)
  - outputs/wykresy_fem/porownanie_RPA_Drude_vs_Johnson_Christy.png (300 DPI)
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd

from plasmo_fem.geometry import build_single_sphere_mesh
from plasmo_fem.materials import epsilon_metal, wavelength_to_omega
from plasmo_fem.mie_analytic import mie_efficiencies
from plasmo_fem.plotting import plot_drude_vs_johnson_christy, plot_mie_validation
from plasmo_fem.postprocess import compute_scattering_metrics, sample_pml_radial_profile
from plasmo_fem.solver import PlasmonicFEMSolver


def main() -> None:
    t0_all = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    csv_dir = root / "outputs" / "dane_csv_fem"
    fig_dir = root / "outputs" / "wykresy_fem"
    csv_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    material = "Ag"
    a_nm = 15.0
    eps_bg = 1.0
    wl_res_nm = 252.0  # Rzeczywiste maksimum piku rezonansu dipolowego Mie (Ag, a=15 nm, RPA-Drude)

    print("=" * 78)
    print("[01] WALIDACJA 3D FEM (NGSolve HCurl) vs DOKŁADNA ANALITYCZNA TEORIA MIE")
    print("=" * 78)

    # --------------------------------------------------------------------------
    # 1. WIDMO MIE: gęsta krzywa analityczna + 12 punktów 3D FEM (w tym kwadrupol 221 nm i pik 252 nm)
    # --------------------------------------------------------------------------
    print("\n[1/4] Obliczanie widma Mie (Ag, a=15 nm, RPA-Drude, 1/4 symetrii PEC/PMC)...")
    bundle_spec = build_single_sphere_mesh(
        radius_nm=a_nm,
        symmetry="quarter_xy",
        h_metal_nm=a_nm / 4.5,
        h_near_nm=a_nm / 3.0,
        h_air_nm=22.0,
        h_pml_nm=22.0,
        r_mon_nm=65.0,
        r_pml_in_nm=102.0,
        r_pml_out_nm=210.0,
        pml_alpha=1.0j,
        curve_order=3,
    )
    solver_spec = PlasmonicFEMSolver(bundle_spec, order=2, eliminate_internal=True)

    wl_dense = np.linspace(215.0, 275.0, 121)
    wl_fem_pts = np.array([
        218.0, 221.0, 226.0, 234.0, 238.0, 240.0, 242.0, 244.0, 247.0, 252.0, 260.0, 270.0
    ])
    wl_all = np.unique(np.concatenate([wl_dense, wl_fem_pts]))
    fem_set = set(np.round(wl_fem_pts, 4))

    spec_rows = []
    pml_profile_df = None
    for wl in wl_all:
        eps_m = complex(epsilon_metal(wavelength_to_omega(wl * 1e-9), material, a_nm * 1e-9, "rpa_drude"))
        mie = mie_efficiencies(wl * 1e-9, a_nm * 1e-9, eps_m, eps_bg)
        row = {
            "wavelength_nm": float(wl),
            "eps_real": eps_m.real,
            "eps_imag": eps_m.imag,
            "Q_ext_mie": mie.Q_ext,
            "Q_sca_mie": mie.Q_sca,
            "Q_abs_mie": mie.Q_abs,
            "Q_ext_fem": np.nan,
            "Q_sca_fem": np.nan,
            "Q_abs_fem": np.nan,
            "Q_sca_poynting_fem": np.nan,
            "err_Q_ext_pct": np.nan,
            "err_Q_abs_pct": np.nan,
        }
        if round(float(wl), 4) in fem_set:
            sol = solver_spec.solve_plane_wave(float(wl), eps_m, eps_bg, polarization="T")
            met = compute_scattering_metrics(sol)
            err_ext = 100.0 * (met.Q_ext - mie.Q_ext) / mie.Q_ext
            err_abs = 100.0 * (met.Q_abs - mie.Q_abs) / mie.Q_abs
            row["Q_ext_fem"] = met.Q_ext
            row["Q_sca_fem"] = met.Q_sca_vol
            row["Q_abs_fem"] = met.Q_abs
            row["Q_sca_poynting_fem"] = met.Q_sca_poynting if met.Q_sca_poynting is not None else np.nan
            row["err_Q_ext_pct"] = err_ext
            row["err_Q_abs_pct"] = err_abs
            print(
                f"  lambda={wl:5.1f} nm | Mie Q_ext={mie.Q_ext:6.3f}, FEM={met.Q_ext:6.3f} "
                f"({err_ext:+.2f}%) | Q_abs err={err_abs:+.2f}% | t={sol.solve_time_s:.2f}s"
            )
            if abs(wl - wl_res_nm) < 1e-3:
                pml = sample_pml_radial_profile(sol, n_points=80, direction=(0.0, 0.0, 1.0))
                pml_profile_df = pd.DataFrame({
                    "r_nm": pml["r_nm"],
                    "E_sc_abs": pml["E_sc_abs"],
                    "E_sc_norm": pml["E_sc_norm"],
                    "R_pml_in_nm": pml["R_pml_in_nm"],
                    "R_pml_out_nm": pml["R_pml_out_nm"],
                    "dphi_dr_nm_inv": pml["dphi_dr_nm_inv"],
                    "pml_attenuation_ratio": pml["pml_attenuation_ratio"],
                })
                print(
                    f"  [PML diag @ {wl:.0f} nm] d(phi)/dr = {pml['dphi_dr_nm_inv']:+.4f} nm^-1 "
                    f"(teoria k0 = +{2*np.pi/wl:.4f}), tłumienie w PML = {pml['pml_attenuation_ratio']:.4f}"
                )
        spec_rows.append(row)

    spectrum_df = pd.DataFrame(spec_rows)
    spectrum_df.to_csv(csv_dir / "val_01_mie_spectrum.csv", index=False)
    assert pml_profile_df is not None
    pml_profile_df.to_csv(csv_dir / "val_01_pml_profile.csv", index=False)

    # --------------------------------------------------------------------------
    # 2. TEST ZBIEŻNOŚCI SIATKI (h_metal = a/3, a/5, a/7) W MAKSIMUM REZONANSU (252 nm)
    # --------------------------------------------------------------------------
    print(f"\n[2/4] Test zbieżności siatki (a/3, a/5, a/7) w piku rezonansu lambda = {wl_res_nm} nm...")
    eps_res = complex(epsilon_metal(wavelength_to_omega(wl_res_nm * 1e-9), material, a_nm * 1e-9, "rpa_drude"))
    mie_res = mie_efficiencies(wl_res_nm * 1e-9, a_nm * 1e-9, eps_res, eps_bg)

    conv_rows = []
    for div, h_air, h_pml in [(3, 26.0, 26.0), (5, 21.0, 21.0), (7, 19.5, 20.0)]:
        b = build_single_sphere_mesh(
            radius_nm=a_nm,
            symmetry="quarter_xy",
            h_metal_nm=a_nm / div,
            h_near_nm=a_nm / (div * 0.72),
            h_air_nm=h_air,
            h_pml_nm=h_pml,
            r_mon_nm=65.0,
            r_pml_in_nm=105.0,
            r_pml_out_nm=215.0,
            pml_alpha=1.0j,
            curve_order=3,
        )
        slv = PlasmonicFEMSolver(b, order=2, eliminate_internal=True)
        sol = slv.solve_plane_wave(wl_res_nm, eps_res, eps_bg, polarization="T")
        met = compute_scattering_metrics(sol)

        e_ext = 100.0 * (met.Q_ext - mie_res.Q_ext) / mie_res.Q_ext
        e_sca = 100.0 * (met.Q_sca_vol - mie_res.Q_sca) / mie_res.Q_sca
        e_abs = 100.0 * (met.Q_abs - mie_res.Q_abs) / mie_res.Q_abs
        conv_rows.append({
            "wavelength_nm": wl_res_nm,
            "mesh_label": f"a/{div}",
            "h_metal_nm": round(a_nm / div, 4),
            "h_pml_nm": h_pml,
            "n_tets": int(b.mesh.ne),
            "ndof": sol.ndof,
            "ndof_free": sol.ndof_free,
            "solve_time_s": round(sol.solve_time_s, 3),
            "Q_ext_mie": mie_res.Q_ext,
            "Q_ext_fem": met.Q_ext,
            "Q_sca_fem": met.Q_sca_vol,
            "Q_abs_fem": met.Q_abs,
            "Q_sca_poynting": met.Q_sca_poynting,
            "err_Q_ext_pct": e_ext,
            "err_Q_sca_pct": e_sca,
            "err_Q_abs_pct": e_abs,
            "energy_balance_pct": 100.0 * (met.energy_balance_rel_diff or 0.0),
        })
        print(
            f"  h=a/{div} | tets={b.mesh.ne:5d}, DOFs={sol.ndof:6d}, t={sol.solve_time_s:5.2f}s | "
            f"err Q_ext={e_ext:+.2f}%, Q_sca={e_sca:+.2f}%, Q_abs={e_abs:+.2f}% | "
            f"Poynting diff={100*(met.energy_balance_rel_diff or 0.0):.2f}%"
        )

    conv_df = pd.DataFrame(conv_rows)
    conv_df.to_csv(csv_dir / "val_01_mesh_convergence.csv", index=False)

    # --------------------------------------------------------------------------
    # 3. TEST WRAŻLIWOŚCI NA ROZMIAR I GRUBOŚĆ DOMENY PML (lambda = 252 nm)
    # --------------------------------------------------------------------------
    print(f"\n[3/4] Test wrażliwości na promień i grubość domeny PML przy lambda = {wl_res_nm} nm...")
    pml_conv_rows = []
    for r_in, r_out in [(75.0, 145.0), (102.0, 210.0), (135.0, 260.0)]:
        b_p = build_single_sphere_mesh(
            radius_nm=a_nm,
            symmetry="quarter_xy",
            h_metal_nm=a_nm / 4.5,
            h_near_nm=a_nm / 3.0,
            h_air_nm=22.0,
            h_pml_nm=22.0,
            r_mon_nm=58.0,
            r_pml_in_nm=r_in,
            r_pml_out_nm=r_out,
            pml_alpha=1.0j,
            curve_order=3,
        )
        slv_p = PlasmonicFEMSolver(b_p, order=2, eliminate_internal=True)
        sol_p = slv_p.solve_plane_wave(wl_res_nm, eps_res, eps_bg, polarization="T")
        met_p = compute_scattering_metrics(sol_p)
        e_ext = 100.0 * (met_p.Q_ext - mie_res.Q_ext) / mie_res.Q_ext
        e_sca = 100.0 * (met_p.Q_sca_vol - mie_res.Q_sca) / mie_res.Q_sca
        e_abs = 100.0 * (met_p.Q_abs - mie_res.Q_abs) / mie_res.Q_abs
        ebal = 100.0 * (met_p.energy_balance_rel_diff or 0.0)
        pml_conv_rows.append({
            "wavelength_nm": wl_res_nm,
            "R_pml_in_nm": r_in,
            "R_pml_out_nm": r_out,
            "pml_thickness_nm": r_out - r_in,
            "n_tets": int(b_p.mesh.ne),
            "ndof": sol_p.ndof,
            "solve_time_s": round(sol_p.solve_time_s, 3),
            "Q_ext_fem": met_p.Q_ext,
            "Q_sca_fem": met_p.Q_sca_vol,
            "Q_abs_fem": met_p.Q_abs,
            "Q_sca_poynting": met_p.Q_sca_poynting,
            "err_Q_ext_pct": e_ext,
            "err_Q_sca_pct": e_sca,
            "err_Q_abs_pct": e_abs,
            "energy_balance_pct": ebal,
        })
        print(
            f"  R_in={r_in:5.1f}, R_out={r_out:5.1f} (t_PML={r_out-r_in:5.1f} nm) | "
            f"DOFs={sol_p.ndof:6d}, t={sol_p.solve_time_s:5.2f}s | "
            f"err Q_ext={e_ext:+.2f}%, Q_abs={e_abs:+.2f}%, Poynting diff={ebal:.2f}%"
        )

    pml_conv_df = pd.DataFrame(pml_conv_rows)
    pml_conv_df.to_csv(csv_dir / "val_01_pml_convergence.csv", index=False)

    # --------------------------------------------------------------------------
    # 4. PRZEJŚCIE DO WIDMA WIDZIALNEGO: RPA-Drude (UV) vs Johnson-Christy (VIS)
    # --------------------------------------------------------------------------
    print("\n[4/4] Porównanie modeli RPA-Drude (UV) vs Johnson-Christy (widmo widzialne)...")
    wl_comp = np.linspace(205.0, 680.0, 220)
    # Punkty kontrolne FEM dokładnie w maksimach rezonansów obu modeli!
    fem_check_wls = {
        ("Ag", "rpa_drude"): [252.0],
        ("Ag", "jc_size"): [355.0],
        ("Au", "rpa_drude"): [263.0],
        ("Au", "jc_size"): [520.0],
    }
    model_rows = []
    for mat_c in ("Ag", "Au"):
        for model_key, mod_name, size_corr in [
            ("rpa_drude", "rpa_drude", True),
            ("jc_bulk", "johnson_christy", False),
            ("jc_size", "johnson_christy", True),
        ]:
            check_pts = fem_check_wls.get((mat_c, model_key), [])
            wls_run = np.unique(np.concatenate([wl_comp, np.asarray(check_pts, dtype=float)]))
            for wl_c in wls_run:
                om_c = wavelength_to_omega(wl_c * 1e-9)
                eps_c = complex(
                    epsilon_metal(om_c, mat_c, a_nm * 1e-9 if size_corr else None, mod_name, size_corr)
                )
                mie_c = mie_efficiencies(wl_c * 1e-9, a_nm * 1e-9, eps_c, eps_bg)
                q_fem = np.nan
                if any(abs(wl_c - cp) < 1e-6 for cp in check_pts):
                    sol_c = solver_spec.solve_plane_wave(float(wl_c), eps_c, eps_bg, polarization="T")
                    met_c = compute_scattering_metrics(sol_c)
                    q_fem = met_c.Q_ext
                    print(
                        f"  {mat_c} [{model_key:9s}] @ {wl_c:5.1f} nm | "
                        f"Mie Q_ext={mie_c.Q_ext:.4f}, FEM={q_fem:.4f} "
                        f"({100*(q_fem - mie_c.Q_ext)/mie_c.Q_ext:+.2f}%)"
                    )
                model_rows.append({
                    "Material": mat_c,
                    "Model": model_key,
                    "wavelength_nm": float(wl_c),
                    "eps_real": eps_c.real,
                    "eps_imag": eps_c.imag,
                    "Q_ext_mie": mie_c.Q_ext,
                    "Q_abs_mie": mie_c.Q_abs,
                    "Q_ext_fem": q_fem,
                })

    df_models = pd.DataFrame(model_rows)
    df_models.to_csv(csv_dir / "val_01_drude_vs_jc.csv", index=False)

    out_fig = plot_mie_validation(
        spectrum_df=spectrum_df,
        convergence_df=conv_df,
        pml_df=pml_profile_df,
        out_path=fig_dir / "walidacja_Mie_siatka_PML.png",
        material=material,
        radius_nm=a_nm,
        wl_conv_nm=wl_res_nm,
        pml_conv_df=pml_conv_df,
    )
    out_fig_jc = plot_drude_vs_johnson_christy(
        df_models=df_models,
        out_path=fig_dir / "porownanie_RPA_Drude_vs_Johnson_Christy.png",
        radius_nm=a_nm,
    )
    print(f"\n[OK] Zapisano wykres walidacyjny 300 DPI: {out_fig}")
    print(f"[OK] Zapisano porównanie Drude vs J-C 300 DPI: {out_fig_jc}")
    print(f"[OK] Całkowity czas walidacji: {time.perf_counter() - t0_all:.1f} s")


if __name__ == "__main__":
    main()
