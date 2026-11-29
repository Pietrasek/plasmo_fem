"""
Moduł generowania publikacyjnych wykresów (300 DPI, język polski) spójnych
wizualnie z notatnikiem CDA `praca_inzynierska_plazmonika.ipynb`.

Wszystkie wykresy korzystają z identycznej palety kolorów (daltonizm-safe):
  - Au: #d95f02 (pomarańczowo-złoty)
  - Ag: #1f78b4 (niebieski)
  - Cu: #33a02c (zielony)
oraz typografii DejaVu Sans, bez dopisków roboczych i wewnętrznych kluczy kodu,
gotowej do bezpośredniego wstawienia do rozdziałów 4, 5, 6 i 7 pracy inżynierskiej.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle
import numpy as np
import pandas as pd

from .materials import MATERIAL_PARAMS


def configure_thesis_style() -> None:
    """Konfiguruje styl Matplotlib identyczny z notatnikiem CDA (300 DPI)."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.2,
        "axes.titlepad": 8.0,
        "axes.labelsize": 10.3,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "legend.fontsize": 8.2,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#cccccc",
        "figure.titlesize": 12.6,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.14,
        "axes.grid": True,
        "grid.alpha": 0.30,
        "grid.linestyle": "--",
        "lines.linewidth": 2.0,
        "mathtext.fontset": "dejavusans",
    })


def plot_mie_validation(
    spectrum_df: pd.DataFrame,
    convergence_df: pd.DataFrame,
    pml_df: pd.DataFrame,
    out_path: str | Path,
    material: str = "Ag",
    radius_nm: float = 15.0,
    wl_conv_nm: float = 252.0,
    pml_conv_df: Optional[pd.DataFrame] = None,
) -> Path:
    """
    Rysunek walidacyjny (Rozdział 4):
      A. Widmo przekrojów Mie Q_ext, Q_sca, Q_abs: 3D FEM (NGSolve) vs dokładna teoria Mie
         (z pikiem kwadrupolowym i dipolowym).
      B. Test zbieżności siatki (h = a/3, a/5, a/7) w maksimum rezonansu: błąd względny vs DOF.
      C. Weryfikacja warstwy PML: zanik amplitudy |E_sc(r)| oraz test wrażliwości rozmiaru PML.
    """
    configure_thesis_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(1, 3, figsize=(16.8, 5.0))
    fig.suptitle(
        rf"Walidacja pełnofalowego solvera 3D FEM (NGSolve HCurl) względem dokładnej teorii Mie "
        rf"({MATERIAL_PARAMS[material]['name']}, $a = {radius_nm:.0f}$ nm, model RPA–Drude)",
        y=1.02,
    )

    # Panel A: Widmo Q_ext, Q_sca, Q_abs
    ax = axs[0]
    wl_dense = spectrum_df["wavelength_nm"].to_numpy()
    ax.plot(wl_dense, spectrum_df["Q_ext_mie"], "-", color="#1f78b4", lw=2.2, label=r"$Q_{\mathrm{ext}}$ (Mie)")
    ax.plot(wl_dense, spectrum_df["Q_sca_mie"], "-", color="#33a02c", lw=2.0, label=r"$Q_{\mathrm{sca}}$ (Mie)")
    ax.plot(wl_dense, spectrum_df["Q_abs_mie"], "-", color="#d95f02", lw=2.0, label=r"$Q_{\mathrm{abs}}$ (Mie)")

    fem_mask = spectrum_df["Q_ext_fem"].notna()
    df_f = spectrum_df[fem_mask]
    ax.plot(df_f["wavelength_nm"], df_f["Q_ext_fem"], "o", color="#08306b", ms=5.8, label=r"$Q_{\mathrm{ext}}$ (FEM 3D)")
    ax.plot(df_f["wavelength_nm"], df_f["Q_sca_fem"], "s", color="#005a32", ms=5.2, label=r"$Q_{\mathrm{sca}}$ (FEM 3D)")
    ax.plot(df_f["wavelength_nm"], df_f["Q_abs_fem"], "^", color="#8c2d04", ms=5.2, label=r"$Q_{\mathrm{abs}}$ (FEM 3D)")
    ax.set(
        title=r"A. Widmo rozpraszania i absorpcji ($Q_{\mathrm{ext}}, Q_{\mathrm{sca}}, Q_{\mathrm{abs}}$)",
        xlabel=r"Długość fali $\lambda$ [nm]",
        ylabel=r"Sprawność przekroju czynnego $Q = \sigma / (\pi a^2)$ [-]",
    )
    ax.legend(loc="upper left", ncol=1, fontsize=7.8)

    # Panel B: Test zbieżności siatki w maksimum rezonansu
    ax = axs[1]
    labels = convergence_df["mesh_label"].astype(str).tolist()
    x_pos = np.arange(len(labels))
    width = 0.27
    ax.bar(x_pos - width, np.abs(convergence_df["err_Q_ext_pct"]), width, color="#1f78b4", label=r"$|\delta Q_{\mathrm{ext}}|$")
    ax.bar(x_pos, np.abs(convergence_df["err_Q_sca_pct"]), width, color="#33a02c", label=r"$|\delta Q_{\mathrm{sca}}|$")
    ax.bar(x_pos + width, np.abs(convergence_df["err_Q_abs_pct"]), width, color="#d95f02", label=r"$|\delta Q_{\mathrm{abs}}|$")
    max_err = 0.0
    for i, row in convergence_df.reset_index(drop=True).iterrows():
        y_top = max(abs(row["err_Q_ext_pct"]), abs(row["err_Q_sca_pct"]), abs(row["err_Q_abs_pct"]))
        max_err = max(max_err, y_top)
        ax.text(
            i,
            y_top + 0.10,
            f"{int(row['ndof']) // 1000}k DOF",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#333333",
        )
    ax.axhline(2.0, color="#b2182b", ls="--", lw=1.2, label="Próg walidacji 2%")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set(
        title=rf"B. Zbieżność siatki w piku rezonansu ($\lambda = {wl_conv_nm:.0f}$ nm)",
        xlabel="Rozdzielczość siatki w metalu",
        ylabel="Błąd względny względem teorii Mie [%]",
        ylim=(0, max(2.8, max_err * 1.42)),
    )
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel C: Weryfikacja PML (zanik |E_sc| i test rozmiaru domeny PML)
    ax = axs[2]
    r_nm = pml_df["r_nm"].to_numpy()
    amp_norm = pml_df["E_sc_norm"].to_numpy()
    r_pml_in = float(pml_df["R_pml_in_nm"].iloc[0])
    ax.semilogy(r_nm, amp_norm, color="#1f78b4", lw=2.3, label=r"$|\mathbf{E}_{\mathrm{sc}}(r)| / |\mathbf{E}_{\mathrm{sc}}(r_0)|$")
    ax.axvline(r_pml_in, color="#b2182b", ls="--", lw=1.4, label=rf"Granica PML ($R_{{\mathrm{{PML}}}} = {r_pml_in:.0f}$ nm)")
    ax.axvspan(r_pml_in, float(r_nm[-1]), color="#fde0dd", alpha=0.45, zorder=0, label="Obszar pochłaniający PML")
    if pml_conv_df is not None and len(pml_conv_df) > 0:
        max_pml_err = float(np.max(np.abs(pml_conv_df["err_Q_ext_pct"])))
        t_min = float(pml_conv_df["pml_thickness_nm"].min())
        t_max = float(pml_conv_df["pml_thickness_nm"].max())
        ax.text(
            0.97,
            0.95,
            rf"Test domeny PML ($t_{{\mathrm{{PML}}}} \in [{t_min:.0f}, {t_max:.0f}]$ nm):"
            "\n"
            rf"$\max|\delta Q_{{\mathrm{{ext}}}}| = {max_pml_err:.2f}\%$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )
    ax.set(
        title=r"C. Weryfikacja tłumienia PML (fala wychodząca $e^{+ikr}$)",
        xlabel=r"Odległość radialna od środka sfery $r$ [nm]",
        ylabel=r"Znormalizowana amplituda $|\mathbf{E}_{\mathrm{sc}}|$ [-]",
        ylim=(1e-4, 3.0),
    )
    ax.legend(loc="lower left", fontsize=7.6)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_chain_field_and_decay(
    x_grid_nm: np.ndarray,
    z_grid_nm: np.ndarray,
    e_norm_2d: np.ndarray,
    sphere_centers_z_nm: np.ndarray,
    radius_nm: float,
    sphere_indices: np.ndarray,
    fem_decay_norm: np.ndarray,
    cda_decay_norm: Optional[np.ndarray],
    L_prop_fem_um: float,
    L_prop_cda_um: Optional[float],
    out_path: str | Path,
    title: str,
    vmin: float = 0.05,
    vmax: Optional[float] = None,
    dipole_z_nm: Optional[float] = None,
    plane_axis_label: str = r"Współrzędna poprzeczna $x$ [nm]",
    panel_a_title: str = r"A. Mapa 2D pola $|\mathbf{E}| / |\mathbf{E}_{\mathrm{dip,vac}}(d)|$ i hot-spoty w szczelinach",
    colorbar_label: str = r"$|\mathbf{E}| / |\mathbf{E}_{\mathrm{dip,vac}}(d)|$ (skala log.)",
    R2_fem: Optional[float] = None,
    L_prop_env_fem_um: Optional[float] = None,
    env_r2_fem: Optional[float] = None,
    regime_fem: Optional[str] = None,
    regime_cda: Optional[str] = None,
) -> Path:
    """
    Rysunek rozkładu pola 2D i zaniku energii wzdłuż nanołańcucha:
      A. Mapa 2D pola o fizycznej normalizacji (wzg. |E_dip,vac(d)| dla dipola lub |E_0| dla fali płaskiej).
      B. Profil zaniku mocy absorbowanej P_abs,l / P_abs,1 (3D FEM vs CDA) z jawnym R^2
         oraz dopasowaniem do obwiedni strzałek w reżimie fali stojącej.
    """
    configure_thesis_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(1, 2, figsize=(15.8, 5.2), gridspec_kw={"width_ratios": [1.42, 1.0]})
    fig.suptitle(title, y=1.02)

    # Panel A: Mapa 2D pola
    ax = axs[0]
    data_pos = np.maximum(e_norm_2d, vmin)
    if vmax is None:
        vmax = float(np.percentile(data_pos, 99.5))
        vmax = max(vmax, vmin * 10.0)
    im = ax.pcolormesh(
        z_grid_nm,
        x_grid_nm,
        data_pos,
        shading="auto",
        cmap="inferno",
        norm=LogNorm(vmin=vmin, vmax=vmax),
    )
    for zc in sphere_centers_z_nm:
        circ = Circle((float(zc), 0.0), radius_nm, fill=False, ec="cyan", lw=1.2, ls="-", alpha=0.9)
        ax.add_patch(circ)
    if dipole_z_nm is not None:
        ax.plot(dipole_z_nm, 0.0, "*", color="#00ff88", ms=11, mec="black", mew=0.7, label="Emiter (dipol)")
        ax.legend(loc="upper right", facecolor="#1a1a2e", edgecolor="#888888", labelcolor="white", fontsize=8.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set(
        title=panel_a_title,
        xlabel=r"Współrzędna wzdłuż osi łańcucha $z$ [nm]",
        ylabel=plane_axis_label,
    )
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.88)
    cbar.set_label(colorbar_label)

    # Panel B: Zanik mocy absorbowanej wzdłuż nanosfer (FEM vs CDA)
    ax = axs[1]
    z_rel_nm = sphere_centers_z_nm - sphere_centers_z_nm[0]
    r2_txt = rf", $R^2 = {R2_fem:.2f}$" if R2_fem is not None else ""
    if np.isfinite(L_prop_fem_um):
        lbl_fem = rf"FEM 3D ($L_{{\mathrm{{OLS}}}} = {L_prop_fem_um:.3f}\,\mu\mathrm{{m}}${r2_txt})"
    else:
        lbl_fem = "FEM 3D (brak zaniku)"
    ax.semilogy(sphere_indices, fem_decay_norm, "o-", color="#1f78b4", lw=2.3, ms=5.8, label=lbl_fem)

    if cda_decay_norm is not None:
        if regime_cda == "non_decaying" or (L_prop_cda_um is not None and not np.isfinite(L_prop_cda_um)):
            lbl_cda = "CDA (brak zaniku / fala stojąca)"
        elif L_prop_cda_um is not None:
            lbl_cda = rf"CDA ($L_{{\mathrm{{OLS}}}} = {L_prop_cda_um:.3f}\,\mu\mathrm{{m}}$)"
        else:
            lbl_cda = "Model CDA (skończony łańcuch)"
        ax.semilogy(sphere_indices, cda_decay_norm, "s--", color="#d95f02", lw=2.0, ms=4.8, label=lbl_cda)

    # Dopasowanie wykładnicze: dla reżimu fali stojącej pokazujemy obwiednię strzałek,
    # natomiast dla czystego zaniku MNK wycentrowane na rzeczywistym przecięciu regresji.
    n_sp = len(z_rel_nm)
    sl = slice(1, n_sp - 1 if n_sp >= 5 else n_sp)
    if (
        regime_fem == "standing_wave"
        and L_prop_env_fem_um is not None
        and np.isfinite(L_prop_env_fem_um)
        and L_prop_env_fem_um > 0
    ):
        # Zidentyfikuj strzałki do zakotwiczenia obwiedni
        y_arr = np.asarray(fem_decay_norm, dtype=float)
        peaks = [
            i
            for i in range(1, n_sp)
            if y_arr[i] > 0
            and (i == 1 or y_arr[i] >= y_arr[i - 1])
            and (i == n_sp - 1 or y_arr[i] >= y_arr[i + 1])
            and not (i == 1 and n_sp > 2 and y_arr[1] < y_arr[2])
            and not (i == n_sp - 1 and n_sp > 2 and y_arr[n_sp - 1] < y_arr[n_sp - 2])
        ]
        if len(peaks) >= 2:
            zp = z_rel_nm[peaks]
            log_c_env = float(np.mean(np.log(y_arr[peaks]) + zp / (L_prop_env_fem_um * 1e3)))
            env_curve = np.exp(log_c_env - z_rel_nm / (L_prop_env_fem_um * 1e3))
            env_r2_txt = rf", $R^2={env_r2_fem:.2f}$" if env_r2_fem is not None else ""
            ax.semilogy(
                sphere_indices[1:],
                env_curve[1:],
                ":",
                color="#222222",
                lw=1.8,
                label=rf"Obwiednia strzałek ($L_{{\mathrm{{env}}}} = {L_prop_env_fem_um:.2f}\,\mu\mathrm{{m}}${env_r2_txt})",
            )
    elif np.isfinite(L_prop_fem_um) and L_prop_fem_um > 0:
        log_c = float(np.mean(np.log(np.maximum(fem_decay_norm[sl], 1e-30)) + z_rel_nm[sl] / (L_prop_fem_um * 1e3)))
        fit_curve = np.exp(log_c - z_rel_nm / (L_prop_fem_um * 1e3))
        ax.semilogy(
            sphere_indices[1:],
            fit_curve[1:],
            ":",
            color="#222222",
            lw=1.7,
            label=rf"Dopasowanie MNK ($\propto \exp(-z / L_{{\mathrm{{OLS}}}})$)",
        )

    ax.set(
        title=r"B. Zanik mocy absorbowanej $P_{\mathrm{abs}, l} / P_{\mathrm{abs}, 1}$ wzdłuż łańcucha",
        xlabel=r"Indeks nanosfery $l$",
        ylabel=r"Znormalizowana moc $P_{\mathrm{abs}, l} / P_{\mathrm{abs}, 1}$ [-]",
    )
    ax.set_xticks(sphere_indices)
    ax.legend(loc="lower left", fontsize=7.8)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_plane_wave_map_and_spectrum(
    x_grid_nm: np.ndarray,
    z_grid_nm: np.ndarray,
    e_enh_2d: np.ndarray,
    sphere_centers_z_nm: np.ndarray,
    radius_nm: float,
    spectrum_df: pd.DataFrame,
    wl_oper_nm: float,
    wl_mie_nm: float,
    out_path: str | Path,
    material: str = "Ag",
    d_over_a: float = 3.0,
    n_spheres: int = 10,
) -> Path:
    """
    Rysunek pobudzenia falą płaską (polaryzacja podłużna L, |E_0| = 1):
      A. Rzeczywista mapa 2D wzmocnienia pola lokalnego |E| / |E_0| z hot-spotami w szczelinach.
      B. Pełnofalowe widmo odpowiedzi łańcucha Q_ext(lambda), Q_sca(lambda), Q_abs(lambda).
    """
    configure_thesis_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(1, 2, figsize=(15.8, 5.0), gridspec_kw={"width_ratios": [1.42, 1.0]})
    fig.suptitle(
        rf"Pobudzenie falą płaską (pol. L): mapa wzmocnienia $|\mathbf{{E}}|/|\mathbf{{E}}_0|$ i widmo odpowiedzi łańcucha — "
        rf"{MATERIAL_PARAMS[material]['name']}, $a = {radius_nm:.0f}$ nm, $d/a = {d_over_a:.1f}$, $N = {n_spheres}$",
        y=1.02,
    )

    # Panel A: Rzeczywista mapa |E| / |E_0|
    ax = axs[0]
    vmin = 0.25
    data_pos = np.maximum(e_enh_2d, vmin)
    vmax = max(float(np.percentile(data_pos, 99.8)), 5.0)
    im = ax.pcolormesh(
        z_grid_nm,
        x_grid_nm,
        data_pos,
        shading="auto",
        cmap="inferno",
        norm=LogNorm(vmin=vmin, vmax=vmax),
    )
    for zc in sphere_centers_z_nm:
        circ = Circle((float(zc), 0.0), radius_nm, fill=False, ec="cyan", lw=1.2, alpha=0.9)
        ax.add_patch(circ)
    ax.set_aspect("equal", adjustable="box")
    ax.set(
        title=rf"A. Mapa 2D wzmocnienia $|\mathbf{{E}}|/|\mathbf{{E}}_0|$ przy $\lambda = {wl_oper_nm:.1f}$ nm",
        xlabel=r"Współrzędna wzdłuż osi łańcucha $z$ [nm]",
        ylabel=r"Współrzędna poprzeczna $y$ [nm]",
    )
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.88)
    cbar.set_label(r"Wzmocnienie $|\mathbf{E}| / |\mathbf{E}_0|$ (skala log.)")

    # Panel B: Widmo odpowiedzi łańcucha Q_ext, Q_sca, Q_abs
    ax = axs[1]
    wls = spectrum_df["wavelength_nm"].to_numpy()
    ax.plot(wls, spectrum_df["Q_ext"], "o-", color="#1f78b4", lw=2.2, ms=5.5, label=r"$Q_{\mathrm{ext}}$ (łańcuch, FEM 3D)")
    ax.plot(wls, spectrum_df["Q_sca"], "s-", color="#33a02c", lw=2.0, ms=5.0, label=r"$Q_{\mathrm{sca}}$ (FEM 3D)")
    ax.plot(wls, spectrum_df["Q_abs"], "^-", color="#d95f02", lw=2.0, ms=5.0, label=r"$Q_{\mathrm{abs}}$ (FEM 3D)")
    ax.axvline(wl_mie_nm, color="#666666", ls=":", lw=1.4, label=rf"Rezonans 1 sfery $\lambda_{{\mathrm{{Mie}}}} = {wl_mie_nm:.1f}$ nm")
    ax.axvline(wl_oper_nm, color="#b2182b", ls="--", lw=1.4, label=rf"Punkt pracy $0.990\,\omega_{{\mathrm{{Mie}}}}$ ({wl_oper_nm:.1f} nm)")
    ax.set(
        title=r"B. Widmo przekrojów czynnych łańcucha ($Q = \sigma / (N\pi a^2)$)",
        xlabel=r"Długość fali $\lambda$ [nm]",
        ylabel=r"Sprawność przekroju czynnego $Q$ [-]",
    )
    ax.legend(loc="upper left", fontsize=7.6)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_k2_summary_comparison(
    summary_df: pd.DataFrame,
    transverse_df: pd.DataFrame,
    out_path: str | Path,
) -> Path:
    """
    Zbiorcze zestawienie pełnofalowe 3D FEM vs CDA (4 panele, 300 DPI):
      A. Sprawność sprzężenia beta_guided (dobrze określona dla skończonych N, kontrast L vs T).
      B. Wzmocnienie pola lokalnego w szczelinie max(|E|/|E_0|) dla fali płaskiej (w tym zagęszczone d/a=2.2).
      C. Profil poprzeczny konfinacji pola w środku szczeliny: FWHM(|E| i |E|^2) vs granica dyfrakcyjna lambda/2.
      D. Analiza zaniku propagacji L_prop z jawnym R^2 i klasyfikacją reżimu (fala stojąca / stop-band).
    """
    configure_thesis_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(2, 2, figsize=(15.4, 9.6))
    fig.suptitle(
        "Pełnofalowa weryfikacja 3D FEM względem modelu CDA: sprzężenie, hot-spoty, konfinacja poddyfrakcyjna i zanik modu",
        y=1.01,
    )

    labels = [
        f"{r['Material']} ({r['Polarization']})\n$a={r['a_nm']:.0f}$, $d/a={r['d_over_a']:.1f}$\n$N={int(r['N_spheres'])}$"
        for _, r in summary_df.iterrows()
    ]
    x = np.arange(len(labels))
    w = 0.35

    # Panel A: beta_guided (FEM vs CDA)
    ax = axs[0, 0]
    ax.bar(x - w / 2, summary_df["beta_guided_fem"], w, color="#1f78b4", label="FEM 3D (NGSolve)")
    ax.bar(x + w / 2, summary_df["beta_guided_cda"], w, color="#d95f02", label="CDA (ten sam skończony $N$)")
    for xi, vf, vc in zip(x, summary_df["beta_guided_fem"], summary_df["beta_guided_cda"]):
        ax.text(xi - w / 2, vf + 0.015, f"{vf:.2f}", ha="center", va="bottom", fontsize=7.6, color="#08306b")
        ax.text(xi + w / 2, vc + 0.015, f"{vc:.2f}", ha="center", va="bottom", fontsize=7.6, color="#8c2d04")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set(
        title=r"A. Sprawność przekazu do łańcucha $\beta_{\mathrm{guided}}$ (L vs T oraz $d/a=2.2$)",
        ylabel=r"Sprawność sprzężenia $\beta_{\mathrm{guided}}$ [-]",
        ylim=(0.0, max(0.82, float(summary_df[["beta_guided_fem", "beta_guided_cda"]].to_numpy().max()) * 1.24)),
    )
    ax.legend(loc="upper right", fontsize=8.2)

    # Panel B: Wzmocnienie pola w szczelinie (fala płaska)
    ax = axs[0, 1]
    colors = [
        "#6baed6" if r["Polarization"] == "T" else str(MATERIAL_PARAMS[r["Material"]]["color"])
        for _, r in summary_df.iterrows()
    ]
    bars = ax.bar(x, summary_df["hotspot_enhancement_max"], 0.50, color=colors, edgecolor="#222222", lw=0.8)
    for b, val in zip(bars, summary_df["hotspot_enhancement_max"]):
        ax.text(b.get_x() + b.get_width() / 2.0, val + 0.8, f"{val:.1f}x", ha="center", va="bottom", fontsize=8.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set(
        title=r"B. Wzmocnienie pola w szczelinie $\max(|\mathbf{E}|/|\mathbf{E}_0|)$ (fala płaska)",
        ylabel=r"Wzmocnienie pola lokalnego $|\mathbf{E}| / |\mathbf{E}_0|$ [-]",
        ylim=(0.0, float(summary_df["hotspot_enhancement_max"].max()) * 1.22),
    )

    # Panel C: Profil poprzeczny i konfinacja poddyfrakcyjna (FWHM vs lambda/2)
    ax = axs[1, 0]
    gap_prof = transverse_df[transverse_df["Location"] == "mid_gap"].sort_values("t_nm")
    sph_prof = transverse_df[transverse_df["Location"] == "mid_sphere"].sort_values("t_nm")
    if len(gap_prof) > 0:
        t_g = gap_prof["t_nm"].to_numpy()
        e_g = gap_prof["E_norm"].to_numpy()
        i_g = gap_prof["I_norm"].to_numpy()
        fwhm_e = float(gap_prof["fwhm_E_nm"].iloc[0])
        fwhm_i = float(gap_prof["fwhm_I_nm"].iloc[0])
        diff_lim = float(gap_prof["diffraction_limit_nm"].iloc[0])
        ax.plot(t_g, i_g, "-", color="#1f78b4", lw=2.3, label=rf"Intensywność $|\mathbf{{E}}|^2$ w szczelinie ($\mathrm{{FWHM}} = {fwhm_i:.1f}$ nm)")
        ax.plot(t_g, e_g, "--", color="#d95f02", lw=2.0, label=rf"Amplituda $|\mathbf{{E}}|$ w szczelinie ($\mathrm{{FWHM}} = {fwhm_e:.1f}$ nm)")
        if len(sph_prof) > 0:
            fwhm_is = float(sph_prof["fwhm_I_nm"].iloc[0])
            ax.plot(
                sph_prof["t_nm"].to_numpy(),
                sph_prof["I_norm"].to_numpy(),
                ":",
                color="#33a02c",
                lw=1.9,
                label=rf"$|\mathbf{{E}}|^2$ na równiku sfery ($\mathrm{{FWHM}} = {fwhm_is:.1f}$ nm)",
            )
        ax.axhline(0.5, color="#555555", ls=":", lw=1.1)
        ax.axvspan(-0.5 * fwhm_i, 0.5 * fwhm_i, color="#bdd7e7", alpha=0.35, zorder=0)
        ax.axvline(-0.5 * diff_lim, color="#b2182b", ls="--", lw=1.3, label=rf"Granica dyfrakcyjna $\lambda/2 = {diff_lim:.1f}$ nm")
        ax.axvline(+0.5 * diff_lim, color="#b2182b", ls="--", lw=1.3)
        ax.text(
            0.03,
            0.94,
            rf"Konfinacja $(\lambda/2)/\mathrm{{FWHM}}_{{|\mathbf{{E}}|^2}} = {diff_lim / fwhm_i:.1f}\times$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.3,
            fontweight="bold",
            color="#08306b",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#9ecae1", alpha=0.94),
        )
    ax.set(
        title=r"C. Profil poprzeczny konfinacji pola (Ag, $a=15$ nm, $d=3a$, pol. L)",
        xlabel=r"Odległość poprzeczna od osi łańcucha $x$ [nm]",
        ylabel=r"Znormalizowany profil poprzeczny [-]",
        xlim=(-75.0, 75.0),
        ylim=(0.0, 1.42),
    )
    ax.legend(loc="upper right", fontsize=7.4)

    # Panel D: Uczciwa analiza zaniku L_prop (OLS z jawną klasyfikacją R^2 / fala stojąca / stop-band)
    ax = axs[1, 1]
    l_fem_plot = []
    hatches_fem = []
    notes_fem = []
    for _, r in summary_df.iterrows():
        reg = str(r["regime_fem"])
        r2v = float(r["fit_r2_fem"])
        l_ols = float(r["L_prop_fem_um"])
        if reg == "stop_band":
            l_fem_plot.append(l_ols if np.isfinite(l_ols) else 0.0)
            hatches_fem.append("xx")
            notes_fem.append(f"stop-band\n$R^2={r2v:.2f}$")
        elif reg == "standing_wave":
            l_fem_plot.append(l_ols if np.isfinite(l_ols) else 0.0)
            hatches_fem.append("//")
            notes_fem.append(f"fala stoj.\n$R^2={r2v:.2f}$")
        elif np.isfinite(l_ols):
            l_fem_plot.append(l_ols)
            hatches_fem.append("")
            notes_fem.append(f"$R^2={r2v:.2f}$")
        else:
            l_fem_plot.append(0.0)
            hatches_fem.append("xx")
            notes_fem.append("brak zaniku")

    l_cda_inf = summary_df["L_prop_cda_inf_um"].to_numpy(dtype=float)
    bars_f = ax.bar(x - w / 2, l_fem_plot, w, color="#1f78b4", edgecolor="#1a1a1a", lw=0.8, label=r"FEM 3D ($L_{\mathrm{OLS}}$, skończony $N$)")
    for b, hch, note, val in zip(bars_f, hatches_fem, notes_fem, l_fem_plot):
        if hch:
            b.set_hatch(hch)
        ax.text(b.get_x() + b.get_width() / 2.0, val + 0.018, note, ha="center", va="bottom", fontsize=6.9, color="#1a1a1a")

    ax.bar(x + w / 2, np.nan_to_num(l_cda_inf, nan=0.0), w, color="#33a02c", alpha=0.82, edgecolor="#1a1a1a", lw=0.8, label=r"CDA ($N = \infty$, $\max_k L_{\mathrm{prop}}$)")
    ymax_d = max(0.95, max(max(l_fem_plot), float(np.nanmax(l_cda_inf))) * 1.28)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set(
        title=r"D. Zasięg $L_{\mathrm{prop}}$ z flagą reżimu (kreskowanie //: fala stojąca $R^2 < 0.7$)",
        ylabel=r"$L_{\mathrm{prop}}$ [$\mu$m]",
        ylim=(0.0, ymax_d),
    )
    ax.legend(loc="upper left", fontsize=7.8)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_emitter_k3_comparison(
    fem_h_df: pd.DataFrame,
    cda_k3_df: pd.DataFrame,
    out_path: str | Path,
    material: str = "Ag",
    radius_nm: float = 15.0,
    d_over_a: float = 3.0,
    n_spheres: int = 7,
) -> Path:
    """
    Rysunek weryfikacji sprzężenia emitera kwantowego z nanołańcuchem (3D FEM vs CDA):
      A. Całkowity czynnik Purcella Gamma_tot/gamma_0 = F_P + quenching: 3D FEM vs CDA + podział F_rad / F_abs.
      B. Sprawność sprzężenia beta(h) (beta_guided oraz beta_nonrad): 3D FEM vs CDA.
      C. Stosunek ilościowy FEM 3D / CDA w funkcji odległości h (analiza retardacji i efektów skończonych).
    """
    configure_thesis_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    col = str(MATERIAL_PARAMS[material]["color"])
    fig, axs = plt.subplots(1, 3, figsize=(16.8, 5.0))
    fig.suptitle(
        rf"Pełnofalowa weryfikacja 3D FEM sprzężenia emitera kwantowego: czynnik Purcella $F_P(h)$, quenching i sprawność $\beta(h)$ "
        rf"({MATERIAL_PARAMS[material]['name']}, $a={radius_nm:.0f}$ nm, $d={d_over_a:.0f}a$, $N={n_spheres}$, pol. L)",
        y=1.02,
    )

    h_fem = fem_h_df["h_nm"].to_numpy()
    cda_sub = cda_k3_df[(cda_k3_df["Section"] == "Purcell_h") & (cda_k3_df["Material"] == material)].sort_values("h_nm")
    h_cda = cda_sub["h_nm"].to_numpy()
    gamma_tot_cda_csv = (cda_sub["Purcell_F_dip"] + cda_sub["gamma_quench"]).to_numpy()

    # Panel A: Gamma_tot / gamma_0 oraz rozkład F_rad / F_abs
    ax = axs[0]
    ax.semilogy(h_cda, gamma_tot_cda_csv, "-", color="#444444", lw=2.0, label=r"CDA ($F_{P,\mathrm{dip}} + \Gamma_{\mathrm{quench}}$, $N=20$)")
    ax.semilogy(h_fem, fem_h_df["Gamma_tot_cda_sameN"], "--", color="#d95f02", lw=1.8, label=rf"CDA dokładne ($N={n_spheres}$)")
    ax.semilogy(h_fem, fem_h_df["F_tot_fem"], "o-", color=col, lw=2.2, ms=6.0, label=r"FEM 3D: $F_{\mathrm{tot}} = (P_{\mathrm{rad}}+P_{\mathrm{abs}})/P_0$")
    ax.semilogy(h_fem, fem_h_df["F_abs_fem"], "s:", color="#e31a1c", lw=1.5, ms=4.8, label=r"FEM 3D: $F_{\mathrm{abs}}$ (straty + prowadzenie)")
    ax.semilogy(h_fem, fem_h_df["F_rad_fem"], "^:", color="#33a02c", lw=1.5, ms=4.8, label=r"FEM 3D: $F_{\mathrm{rad}}$ (promieniowanie)")
    ax.axvspan(8.0, 20.0, color="#fff2b2", alpha=0.45, zorder=0)
    ax.set(
        title=r"A. Całkowita szybkość emisji $\Gamma_{\mathrm{tot}}/\gamma_0$ vs $h$",
        xlabel=r"Odległość emitera od powierzchni sfery $h$ [nm]",
        ylabel=r"Znormalizowana szybkość emisji $\Gamma / \gamma_0$ [-]",
        xlim=(2, 36),
    )
    ax.legend(loc="upper right", fontsize=7.4)

    # Panel B: beta_guided(h) oraz porównanie z CDA
    ax = axs[1]
    ax.plot(h_cda, cda_sub["beta_guided"], "-", color="#444444", lw=1.9, label=r"CDA: $\beta_{\mathrm{guided}}$ ($N=20$)")
    ax.plot(h_fem, fem_h_df["beta_guided_cda_sameN"], "--", color="#d95f02", lw=1.9, label=rf"CDA: $\beta_{{\mathrm{{guided}}}}$ ($N={n_spheres}$)")
    ax.plot(h_fem, fem_h_df["beta_guided_fem"], "o-", color=col, lw=2.3, ms=6.0, label=rf"FEM 3D: $P_{{\mathrm{{chain}}(l\geq 2)}}/P_{{\mathrm{{tot}}}}$")
    ax.plot(h_fem, fem_h_df["beta_nonrad_fem"], "v:", color="#6a3d9a", lw=1.5, ms=4.8, label=r"FEM 3D: $P_{\mathrm{abs,tot}}/P_{\mathrm{tot}}$")
    ax.axvspan(8.0, 20.0, color="#fff2b2", alpha=0.45, zorder=0, label=r"Okno optymalne $h \in [8, 20]$ nm")
    ax.set(
        title=r"B. Sprawność przekazu do łańcucha $\beta_{\mathrm{guided}}(h)$",
        xlabel=r"Odległość emitera $h$ [nm]",
        ylabel=r"Sprawność $\beta$ [-]",
        xlim=(2, 36),
        ylim=(0.0, 1.02),
    )
    ax.legend(loc="lower right", fontsize=7.6)

    # Panel C: Stosunek FEM / CDA — legenda umieszczona w wolnej strefie `lower right` (zero nakładania!)
    ax = axs[2]
    ratio_F = fem_h_df["F_tot_fem"].to_numpy() / fem_h_df["Gamma_tot_cda_sameN"].to_numpy()
    ratio_b = fem_h_df["beta_guided_fem"].to_numpy() / np.maximum(fem_h_df["beta_guided_cda_sameN"].to_numpy(), 1e-6)
    ax.plot(h_fem, ratio_F, "o-", color=col, lw=2.2, ms=6.0, label=r"$F_{\mathrm{tot}}^{\mathrm{FEM}} / \Gamma_{\mathrm{tot}}^{\mathrm{CDA}}$")
    ax.plot(h_fem, ratio_b, "s--", color="#d95f02", lw=2.0, ms=5.5, label=r"$\beta_{\mathrm{guided}}^{\mathrm{FEM}} / \beta_{\mathrm{guided}}^{\mathrm{CDA}}$")
    ax.axhline(1.0, color="#333333", ls=":", lw=1.4, label="Idealna zgodność (1.0)")
    ax.axvspan(8.0, 20.0, color="#fff2b2", alpha=0.45, zorder=0)
    y_all = np.concatenate([ratio_F[np.isfinite(ratio_F)], ratio_b[np.isfinite(ratio_b)]])
    y_hi = max(2.25, float(np.max(y_all)) * 1.15) if len(y_all) else 2.25
    ax.set(
        title=r"C. Stosunek ilościowy FEM 3D / CDA w funkcji $h$",
        xlabel=r"Odległość emitera $h$ [nm]",
        ylabel="Stosunek FEM / CDA [-]",
        xlim=(2, 36),
        ylim=(0.25, y_hi),
    )
    ax.legend(loc="lower right", fontsize=8.0)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_substrate_k6_comparison(
    fem_sub_df: pd.DataFrame,
    cda_k6_df: pd.DataFrame,
    out_path: str | Path,
    material: str = "Ag",
) -> Path:
    """
    Rysunek wpływu absorbującego podłoża krzemowego (c-Si) i warstwy dystansowej SiO2:
      A. Porównanie udziału strat omowych w metalu P_metal/(P_metal+P_Si) (bez P_rad),
         nieobcinanej transmisji końca łańcucha T(h)/T_SiO2 oraz odzysku L_prop w modelu FGR.
      B. Stosunek strat niepromienistych w podłożu c-Si do strat w metalu P_Si / P_metal
         na zbieżnej siatce c-Si względem kwazistatycznego modelu FGR Jacaka (2019).
    """
    configure_thesis_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    col = str(MATERIAL_PARAMS[material]["color"])
    cda_mat = cda_k6_df[cda_k6_df["Material"] == material].sort_values("h_spacer_nm")
    n_sp = int(fem_sub_df["N_spheres"].iloc[0]) if "N_spheres" in fem_sub_df.columns else 5

    fig, axs = plt.subplots(1, 2, figsize=(14.2, 5.1))
    fig.suptitle(
        rf"Pełnofalowa weryfikacja 3D FEM wpływu podłoża c-Si i warstwy dystansowej $\mathrm{{SiO}}_2$ "
        rf"({MATERIAL_PARAMS[material]['name']}, $a=15$ nm, $d=3a$, $N={n_sp}$, pol. L)",
        y=1.02,
    )

    # Panel A: Bilans strat w metalu vs transmisja vs odzysk L_prop FGR
    ax = axs[0]
    ax.plot(
        cda_mat["h_spacer_nm"],
        cda_mat["Recovery_pct"],
        "--",
        color="#d95f02",
        lw=2.2,
        label=r"CDA (FGR Jacak 2019): odzysk $L_{\mathrm{prop}}(h)/L_{\mathrm{SiO}_2}$",
    )
    ax.plot(
        fem_sub_df["h_spacer_nm"],
        fem_sub_df["recovery_energy_balance_pct"],
        "o-",
        color=col,
        lw=2.3,
        ms=6.5,
        label=r"FEM 3D: udział mocy w metalu $P_{\mathrm{metal}}/(P_{\mathrm{metal}}+P_{\mathrm{Si}})$ (bez $P_{\mathrm{rad}}$)",
    )
    max_y = 112.0
    if "transmission_recovery_pct" in fem_sub_df.columns:
        max_y = max(max_y, float(fem_sub_df["transmission_recovery_pct"].max()) + 10.0)
        ax.plot(
            fem_sub_df["h_spacer_nm"],
            fem_sub_df["transmission_recovery_pct"],
            "s:",
            color="#6a3d9a",
            lw=1.8,
            ms=5.2,
            label=r"FEM 3D: transmisja końca łańcucha $T(h)/T_{\mathrm{SiO}_2}$",
        )
    ax.axvline(20.0, color="#33a02c", ls="--", lw=1.3, label=r"Rekomendowany spacer $h_{\mathrm{spacer}} = 20$ nm")
    ax.axhline(100.0, color="#666666", ls=":", lw=1.2, label=r"Poziom odniesienia czystej $\mathrm{SiO}_2$ (100%)")
    ax.axvspan(20.0, max(42.0, float(fem_sub_df["h_spacer_nm"].max())), color="#d9f0d3", alpha=0.35, zorder=0)
    ax.set(
        title=r"A. Redukcja strat podłożowych i transmisja w funkcji grubości $\mathrm{SiO}_2$",
        xlabel=r"Grubość warstwy dystansowej $\mathrm{SiO}_2$ $h_{\mathrm{spacer}}$ [nm]",
        ylabel="Wskaźnik odzysku / udział mocy [%]",
        ylim=(0.0, max_y),
    )
    ax.legend(loc="lower right", fontsize=7.2)

    # Panel B: Stosunek strat w podłożu Si do strat omowych w metalu P_Si / P_metal vs FGR
    ax = axs[1]
    cda_ratio = (cda_mat["gamma_Si_FGR_norm"] / cda_mat["gamma_ohm_norm"]).to_numpy()
    ax.plot(cda_mat["h_spacer_nm"], cda_ratio, "--", color="#d95f02", lw=2.2, label=r"CDA FGR: $\gamma_{\mathrm{Si}}/\gamma_{\mathrm{ohm}} = 3[a/(a+h)]^3$")
    ax.plot(
        fem_sub_df["h_spacer_nm"],
        fem_sub_df["ratio_P_Si_to_P_metal"],
        "s-",
        color="#e31a1c",
        lw=2.3,
        ms=6.2,
        label=r"FEM 3D: $P_{\mathrm{Si}} / P_{\mathrm{metal}}$ (zbieżna siatka c-Si)",
    )
    ax.axvline(20.0, color="#33a02c", ls="--", lw=1.3, label=r"$h_{\mathrm{spacer}} = 20$ nm")
    ax.axvspan(20.0, max(42.0, float(fem_sub_df["h_spacer_nm"].max())), color="#d9f0d3", alpha=0.35, zorder=0)
    ax.set(
        title=r"B. Stosunek strat w podłożu c-Si do strat omowych w metalu",
        xlabel=r"Grubość warstwy dystansowej $\mathrm{SiO}_2$ $h_{\mathrm{spacer}}$ [nm]",
        ylabel=r"Stosunek strat $P_{\mathrm{Si}} / P_{\mathrm{metal}}$ [-]",
    )
    ax.legend(loc="upper right", fontsize=7.9)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_drude_vs_johnson_christy(
    df_models: pd.DataFrame,
    out_path: str | Path,
    radius_nm: float = 15.0,
) -> Path:
    """
    Porównanie widm ekstynkcji Q_ext(lambda) pojedynczej nanosfery Au i Ag (a = 15 nm)
    w modelu RPA–Drude (UV) oraz dla tablicowych danych Johnsona–Christy'ego (zakres widzialny,
    z poprawką powierzchniową Kreibiga–Vollmera i bez niej) wraz z punktami kontrolnymi 3D FEM.
    """
    configure_thesis_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(1, 2, figsize=(14.0, 5.0))
    fig.suptitle(
        rf"Przejście z modelu RPA–Drude (UV) do tablicowych danych "
        rf"Johnsona–Christy'ego (zakres widzialny, $a = {radius_nm:.0f}$ nm)",
        y=1.02,
    )

    fem_label_map = {
        "rpa_drude": "Model RPA–Drude (FEM 3D)",
        "jc_size": r"Johnson–Christy + $\Delta\gamma_{\mathrm{surf}}(a)$ (FEM 3D)",
    }

    for idx, mat in enumerate(("Ag", "Au")):
        ax = axs[idx]
        sub = df_models[df_models["Material"] == mat]

        for model_key, ls, c_line, lbl in [
            ("rpa_drude", "-", "#1f78b4" if mat == "Ag" else "#d95f02", "Model RPA–Drude (teoria Mie)"),
            ("jc_bulk", "--", "#555555", "Johnson–Christy (objętościowy, Mie)"),
            ("jc_size", "-", "#33a02c", r"Johnson–Christy + $\Delta\gamma_{\mathrm{surf}}(a)$ (Mie)"),
        ]:
            sm = sub[sub["Model"] == model_key].sort_values("wavelength_nm")
            ax.plot(sm["wavelength_nm"], sm["Q_ext_mie"], ls=ls, color=c_line, lw=2.1, label=lbl)
            fem_pts = sm[sm["Q_ext_fem"].notna()]
            if len(fem_pts) > 0:
                ax.plot(
                    fem_pts["wavelength_nm"],
                    fem_pts["Q_ext_fem"],
                    "o",
                    color=c_line,
                    mec="black",
                    mew=0.6,
                    ms=6.5,
                    label=fem_label_map.get(model_key, "FEM 3D"),
                )
        ax.axvspan(380.0, 750.0, color="#fff2b2", alpha=0.28, zorder=0, label="Zakres widzialny (380–750 nm)")
        ax.set(
            title=f"{'A' if idx == 0 else 'B'}. {MATERIAL_PARAMS[mat]['name']}",
            xlabel=r"Długość fali $\lambda$ [nm]",
            ylabel=r"Sprawność ekstynkcji $Q_{\mathrm{ext}}$ [-]",
            xlim=(200.0, 700.0),
        )
        ax.legend(loc="upper right", fontsize=7.4)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
