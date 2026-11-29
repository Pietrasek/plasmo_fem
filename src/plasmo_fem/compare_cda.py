"""
Moduł wczytywania danych referencyjnych CDA z plików CSV oraz ilościowego
porównania wyników pełnofalowych 3D FEM (NGSolve) z modelem sprzężonych dipoli (CDA).

Obsługuje automatyczne wyszukiwanie plików CSV w katalogach:
  - `../dane_csv/` (domyślna struktura projektu pracy inżynierskiej),
  - `..` (katalog nadrzędny repozytorium),
  - `/home/antigravity/upload/` lub katalog wskazany jawnie przez użytkownika.

Ponadto udostępnia dokładną, wierną 1:1 implementację równań skończonego łańcucha CDA
z `praca_inzynierska_plazmonika.ipynb`, co umożliwia porównanie FEM vs CDA dla dowolnej
konfiguracji (N, a, d/a, h, omega), np. N=7 lub N=10 dla Modułu K2 i K3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd

from .materials import (
    C_LIGHT,
    epsilon_metal,
    get_single_sphere_cda_params,
)

CDA_CSV_FILES = {
    "skan_K1": "skan_parametrow_K1.csv",
    "nieliniowe_K1": "wyniki_dokladne_nieliniowe_K1.csv",
    "dyspersja_K1": "wyniki_dyspersji_K1.csv",
    "sprzezenie_K3": "wyniki_sprzezenie_K3.csv",
    "podloze_K6": "wyniki_podloze_K6.csv",
    "rekomendacje": "tabela_rekomendacji_wszystkie_parametry.csv",
    "a_star": "tabela_promien_optymalny_a_star_Au_Ag_Cu.csv",
}


def find_cda_csv_dir(explicit_dir: Optional[str | Path] = None) -> Path:
    """
    Lokalizuje katalog zawierający pliki CSV wygenerowane przez notatnik CDA.
    Przeszukuje kolejno: jawnie podany katalog, `../dane_csv`, `..`, bieżący katalog
    oraz `/home/antigravity/upload`.
    """
    pkg_root = Path(__file__).resolve().parents[2]
    candidates: list[Path] = []
    if explicit_dir is not None:
        candidates.append(Path(explicit_dir))
    candidates.extend([
        pkg_root.parent / "dane_csv",
        pkg_root / "dane_csv",
        pkg_root.parent,
        Path.cwd() / "dane_csv",
        Path.cwd().parent / "dane_csv",
        Path.cwd().parent,
        Path("/home/antigravity/upload"),
    ])

    marker_file = CDA_CSV_FILES["sprzezenie_K3"]
    for cand in candidates:
        if cand.is_dir() and (cand / marker_file).is_file():
            return cand

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Nie znaleziono plików CSV CDA (szukano '{marker_file}' w: {searched})."
    )


def load_cda_csv(key_or_filename: str, csv_dir: Optional[str | Path] = None) -> pd.DataFrame:
    """
    Wczytuje wybrany plik CSV z wyników CDA.

    Parametry
    ---------
    key_or_filename : str
        Klucz ze słownika `CDA_CSV_FILES` (np. 'sprzezenie_K3', 'skan_K1', 'podloze_K6',
        'rekomendacje', 'nieliniowe_K1', 'dyspersja_K1', 'a_star') lub pełna nazwa pliku.
    """
    base_dir = find_cda_csv_dir(csv_dir)
    fname = CDA_CSV_FILES.get(key_or_filename, key_or_filename)
    path = base_dir / fname
    if not path.is_file():
        raise FileNotFoundError(f"Brak pliku CDA CSV: {path}")
    return pd.read_csv(path)


def load_all_cda_tables(csv_dir: Optional[str | Path] = None) -> dict[str, pd.DataFrame]:
    """Wczytuje wszystkie dostępne tabele CSV z notatnika CDA do słownika DataFrame."""
    base_dir = find_cda_csv_dir(csv_dir)
    tables: dict[str, pd.DataFrame] = {}
    for key, fname in CDA_CSV_FILES.items():
        path = base_dir / fname
        if path.is_file():
            tables[key] = pd.read_csv(path)
    return tables


# ==============================================================================
# WIERNA 1:1 IMPLEMENTACJA MODELU CDA DLA SKOŃCZONEGO ŁAŃCUCHA (DO ZESTAWIEŃ)
# ==============================================================================
def cda_alpha_sphere(
    omega: float,
    radius_m: float,
    eps_env: float = 1.0,
    material: str = "Ag",
) -> complex:
    """Efektywna polaryzowalność dipolowa nanosfery z tarciem Lorentza (1:1 z CDA)."""
    omega_1, v, inv_tau_0 = get_single_sphere_cda_params(radius_m, material, eps_env)
    lorentz_term = (2.0 / 3.0) * ((radius_m / v) ** 3) * (omega_1**2) * (omega**3)
    denom = (omega_1**2) - (omega**2) - 1j * (2.0 * inv_tau_0 * omega + lorentz_term)
    return complex((eps_env * (radius_m**3) * (omega_1**2)) / denom)


def cda_green_dipole(
    r: np.ndarray | float,
    omega: float,
    eps_env: float = 1.0,
    polarization: Literal["L", "T"] = "L",
) -> np.ndarray | complex:
    """Dyadyczna funkcja Greena (składowa L lub T) z pełną retardacją (1:1 z CDA)."""
    v = C_LIGHT / np.sqrt(eps_env)
    k0 = omega / v
    r_arr = np.asarray(r, dtype=float)
    kr = k0 * r_arr
    phase = np.exp(1j * kr)
    if polarization == "L":
        res = (1.0 / eps_env) * ((2.0 / (r_arr**3)) - (2.0j * k0 / (r_arr**2))) * phase
    else:
        res = (
            (1.0 / eps_env)
            * ((-1.0 / (r_arr**3)) + (1.0j * k0 / (r_arr**2)) + ((k0**2) / r_arr))
            * phase
        )
    return complex(res) if np.ndim(r) == 0 else res


def cda_multipole_quenching(
    radius_m: float,
    h_dist_m: float,
    omega: float,
    eps_env: float = 1.0,
    material: str = "Ag",
    polarization: Literal["L", "T"] = "L",
    l_max: int = 30,
) -> float:
    """Kwazistatyczny quenching wielomultipolowy (l=2..l_max) identyczny z CDA K3."""
    v = C_LIGHT / np.sqrt(eps_env)
    k0 = omega / v
    eps_m = complex(epsilon_metal(omega, material=material, radius_m=radius_m, model="rpa_drude"))
    ls = np.arange(2, l_max + 1, dtype=float)
    polar_l = np.maximum(np.imag((ls * (eps_m - eps_env)) / (ls * eps_m + (ls + 1.0) * eps_env)), 0.0)
    geom = (radius_m / (radius_m + h_dist_m)) ** (2.0 * ls + 4.0)
    if polarization == "L":
        return float((1.5 / ((k0 * radius_m) ** 3)) * np.sum(((ls + 1.0) ** 2) * geom * polar_l))
    return float((0.75 / ((k0 * radius_m) ** 3)) * np.sum((ls * (ls + 1.0)) * geom * polar_l))


def cda_finite_chain_emitter(
    n_spheres: int,
    radius_m: float,
    d_over_a: float,
    h_dist_m: float,
    omega: float,
    material: str = "Ag",
    eps_env: float = 1.0,
    polarization: Literal["L", "T"] = "L",
) -> dict[str, object]:
    """
    Rozwiązuje skończony łańcuch N nanosfer w modelu CDA dla emitera w odległości h_dist_m
    od pierwszej sfery (identycznie z `compute_emitter_chain_coupling` w notatniku CDA).
    """
    d = d_over_a * radius_m
    omega_1, v, inv_tau_0 = get_single_sphere_cda_params(radius_m, material, eps_env)
    k0 = omega / v

    z_spheres = np.arange(n_spheres, dtype=float) * d
    z_offset = radius_m + h_dist_m
    z_A = -z_offset
    z_B = z_spheres[-1] + z_offset

    r_A = np.abs(z_spheres - z_A)
    E_ext = np.asarray(cda_green_dipole(r_A, omega, eps_env, polarization), dtype=complex)

    idx = np.arange(n_spheres)
    dist_mat = np.abs(idx[:, None] - idx[None, :]) * d
    M = np.zeros((n_spheres, n_spheres), dtype=complex)
    np.fill_diagonal(M, 1.0 / cda_alpha_sphere(omega, radius_m, eps_env, material))
    off = dist_mat > 0
    M[off] = -np.asarray(cda_green_dipole(dist_mat[off], omega, eps_env, polarization), dtype=complex)
    p_dip = np.linalg.solve(M, E_ext)

    norm_factor = (3.0 * eps_env) / (2.0 * (k0**3))
    G_scatt_AA = complex(np.sum(E_ext * p_dip))
    F_dip = float(1.0 + norm_factor * np.imag(G_scatt_AA))
    gamma_q = cda_multipole_quenching(radius_m, h_dist_m, omega, eps_env, material, polarization)
    Gamma_tot = F_dip + gamma_q

    im_inv_alpha_ohm = (2.0 * inv_tau_0 * omega) / (eps_env * (radius_m**3) * (omega_1**2))
    P_abs_spheres = norm_factor * im_inv_alpha_ohm * (np.abs(p_dip) ** 2)
    P_beyond = float(np.sum(P_abs_spheres[1:])) if n_spheres > 1 else 0.0
    beta_dip = max(F_dip - 1.0, 0.0) / Gamma_tot if (n_spheres > 1 and Gamma_tot > 0) else 0.0
    beta_guided = P_beyond / Gamma_tot if (n_spheres > 1 and Gamma_tot > 0) else 0.0

    r_B = np.abs(z_B - z_spheres)
    G_to_B = np.asarray(cda_green_dipole(r_B, omega, eps_env, polarization), dtype=complex)
    G_vac_AB = complex(cda_green_dipole(abs(z_B - z_A), omega, eps_env, polarization))
    G_tot_AB = G_vac_AB + complex(np.sum(G_to_B * p_dip))
    J_AB = float(-0.5 * norm_factor * np.real(G_tot_AB))
    Gamma_AB = float(norm_factor * np.imag(G_tot_AB))

    return {
        "z_spheres_nm": z_spheres * 1e9,
        "p_abs_norm": np.abs(p_dip) / max(float(np.abs(p_dip[0])), 1e-30),
        "P_abs_spheres_norm": P_abs_spheres / max(float(P_abs_spheres[0]), 1e-30),
        "Purcell_F_dip": F_dip,
        "gamma_quench": gamma_q,
        "Gamma_tot": Gamma_tot,
        "beta_dip": beta_dip,
        "beta_guided": beta_guided,
        "J_AB": J_AB,
        "Gamma_AB": Gamma_AB,
    }


def compare_fem_vs_cda_summary(
    fem_df: pd.DataFrame,
    cda_df: pd.DataFrame,
    join_cols: list[str],
    metric_pairs: list[tuple[str, str, str]],
) -> pd.DataFrame:
    """
    Zestawia ilościowo wyniki FEM i CDA: oblicza różnice bezwzględne i względne [%].

    Parametry
    ---------
    metric_pairs : list[(label, fem_col, cda_col)]
        Pary kolumn do porównania.
    """
    merged = pd.merge(fem_df, cda_df, on=join_cols, suffixes=("_fem", "_cda"))
    rows = []
    for _, row in merged.iterrows():
        out = {c: row[c] for c in join_cols}
        for label, f_col, c_col in metric_pairs:
            f_val = float(row[f_col])
            c_val = float(row[c_col])
            out[f"{label}_FEM"] = f_val
            out[f"{label}_CDA"] = c_val
            out[f"{label}_rel_diff_pct"] = (
                100.0 * (f_val - c_val) / c_val if abs(c_val) > 1e-12 else np.nan
            )
        rows.append(out)
    return pd.DataFrame(rows)
